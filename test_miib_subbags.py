"""Single-threaded synthetic tests of patch sampling, bag pooling and RNA routing."""

import math

import numpy as np
import pytest
from threadpoolctl import threadpool_limits
import torch

from scripts.audit_rna_routing import RNAQueryMIIB, measure
from scripts.miib_subbags import (
    BatchedMIIB,
    LENGTH,
    LIMIT,
    VIEWS,
    bag_indices,
    encode_bags,
)


@pytest.fixture(autouse=True)
def cpu_rng():
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with threadpool_limits(limits=1), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(23)
            yield
    finally:
        torch.set_num_threads(prior)


@pytest.mark.parametrize("total", [0, 1, LENGTH - 1])
def test_too_few_patches_never_pad_or_resample(total):
    with pytest.raises(ValueError, match="one real bag"):
        bag_indices(total)


@pytest.mark.parametrize("total", [256, 257, 511, 512, 777, 1025, 4096, 5061, 70413])
def test_bags_are_disjoint_interleaved_and_keep_the_original_first_bag(total):
    selected = bag_indices(total)
    count = min(total // LENGTH, LIMIT)
    assert selected.shape == (count, LENGTH)
    assert np.issubdtype(selected.dtype, np.integer)
    assert selected.min() == 0 and selected.max() < total
    assert len(np.unique(selected)) == selected.size
    assert (np.diff(selected, axis=1) > 0).all()
    np.testing.assert_array_equal(selected[0], np.arange(LENGTH) * total // LENGTH)
    # Read across bags at each patch position to recover the whole-slide grid.
    expected = [math.floor(i * total / selected.size) for i in range(selected.size)]
    np.testing.assert_array_equal(selected.T.ravel(), expected)


@pytest.mark.parametrize("count", [1, 2, 3, 6, LIMIT])
@torch.no_grad()
def test_encode_bags_matches_individual_encodings_and_independent_whole_slide(count):
    model = BatchedMIIB(width=8, rna_dim=13, heads=2).eval()
    slide = torch.randn(count * LENGTH + 13, 8)
    rows = bag_indices(len(slide))
    patches = slide[rows]
    rna = torch.randn(1, 13)
    actual = encode_bags(model, patches, rna)
    single = torch.stack([model.four_cls([x[None]], rna)[0] for x in patches])
    # Reconstruct from the source in slide order, independently of batched pooling.
    whole = slide[np.sort(rows.ravel())]
    expected = {
        "first": single[0],
        "second": single[1] if count > 1 else single[0],
        "even": single[::2].mean(0),
        "odd": single[1::2].mean(0) if count > 1 else single[0],
        "average": single.mean(0),
        "whole": model.four_cls([whole[None]], rna)[0],
    }
    assert set(actual) == set(expected) == set(VIEWS)
    for name, reference in expected.items():
        assert actual[name].shape == (32,)
        torch.testing.assert_close(actual[name], reference, rtol=1e-5, atol=2e-6)
        # All groupings share the same RNA-only CLS for this patient.
        torch.testing.assert_close(actual[name][16:24], single[0, 16:24], rtol=1e-5, atol=2e-6)
    if count == 1:
        for value in actual.values():
            torch.testing.assert_close(value, single[0], rtol=1e-5, atol=2e-6)
    else:
        assert not torch.allclose(actual["average"], actual["whole"])


def test_encode_bags_rejects_empty_excess_and_multiple_patient_inputs():
    model = BatchedMIIB(width=8, rna_dim=13, heads=2).eval()
    path = torch.randn(LIMIT + 1, 5, 8)
    rna = torch.randn(1, 13)
    for p, r in (
        (path[:0], rna),
        (path, rna),
        (path[0], rna),
        (path[:1], rna.expand(2, -1)),
    ):
        with pytest.raises(ValueError):
            encode_bags(model, p, r)


@torch.no_grad()
def test_measure_matches_relative_shares_from_actual_attention_per_patient_and_head():
    model = RNAQueryMIIB(width=8, rna_dim=13, heads=2).eval()
    pool = model.synergy
    path = torch.randn(4, 11, 8) + model.path_type
    rna = model.rna_input(torch.randn(4, 13))
    donor = rna.roll(1, dims=0)
    actual = measure(pool, path, rna, donor)

    def shares(profile):
        cls = pool.cls.expand(len(path), -1, -1)
        tokens = pool.before_attention(torch.cat((cls, path, profile), dim=1))
        original, conditioned, _ = pool.attention.routing(tokens)
        old, new = (a[:, :, 0, 1 : 1 + path.size(1)] for a in (original, conditioned))
        mass = old.sum(-1)
        assert (mass > 1e-6).all()
        return old / mass[..., None], new / new.sum(-1, keepdim=True), mass

    a, b, mass = shares(rna)
    other_a, other_b, donor_mass = shares(donor)
    expected = {"pathology_mass": mass}
    for name, first, second in (("off", a, other_a), ("on", b, other_b)):
        expected[name + "_tv"] = (first - second).abs().sum(-1) / 2
        expected[name + "_effective_patches"] = 1 / first.square().sum(-1)
        expected[name + "_top_changed"] = (first.argmax(-1) != second.argmax(-1)).float()
    expected["on_tv_common_mass"] = expected["on_tv"] * torch.minimum(mass, donor_mass)
    for key, value in expected.items():
        assert actual[key].shape == (4, 2)
        torch.testing.assert_close(actual[key], value, rtol=2e-5, atol=1e-6)
    assert actual["mass_error"].max() < 1e-6
    assert actual["off_tv"].max() < 1e-6
    assert actual["on_tv"].max() > 1e-3


@pytest.mark.parametrize("rna_logit", [1.0, 20.0, 91.0, 150.0])
@torch.no_grad()
def test_measure_tracks_patch_shares_even_when_total_mass_underflows(rna_logit):
    # Hand-solvable one-head attention with old patch logits [0, 0].
    # RNA changes the conditional patch logits from [1, -1] to [-1, 1].
    pool = RNAQueryMIIB(width=2, rna_dim=2, heads=1).eval().synergy
    pool.before_attention = torch.nn.Identity()
    pool.cls.copy_(torch.tensor([[[1.0, 0.0]]]))
    pool.attention.in_proj_weight.copy_(torch.eye(2).repeat(3, 1))
    pool.attention.in_proj_bias.zero_()
    path = torch.tensor([[[0.0, 1.0], [0.0, -1.0]]])
    rna = torch.tensor([[[math.sqrt(2) * rna_logit, 2.0]]])
    donor = torch.tensor([[[math.sqrt(2) * (rna_logit + 1), -2.0]]])
    out = measure(pool, path, rna, donor)
    assert all(torch.isfinite(x).all() and x.shape == (1, 1) for x in out.values())

    def mass(logit):
        return 2 / (math.exp(1 / math.sqrt(2)) + 2 + math.exp(logit))

    observed = out["pathology_mass"].item()
    assert observed == pytest.approx(mass(rna_logit), rel=2e-5, abs=3e-45)
    assert out["negligible_mass"].item() == (rna_logit >= 20)
    assert out["subnormal_or_zero_mass"].item() == (rna_logit >= 91)
    assert out["off_tv"].item() == 0 and out["off_top_changed"].item() == 0
    assert out["on_top_changed"].item() == 1
    assert out["on_tv"].item() == pytest.approx(math.tanh(1))
    assert out["on_tv_common_mass"].item() == pytest.approx(
        math.tanh(1) * mass(rna_logit + 1), rel=2e-5, abs=4e-45
    )
    assert out["off_effective_patches"].item() == 2
    assert out["on_effective_patches"].item() == pytest.approx(2 / (1 + math.tanh(1) ** 2))
    if rna_logit == 150:
        assert observed == out["on_tv_common_mass"].item() == 0


@torch.no_grad()
def test_no_route_change_for_single_patch_or_unchanged_rna():
    model = RNAQueryMIIB(width=8, rna_dim=13, heads=2).eval()
    x = torch.randn(3, 6, 8) + model.path_type
    rna = model.rna_input(torch.randn(3, 13))
    single = measure(model.synergy, x[:, :1], rna, rna.roll(1, dims=0))
    same = measure(model.synergy, x, rna, rna)
    for out in (single, same):
        for k in (
            "off_tv",
            "on_tv",
            "on_tv_common_mass",
            "off_top_changed",
            "on_top_changed",
        ):
            assert torch.count_nonzero(out[k]) == 0
    for k in ("off_effective_patches", "on_effective_patches"):
        assert (single[k] == 1).all()
