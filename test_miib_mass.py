"""Check a pathology logit offset against explicit duplicate tokens and a float64 oracle."""

import math

import pytest
import torch
from torch.nn import functional as F

from comparison_miib import FullQueryPool
from scripts.miib_mass import mass_pair


@pytest.fixture(autouse=True)
def synthetic_cpu():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(107)
            yield
    finally:
        torch.set_num_threads(old_threads)


def example(rna_count, *, patches=5, heads=3):
    pool = FullQueryPool(width=12, heads=heads).eval()
    pool.attention.in_proj_bias.normal_(std=0.15)
    path = torch.randn(4, patches, 12) + torch.randn(1, 1, 12)
    rna = torch.randn(4, rna_count, 12) + torch.randn(1, rna_count, 12) if rna_count else None
    return pool, path, rna


def tokens(path, rna):
    return path if rna is None else torch.cat((path, rna), dim=1)


def oracle(pool, path, rna, offset):
    """Materialize each head separately with double precision scores and explicit softmax."""
    b, p, d = path.shape
    a = pool.attention
    raw = torch.cat((pool.cls.expand(b, -1, -1), tokens(path, rna)), dim=1)
    x = pool.before_attention(raw).double()
    w = a.in_proj_weight.double().chunk(3)
    bias = a.in_proj_bias.double().chunk(3)
    q = F.linear(x[:, 0], w[0], bias[0])
    k = F.linear(x, w[1], bias[1])
    v = F.linear(x, w[2], bias[2])
    output, totals = [], []
    for h in range(a.heads):
        section = slice(h * a.head_dim, (h + 1) * a.head_dim)
        logits = (q[:, None, section] * k[:, :, section]).sum(-1) / math.sqrt(a.head_dim)
        logits[:, 1 : p + 1] += offset
        probability = logits.softmax(dim=-1)
        totals.append(
            torch.stack(
                (
                    probability[:, 0],
                    probability[:, 1 : p + 1].sum(1),
                    probability[:, p + 1 :].sum(1),
                ),
                dim=-1,
            )
        )
        output.append((probability[:, :, None] * v[:, :, section]).sum(dim=1))
    cls = raw[:, 0] + a.out_proj(torch.cat(output, dim=1).float())
    hidden = pool.fc(pool.before_mlp(cls))
    readout = pool.output_norm(cls + pool.projection(hidden * torch.sigmoid(1.702 * hidden)))
    return readout, torch.stack(totals, dim=1)


@pytest.mark.parametrize("rna_count", [0, 3])
@pytest.mark.parametrize("log_factor", [-0.71, 0.0, math.log(3.7)])
def test_random_inputs_match_explicit_logits_and_per_head_masses(rna_count, log_factor):
    pool, path, rna = example(rna_count)
    base, adjusted, mass = mass_pair(pool, path, rna, log_factor)
    assert base.shape == adjusted.shape == (4, 12)
    assert base.dtype == adjusted.dtype == torch.float32
    assert mass.shape == (4, 2, 3, 3)
    assert (mass >= 0).all() and (mass <= 1 + 1e-6).all()
    torch.testing.assert_close(mass.sum(-1), torch.ones_like(mass[..., 0]), rtol=0, atol=1e-6)
    if rna is None:
        assert torch.count_nonzero(mass[..., 2]) == 0
    for i, (observed, offset) in enumerate(((base, 0.0), (adjusted, log_factor))):
        expected, weights = oracle(pool, path, rna, offset)
        torch.testing.assert_close(observed, expected, rtol=1e-5, atol=2e-6)
        torch.testing.assert_close(mass[:, i].double(), weights, rtol=2e-6, atol=5e-7)
    torch.testing.assert_close(base, pool(tokens(path, rna)), rtol=1e-5, atol=2e-6)
    if log_factor == 0:
        torch.testing.assert_close(adjusted, base, rtol=0, atol=1e-6)
    else:
        assert not torch.allclose(adjusted, base)
        assert ((mass[:, 1, :, 1] - mass[:, 0, :, 1]) * log_factor > 0).all()


@pytest.mark.parametrize("rna_count", [0, 2])
@pytest.mark.parametrize("k", [2, 7, 16])
def test_offset_equals_duplication_and_negative_offset_cancels_it(rna_count, k):
    pool, path, rna = example(rna_count, heads=4)
    repeated = path.repeat_interleave(k, dim=1)
    base, weighted, mass = mass_pair(pool, path, rna, math.log(k))
    before, restored, larger_mass = mass_pair(pool, repeated, rna, -math.log(k))
    explicitly_repeated = pool(tokens(repeated, rna))
    original = pool(tokens(path, rna))
    for value, target in (
        (base, original),
        (weighted, explicitly_repeated),
        (before, explicitly_repeated),
        (restored, original),
    ):
        torch.testing.assert_close(value, target, rtol=1e-5, atol=3e-6)
    torch.testing.assert_close(larger_mass.flip(1), mass, rtol=2e-6, atol=1e-6)
    # Multiplication by K acts only on the unnormalized pathology contribution.
    unnormalized = mass[:, 0].clone()
    unnormalized[..., 1] *= k
    torch.testing.assert_close(
        mass[:, 1], unnormalized / unnormalized.sum(-1, keepdim=True), rtol=2e-6, atol=1e-6
    )
    # Adding independent patches changes the actual features, even at equal count.
    different = torch.cat((path, torch.randn_like(repeated[:, path.size(1) :])), dim=1)
    assert not torch.allclose(weighted, pool(tokens(different, rna)))


@pytest.mark.parametrize("rna_count", [0, 1])
@pytest.mark.parametrize("offset", [-1000.0, 1000.0])
def test_extreme_finite_offsets_keep_one_patch_and_cls_numerically_stable(rna_count, offset):
    pool, path, rna = example(rna_count, patches=1, heads=2)
    base, adjusted, mass = mass_pair(pool, path, rna, offset)
    assert all(torch.isfinite(x).all() for x in (base, adjusted, mass))
    expected, weights = oracle(pool, path, rna, offset)
    torch.testing.assert_close(adjusted, expected, rtol=1e-5, atol=3e-6)
    torch.testing.assert_close(mass[:, 1].double(), weights, rtol=2e-6, atol=5e-7)
    limiting_mass = torch.full_like(mass[:, 1, :, 1], float(offset > 0))
    torch.testing.assert_close(mass[:, 1, :, 1], limiting_mass, rtol=0, atol=1e-6)


def test_changing_other_patients_cannot_change_fixed_patient():
    pool, path, rna = example(5)
    initial = mass_pair(pool, path, rna, -math.log(8))
    path[1].neg_()
    rna[2].neg_()
    changed = mass_pair(pool, path, rna, -math.log(8))
    single = mass_pair(pool, path[:1], rna[:1], -math.log(8))
    for a, b, one in zip(initial, changed, single):
        torch.testing.assert_close(a[[0, 3]], b[[0, 3]], rtol=0, atol=0)
        torch.testing.assert_close(a[:1], one, rtol=1e-5, atol=2e-6)
        for row in (1, 2):
            assert not torch.allclose(a[row], b[row])
