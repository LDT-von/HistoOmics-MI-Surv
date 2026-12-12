"""CPU synthetic checks for training with a second pathology region."""

from unittest.mock import patch

import pytest
import torch
from threadpoolctl import threadpool_limits

from cancer_parity import discrete_nll
import comparison_miib as miib
from scripts.local_dss_cache import Bag, BatchedMIIB
from scripts.region_views import RegionBatch, RegionMIIB, region_training, view_ids

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def cpu_rng():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with threadpool_limits(limits=1), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(13)
            yield
    finally:
        torch.set_num_threads(old_threads)


@pytest.mark.parametrize("k", [-1, 0, 1.5, "2"])
def test_invalid_region_counts_are_rejected(k):
    with pytest.raises(ValueError):
        view_ids(k)


def test_short_slides_do_not_reuse_training_regions_for_audit():
    assert view_ids(1) == (0, 0, None, None)
    assert view_ids(2) == (0, 1, None, None)
    assert view_ids(3) == (0, 1, None, None)
    for k in range(4, 18):
        first, second, audit_a, audit_b = view_ids(k)
        assert (first, second) == (0, k // 2)
        assert (audit_a, audit_b) == (1, k // 2 + 1)
        assert len({first, second, audit_a, audit_b}) == 4
        assert all(0 <= i < k for i in view_ids(k))


@pytest.mark.parametrize("repeat", [True, False])
def test_two_noisy_views_match_direct_calls_and_rng(repeat):
    primary = [torch.randn(1, 5, 8) for _ in range(4)]
    other = [x.clone() if repeat else torch.randn_like(x) for x in primary]
    rna = torch.randn(4, 13)
    reference = BatchedMIIB(8, 13, 2).train()
    model = RegionMIIB(8, 13, 2).train()
    model.load_state_dict(reference.state_dict())
    start = torch.get_rng_state()
    first = reference.ssl_view(primary, rna, 0.2, return_cls=True)
    after_first = torch.get_rng_state()
    second = reference.ssl_view(other, rna, 0.2, return_cls=True)
    after_second = torch.get_rng_state()

    torch.set_rng_state(start)
    pair = RegionBatch(primary, other)
    actual_first = model.ssl_view(pair, rna, 0.2, return_cls=True)
    assert torch.equal(torch.get_rng_state(), after_first)
    actual_second = model.ssl_view(pair, rna, 0.2, return_cls=True)
    assert torch.equal(torch.get_rng_state(), after_second)
    torch.testing.assert_close(actual_first, first, atol=0, rtol=0)
    torch.testing.assert_close(actual_second, second, atol=0, rtol=0)
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), atol=0, rtol=0)
    assert pair.calls == 2
    with pytest.raises(RuntimeError, match="two SSL views"):
        model.ssl_view(pair, rna, 0.2)
    with pytest.raises(ValueError):
        model.ssl_view(primary, rna, 0.2)


def test_paired_batch_input_shapes_must_agree():
    x = torch.randn(1, 5, 8)
    for a, b in (([], []), ([x], []), ([x], [x[:, :-1]])):
        with pytest.raises(ValueError):
            RegionBatch(a, b)


def test_geometry_uses_primary_statistics_after_exactly_two_views():
    primary = [Bag(torch.randn(5, 8)) for _ in range(5)]
    other = [Bag(torch.randn(5, 8)) for _ in primary]
    ids = torch.tensor([3, 0, 4, 1])
    rna = torch.randn(4, 13)
    geometry = miib.cls_geometry_loss
    main = miib.load_patches(primary, ids, 5, CPU)
    alternate = miib.load_patches(other, ids, 5, CPU)
    with region_training(primary, other) as audit:
        model = miib.FullQueryMIIB(8, 13, 2)
        pair = miib.load_patches(primary, ids, 5, CPU)
        assert isinstance(pair, RegionBatch)
        _, first = model.ssl_view(pair, rna, 0.0, return_cls=True)
        with pytest.raises(RuntimeError, match="Both regions"):
            miib.cls_geometry_loss((first, first), pair, rna)
        _, second = model.ssl_view(pair, rna, 0.0, return_cls=True)
        torch.testing.assert_close(first, model.four_cls(main, rna), atol=0, rtol=0)
        torch.testing.assert_close(second, model.four_cls(alternate, rna), atol=0, rtol=0)
        assert not torch.allclose(first, second)
        # Keep both embeddings fixed. Change only the target used for batch geometry.
        views = first, second
        actual = miib.cls_geometry_loss(views, pair, rna)
        torch.testing.assert_close(actual, geometry(views, main, rna), rtol=0, atol=0)
        assert not torch.allclose(actual, geometry(views, alternate, rna))
        assert audit == dict(ssl_batches=1, paired_patients=4, geometry_batches=1)


@pytest.mark.parametrize("fail", [False, True])
def test_validation_no_grad_and_context_restoration(fail):
    primary = [Bag(torch.randn(5, 8)) for _ in range(3)]
    other = [Bag(torch.randn(5, 8)) for _ in primary]
    validation = [Bag(torch.randn(5, 8)) for _ in primary]
    original = miib.FullQueryMIIB, miib.load_patches, miib.cls_geometry_loss
    ix = torch.tensor([1, 2, 0])

    def exercise():
        with region_training(primary, other) as audit:
            assert miib.FullQueryMIIB is RegionMIIB
            assert miib.load_patches is not original[1]
            assert miib.cls_geometry_loss is not original[2]
            for bags in (validation, list(primary), other):
                rows = miib.load_patches(bags, ix, 5, CPU)
                assert not isinstance(rows, RegionBatch)
                torch.testing.assert_close(rows, original[1](bags, ix, 5, CPU), rtol=0, atol=0)
            with torch.no_grad():
                rows = miib.load_patches(primary, ix, 5, CPU)
                assert not isinstance(rows, RegionBatch)
                torch.testing.assert_close(rows, original[1](primary, ix, 5, CPU), rtol=0, atol=0)
            assert audit == dict(ssl_batches=0, paired_patients=0, geometry_batches=0)
            if fail:
                raise RuntimeError("synthetic interruption")

    if fail:
        with pytest.raises(RuntimeError, match="synthetic interruption"):
            exercise()
    else:
        exercise()
    assert (miib.FullQueryMIIB, miib.load_patches, miib.cls_geometry_loss) == original


def test_fit_miib_second_region_changes_encoder_but_validation_does_not():
    path = torch.randn(11, 5, 8)
    rna = torch.randn(11, 13)
    primary = [Bag(x) for x in path[:8]]
    duplicate = [Bag(x.clone()) for x in path[:8]]
    alternate = [Bag(torch.randn_like(x)) for x in path[:8]]
    train = dict(
        bags=primary,
        rna=rna[:8],
        label=torch.tensor([0, 1, 2, 3, 2, 3, 1, 0]),
        censorship=torch.tensor([0, 1, 0, 0, 1, 0, 0, 1]),
    )
    plan = dict(
        inputs=dict(path_dim=8, rna_dim=13),
        settings=dict(patch_chunk_size=5, n_bins=4, lr=5e-4, weight_decay=5e-4),
        miib_settings=dict(miib.MIIB_SETTINGS, heads=2, ssl_epochs=1),
    )
    schedule = [[torch.tensor([5, 1, 0, 6]), torch.tensor([2, 4, 7, 3])]]

    def likelihood(logits, batch):
        return discrete_nll(logits.double(), batch["label"], batch["censorship"].double(), alpha=0.5)

    def fit(other, *, perturb_validation=False):
        val_path, val_rna = path[8:].clone(), rna[8:].clone()
        if perturb_validation:
            val_path[1].neg_()
            val_rna[2].neg_()
        torch.random.default_generator.manual_seed(97)
        context = (
            patch.object(miib, "FullQueryMIIB", BatchedMIIB)
            if other is None
            else region_training(primary, other)
        )
        with context as audit:
            logits, state, history, ssl, _, _ = miib.fit_miib(
                plan,
                train,
                [Bag(x) for x in val_path],
                val_rna,
                schedule,
                CPU,
                likelihood,
                ssl_schedules=schedule,
                geometry_weight=1.0,
            )
            if other is not None:
                # The frozen probe also loads these primary bags, but under no_grad.
                assert audit == dict(ssl_batches=2, paired_patients=8, geometry_batches=2)
        return (
            logits,
            state["model_state"],
            state["probe_state"],
            history,
            ssl["history"],
            torch.get_rng_state(),
        )

    baseline = fit(None)
    repeated = fit(duplicate)
    changed = fit(alternate)
    perturbed = fit(alternate, perturb_validation=True)
    torch.testing.assert_close(baseline, repeated, atol=0, rtol=0)
    assert torch.equal(changed[-1], repeated[-1])
    for branch in ("fusion.cls", "synergy.cls"):
        assert not torch.equal(changed[1][branch], repeated[1][branch])
    assert changed[4] != repeated[4]
    assert not torch.equal(changed[0], repeated[0])
    torch.testing.assert_close(changed[1:], perturbed[1:], atol=0, rtol=0)
    torch.testing.assert_close(changed[0][0], perturbed[0][0], atol=0, rtol=0)
    assert all(not torch.equal(changed[0][i], perturbed[0][i]) for i in (1, 2))
