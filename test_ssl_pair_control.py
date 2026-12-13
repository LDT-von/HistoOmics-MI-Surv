"""Synthetic tests of training-only, within-site donor substitution and probe restoration."""

from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import pytest
from threadpoolctl import threadpool_limits
import torch

from cancer_parity import discrete_nll
import comparison_miib as miib
from scripts.local_dss_cache import Bag
from scripts.region_views import RegionMIIB, region_training
from scripts.ssl_pair_control import donors, ssl_pairing


@pytest.fixture(autouse=True)
def cpu_rng():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with threadpool_limits(limits=1), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(13)
            yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("group", ["original", "disjoint"])
@pytest.mark.parametrize("fold", range(5))
def test_donors_are_reproducible_site_cycles_in_training_order(group, fold):
    sites = np.array([21, 4, 3, 4, 21, 3, 21, 4, 15, 3, 3, 4, 21, 7, 7, 5])
    rng = np.random.default_rng(20261213 + fold + 100 * (group == "disjoint"))
    expected = np.empty(len(sites), dtype=np.int64)
    for site in sorted(set(sites)):
        cycle = rng.permutation(np.flatnonzero(sites == site))
        for j, row in enumerate(cycle):
            expected[row] = cycle[j - 1]
    actual = donors(sites, group, fold)
    assert actual.dtype == torch.long and actual.device.type == "cpu"
    np.testing.assert_array_equal(actual.numpy(), expected)
    np.testing.assert_array_equal(actual.sort().values.numpy(), np.arange(len(sites)))
    np.testing.assert_array_equal(sites[actual.numpy()], sites)
    np.testing.assert_array_equal(actual.numpy() == np.arange(len(sites)), np.isin(sites, [5, 15]))
    assert torch.equal(actual, donors(sites, group, fold))


@pytest.fixture
def small_cohort():
    x = torch.randn(11, 5, 8)
    rna = torch.randn(11, 13)
    train = dict(
        bags=[Bag(v) for v in x[:8]],
        rna=rna[:8].clone(),
        label=torch.tensor([0, 1, 2, 3, 2, 3, 1, 0]),
        censorship=torch.tensor([0, 1, 0, 0, 1, 0, 0, 1]),
    )
    alternate = [Bag(torch.randn_like(v)) for v in x[:8]]
    plan = dict(
        inputs=dict(path_dim=8, rna_dim=13),
        settings=dict(patch_chunk_size=5, n_bins=4, lr=5e-4, weight_decay=5e-4),
        miib_settings=dict(miib.MIIB_SETTINGS, heads=2, ssl_epochs=1),
    )
    schedule = [[torch.tensor([5, 1, 0, 6]), torch.tensor([2, 4, 7, 3])]]
    mapping = donors(np.array([2, 4, 7, 2, 4, 2, 4, 2]), "original", 3)

    def likelihood(logits, batch):
        return discrete_nll(logits.double(), batch["label"], batch["censorship"].double(), alpha=0.5)

    args = (
        plan,
        train,
        [Bag(v) for v in x[8:]],
        rna[8:].clone(),
        schedule,
        torch.device("cpu"),
        likelihood,
    )
    return args, alternate, mapping


def fit(args, alternate, mapping):
    torch.random.default_generator.manual_seed(97)
    context = nullcontext() if mapping is None else ssl_pairing(mapping)
    with context as audit, region_training(args[1]["bags"], alternate) as regions:
        logits, state, history, ssl, _, _ = miib.fit_miib(
            *args, ssl_schedules=args[4], geometry_weight=1.0
        )
    if mapping is not None:
        changed = int((mapping != torch.arange(len(mapping))).sum())
        assert audit == dict(fit_calls=1, probe_calls=1, changed=changed)
    assert regions == dict(ssl_batches=2, paired_patients=8, geometry_batches=2)
    return dict(
        logits=logits,
        model=state["model_state"],
        probe=state["probe_state"],
        history=history,
        ssl=ssl["history"],
        rng=torch.get_rng_state(),
    )


def test_identity_mapping_replays_the_unmodified_region_training(small_cohort):
    args, alternate, _ = small_cohort
    reference = fit(args, alternate, None)
    identity = fit(args, alternate, torch.arange(8))
    torch.testing.assert_close(identity, reference, atol=0, rtol=0)


def test_donor_rna_reaches_both_views_and_geometry_then_true_pairs_return(small_cohort):
    args, alternate, mapping = small_cohort
    _, train, val_bags, val_rna, schedule, _, _ = args
    real_rna = train["rna"].clone()
    expected = real_rna[mapping]
    assert not torch.equal(expected, real_rna)
    baseline = fit(args, alternate, None)
    original_fit, original_probe = miib.fit_miib, miib.fit_frozen_probe
    original_view, original_geometry = RegionMIIB.ssl_view, miib.cls_geometry_loss
    observations = []

    def inspect_fit(plan, ssl_train, *rest, **kwargs):
        assert set(ssl_train) == {"bags", "rna"}
        assert ssl_train["bags"] is train["bags"]
        assert torch.equal(ssl_train["rna"], expected)
        observations.append("ssl")
        return original_fit(plan, ssl_train, *rest, **kwargs)

    def inspect_view(model, patches, rna, *rest, **kwargs):
        batch = observations.count("geometry")
        assert torch.equal(rna, expected[schedule[0][batch]])
        observations.append(f"view_{patches.calls}")
        return original_view(model, patches, rna, *rest, **kwargs)

    def inspect_geometry(views, patches, rna):
        batch = observations.count("geometry")
        assert torch.equal(rna, expected[schedule[0][batch]])
        observations.append("geometry")
        return original_geometry(views, patches, rna)

    def inspect_probe(
        model, config, plan, probe_train, validation_bags, validation_rna, *rest, **kwargs
    ):
        assert probe_train is train and torch.equal(probe_train["rna"], real_rna)
        assert validation_bags is val_bags and torch.equal(validation_rna, val_rna)
        observations.append("probe")
        return original_probe(
            model, config, plan, probe_train, validation_bags, validation_rna, *rest, **kwargs
        )

    with (
        patch.object(miib, "fit_miib", inspect_fit),
        patch.object(miib, "fit_frozen_probe", inspect_probe),
        patch.object(RegionMIIB, "ssl_view", inspect_view),
        patch.object(miib, "cls_geometry_loss", inspect_geometry),
    ):
        changed = fit(args, alternate, mapping)
        assert miib.fit_miib is inspect_fit and miib.fit_frozen_probe is inspect_probe
    assert observations == [
        "ssl",
        "view_0",
        "view_1",
        "geometry",
        "view_0",
        "view_1",
        "geometry",
        "probe",
    ]
    assert torch.equal(real_rna, train["rna"])
    assert torch.equal(changed["rng"], baseline["rng"])
    assert changed["ssl"][0]["geometry_loss"] != baseline["ssl"][0]["geometry_loss"]
    for k in ("fusion.cls", "synergy.cls"):
        assert not torch.equal(changed["model"][k], baseline["model"][k])
    assert not torch.equal(changed["logits"], baseline["logits"])


def test_outcomes_only_reach_probe_and_other_validation_patients_do_not_affect_fit(small_cohort):
    args, alternate, mapping = small_cohort
    reference = fit(args, alternate, mapping)
    replacement = dict(args[1], label=(args[1]["label"] + 1) % 4, censorship=1 - args[1]["censorship"])
    relabeled = fit((args[0], replacement, *args[2:]), alternate, mapping)
    for k in ("ssl", "model", "rng"):
        torch.testing.assert_close(reference[k], relabeled[k], atol=0, rtol=0)
    assert not torch.equal(reference["probe"]["weight"], relabeled["probe"]["weight"])

    args[2][1].x.neg_()
    args[3][2].neg_()
    other = fit(args, alternate, mapping)
    for k in ("ssl", "history", "model", "probe", "rng"):
        torch.testing.assert_close(reference[k], other[k], atol=0, rtol=0)
    assert torch.equal(reference["logits"][0], other["logits"][0])
    assert all(not torch.equal(reference["logits"][i], other["logits"][i]) for i in (1, 2))


def test_exception_at_probe_restores_functions_and_original_training_dictionary(small_cohort):
    args, alternate, mapping = small_cohort
    before_fit, before_probe = miib.fit_miib, miib.fit_frozen_probe
    original_rna = args[1]["rna"].clone()

    def interrupt(*args, **kwargs):
        raise RuntimeError("synthetic probe interruption")

    with patch.object(miib, "fit_frozen_probe", interrupt):
        with pytest.raises(RuntimeError, match="synthetic probe interruption"):
            fit(args, alternate, mapping)
        assert miib.fit_miib is before_fit and miib.fit_frozen_probe is interrupt
    assert miib.fit_frozen_probe is before_probe
    assert torch.equal(args[1]["rna"], original_rna)
    assert set(args[1]) == {"bags", "rna", "label", "censorship"}


@pytest.mark.parametrize("weight, guided", [(0.0, False), (1.0, True)])
def test_control_rejects_other_training_objectives(small_cohort, weight, guided):
    args, alternate, mapping = small_cohort
    before = miib.fit_miib, miib.fit_frozen_probe
    with pytest.raises((ValueError, RuntimeError)):
        with ssl_pairing(mapping), region_training(args[1]["bags"], alternate):
            miib.fit_miib(*args, ssl_schedules=args[4], geometry_weight=weight, prognosis_guided=guided)
    assert (miib.fit_miib, miib.fit_frozen_probe) == before
