"""CPU-only synthetic boundary checks for joint similarity and prognosis guidance."""

import math

import pytest
import torch

from cancer_parity import discrete_nll
import comparison_miib as miib
from scripts.local_dss_cache import Bag, BatchedMIIB


@pytest.fixture
def tiny_joint_fit(monkeypatch):
    """Replay the same initialization and augmented views across interventions."""
    monkeypatch.setattr(miib, "FullQueryMIIB", BatchedMIIB)
    cpu = torch.device("cpu")
    width, genes, bins = 8, 13, 4
    rng = torch.Generator(device=cpu).manual_seed(14)
    path = torch.randn(11, 5, width, generator=rng, device=cpu)
    rna = torch.randn(11, genes, generator=rng, device=cpu)
    plan = dict(
        inputs=dict(path_dim=width, rna_dim=genes),
        settings=dict(patch_chunk_size=5, n_bins=bins, lr=5e-4, weight_decay=5e-4),
        miib_settings=dict(miib.MIIB_SETTINGS, heads=2, ssl_epochs=1),
    )
    schedule = [[torch.arange(4), torch.arange(4, 8)]]
    heads = []

    class ObservedLinear(torch.nn.Linear):
        """Observe head gradients and exact final values without retaining modules."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.in_features == 4 * width and self.out_features == bins:
                gradients = []
                heads.append((gradients, self.weight.detach(), self.bias.detach()))

                def observe(grad):
                    gradients.append(grad.detach().norm().item())

                self.weight.register_hook(observe)

    monkeypatch.setattr(miib.nn, "Linear", ObservedLinear)

    def likelihood(z, b):
        return discrete_nll(z.double(), b["label"], b["censorship"].double(), alpha=0.5)

    def fit(*, change_validation=False, change_labels=False, geometry=1.0):
        heads.clear()
        labels = torch.tensor([0, 1, 2, 3, 1, 3, 0, 2])
        train = dict(
            bags=[Bag(x.clone()) for x in path[:8]],
            rna=rna[:8].clone(),
            label=(labels + 1) % bins if change_labels else labels,
            censorship=torch.tensor([0, 0, 1, 0, 1, 0, 0, 1]),
        )
        val_path, val_rna = path[8:].clone(), rna[8:].clone()
        if change_validation:
            # Patient 0 is fixed. Intervene on WSI and RNA in separate patients.
            val_path[1].neg_()
            val_rna[2].neg_()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(37)
            logits, state, history, ssl, _, _ = miib.fit_miib(
                plan,
                train,
                [Bag(x) for x in val_path],
                val_rna,
                schedule,
                cpu,
                likelihood,
                ssl_schedules=schedule,
                geometry_weight=geometry,
                prognosis_guided=True,
            )
        # The first head is temporary. The second is the new frozen-encoder probe.
        assert len(heads) == 2
        for gradients, _, _ in heads:
            assert len(gradients) == 2
            assert all(math.isfinite(g) and g > 0 for g in gradients)
        assert not torch.equal(heads[0][1], heads[1][1])
        for name, value in zip(("weight", "bias"), heads[1][1:]):
            torch.testing.assert_close(
                state["probe_state"][name], value, rtol=0, atol=0
            )
        return logits, state, history, ssl

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield fit
    finally:
        torch.set_num_threads(old_threads)


def test_joint_fit_is_independent_of_other_validation_patients(tiny_joint_fit):
    z, state, history, ssl = tiny_joint_fit()
    changed, replay, replay_history, replay_ssl = tiny_joint_fit(change_validation=True)
    for key in ("model_state", "probe_state"):
        torch.testing.assert_close(state[key], replay[key], atol=0, rtol=0)
    assert history == replay_history
    assert ssl["history"] == replay_ssl["history"]
    torch.testing.assert_close(z[0], changed[0], atol=0, rtol=0)
    assert all(not torch.equal(z[i], changed[i]) for i in (1, 2))


def test_joint_fit_uses_both_losses_and_discards_auxiliary(tiny_joint_fit):
    _, state, _, ssl = tiny_joint_fit()
    _, relabeled, _, _ = tiny_joint_fit(change_labels=True)
    _, unguided_geometry, _, _ = tiny_joint_fit(geometry=0.0)
    for branch in ("fusion.cls", "synergy.cls"):
        for alternate in (relabeled, unguided_geometry):
            assert not torch.equal(
                state["model_state"][branch], alternate["model_state"][branch]
            )

    (row,) = ssl["history"]
    guide = ssl["prognosis_guidance"]
    assert row["geometry_loss"] > 0 and row["auxiliary_dss_nll"] > 0
    expected = (
        row["loss"]
        + ssl["geometry_weight"] * row["geometry_loss"]
        + guide["weight"] * row["auxiliary_dss_nll"]
    )
    assert row["combined_loss"] == pytest.approx(expected)
    (check,) = guide["gradient_checks"]
    assert check["optimizer_step"] == 2
    for branch in ("fusion_cls", "synergy_cls"):
        norm = check["norms"]["weighted_dss"][branch]
        assert math.isfinite(norm) and norm > 0

    assert set(state) == {
        "architecture",
        "model_kwargs",
        "model_state",
        "probe_state",
        "probe_readout",
        "probe_feature_order",
    }
    with torch.random.fork_rng(devices=[]):
        model = BatchedMIIB(**state["model_kwargs"])
        model.load_state_dict(state["model_state"], strict=True)
    assert set(state["probe_state"]) == {"weight", "bias"}
    assert state["probe_state"]["weight"].shape == (4, 32)
