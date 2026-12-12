"""The optional geometry loss must use pre-projection CLS and unlabelled training inputs."""

import json
import numpy as np
import pytest
import torch

from comparison_miib import centered_unit_gram, cls_geometry_loss, FullQueryMIIB, fit_miib
from scripts.replay_survival_queue import jobs


def test_centered_kernel_translation_scale_and_rank():
    g = torch.Generator().manual_seed(5)
    x = torch.randn(9, 24, generator=g)
    k = centered_unit_gram(x)
    torch.testing.assert_close(k, centered_unit_gram(3 * x + 5))
    torch.testing.assert_close(k.sum(0), torch.zeros(9), atol=2e-6, rtol=0)
    assert k.norm().item() == pytest.approx(1.0)
    assert centered_unit_gram(torch.ones(9, 24)).count_nonzero() == 0


def test_loss_invariant_to_patient_order_and_gradients_reach_both_pools():
    torch.manual_seed(31)
    model = FullQueryMIIB(8, 13, heads=2)
    p = [torch.randn(1, k, 8) for k in range(1, 9)]
    rna = torch.randn(8, 13)
    views = [model.ssl_view(p, rna, 0.2, return_cls=True)[1] for _ in range(2)]
    rng = torch.get_rng_state()
    loss = cls_geometry_loss(views, p, rna)
    assert torch.equal(rng, torch.get_rng_state())
    rev = cls_geometry_loss([x.flip(0) for x in views], p[::-1], rna.flip(0))
    torch.testing.assert_close(loss, rev)
    assert 0 <= loss.item() <= 1.0
    loss.backward()
    assert all(
        torch.isfinite(x.cls.grad).all() and x.cls.grad.norm() > 0 for x in (model.fusion, model.synergy)
    )
    assert all(x.grad is None for x in model.project.parameters())


def test_geometry_target_is_detached_and_constant_inputs_are_finite():
    torch.manual_seed(16)
    p = [torch.zeros(1, 3, 8, requires_grad=True) for _ in range(4)]
    rna = torch.ones(4, 13, requires_grad=True)
    cls = torch.randn(4, 32, requires_grad=True)
    loss = cls_geometry_loss([cls], p, rna)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(cls.grad).all()
    assert all(x.grad is None for x in p) and rna.grad is None


@pytest.mark.parametrize("w", [-0.1, np.nan, np.inf])
def test_illegal_weight(w):
    with pytest.raises(ValueError, match="geometry_weight"):
        fit_miib(None, None, None, None, None, None, None, geometry_weight=w)


def test_replay_refuses_mixed_pretraining(tmp_path):
    for i in range(5):
        p = tmp_path / f"f{i}"
        p.mkdir()
        r = dict(
            pathology_features="uni",
            fold=f"blca_fold{i}",
            results={"four": {}},
            ssl=dict(epochs=20, geometry_weight=1.0),
            probe_epochs=15,
            initialization_seed=3,
            stage_one_method="miib_geometry",
            patch_budget=4096,
            patient_batch_size=8,
            schedule_seed=3,
        )
        (p / "report.json").write_text(json.dumps(r))
    assert len(jobs(tmp_path, "uni", None, 1.0)["blca"]) == 5
    with pytest.raises(ValueError, match="protocol"):
        jobs(tmp_path, "uni", None)
    r["ssl"]["geometry_weight"] = 0.5
    (p / "report.json").write_text(json.dumps(r))
    with pytest.raises(ValueError, match="protocol"):
        jobs(tmp_path, "uni", None, 1.0)
