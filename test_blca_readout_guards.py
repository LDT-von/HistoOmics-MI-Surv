"""CPU checks for optimization, convergence guards and equal total block scaling."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cancer_parity import discrete_nll, discretize_labels
from scripts import blca_two_heads as two


@pytest.fixture
def cohort():
    rng = np.random.default_rng(1214)
    x = rng.standard_normal((100, 8))
    time = np.arange(1, 101, dtype=float)
    event = (time % 3 != 0).astype(float)
    edges = np.array([-np.inf, 20, 40, 60, np.inf])
    ref = dict(train=(time[:80], event[:80]), val=(time[80:], event[80:]))
    return x, ref, edges


def test_objective_matches_patientwise_nll_and_directional_derivative(monkeypatch, cohort):
    x, ref, edges = cohort
    time, event = ref["train"]
    labels = discretize_labels(time, edges)
    design = x[: len(time)]
    minimize = two.minimize
    inspected = []

    def verify(fun, x0, **kwargs):
        rng = np.random.default_rng(13)
        trial = x0 + rng.normal(scale=0.04, size=x0.shape)
        loss, gradient = fun(trial)
        theta = torch.tensor(trial.reshape(-1, 4), requires_grad=True)
        logits = torch.from_numpy(design) @ theta[:-1] + theta[-1]
        nll = discrete_nll(logits, torch.from_numpy(labels), torch.from_numpy(1 - event), alpha=0.5)
        reference = nll + 0.5 * 0.0075 * theta[:-1].square().sum()
        reference.backward()
        assert loss == pytest.approx(reference.item(), abs=1e-12)
        np.testing.assert_allclose(gradient, theta.grad.numpy().ravel(), rtol=1e-9, atol=1e-12)
        step = 1e-5
        direction = rng.standard_normal(trial.shape)
        direction /= np.linalg.norm(direction)
        fd = (fun(trial + step * direction)[0] - fun(trial - step * direction)[0]) / (2 * step)
        assert fd == pytest.approx(gradient @ direction, abs=1e-8)
        inspected.append(True)
        return minimize(fun, x0, **kwargs)

    monkeypatch.setattr(two, "minimize", verify)
    two.optimize(design, event, labels)
    assert inspected


@pytest.mark.parametrize("failure", ["abnormal", "false_convergence"])
def test_invalid_fit_cannot_produce_best_checkpoint(monkeypatch, cohort, tmp_path, failure):
    x, ref, edges = cohort
    minimize = two.minimize

    def inject(fun, x0, **kwargs):
        if failure == "abnormal":
            result = minimize(fun, x0, **kwargs)
            result.success = False
            result.message = "ABNORMAL"
            result.status = 2
            return result
        loss, gradient = fun(x0)
        assert np.max(np.abs(gradient)) > 1e-7
        return SimpleNamespace(
            fun=loss, jac=gradient, x=x0, nit=0, success=True, status=0, message="false convergence"
        )

    monkeypatch.setattr(two, "minimize", inject)
    with pytest.raises(RuntimeError):
        two.compare(np.tile(x, (1, 4)), ref, edges, tmp_path, 0)
    assert not list(tmp_path.glob("*_best.npz"))
    assert not (tmp_path / "delta.npy").exists()


def test_repeated_fusion_has_same_regularization_and_predictions(cohort, tmp_path):
    x, ref, edges = cohort
    repeated = np.tile(x, (1, 4))
    two.compare(repeated, ref, edges, tmp_path, 0)
    n = len(ref["train"][0])
    predictions = {}
    for name, features in (("four", repeated), ("single_fusion", x)):
        with np.load(tmp_path / f"{name}_best.npz", allow_pickle=False) as head:
            design = (features - head["center"]) * head["scale"]
            keys = head["keys"]
            for block in np.split(design[:n], len(keys), axis=1):
                assert np.square(block).sum() / n == pytest.approx(1 / len(keys))
            predictions[name] = design @ head["coef"] + head["intercept"]
    np.testing.assert_allclose(predictions["four"], predictions["single_fusion"], rtol=0, atol=5e-5)
