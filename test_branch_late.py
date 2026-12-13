"""Synthetic checks for frozen single-modality CLS augmentation and equal late fusion."""

import numpy as np
import pytest
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits

from scripts.branch_late import BRANCH_JOINT, fit_branch_late
from survival_readout import RIDGE, Readout, fit_readout


WSI = {"mean": 1 / 3, "std": 1 / 3, "wsi_cls": 1 / 3}
RNA = {"rna": 2 / 3, "rna_cls": 1 / 3}


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    with threadpool_limits(limits=1):
        yield


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(314)
    n = 32
    time = np.repeat(np.arange(1, 17), 2)
    event = (np.arange(n) % 3 != 1).astype(float)
    labels = np.repeat(np.arange(4), 8)
    blocks = {
        k: (i + 1) * rng.normal(size=(n + 5, 7 if k == "rna" else 4)) - i
        for i, k in enumerate((*WSI, *RNA))
    }
    train = {k: x[:n] for k, x in blocks.items()}
    val = {k: x[n:] for k, x in blocks.items()}
    return train, time, event, labels, val


def test_joint_weights_split_modalities_and_keep_two_thirds_raw():
    assert BRANCH_JOINT == {
        "mean": 1 / 6,
        "std": 1 / 6,
        "wsi_cls": 1 / 6,
        "rna": 1 / 3,
        "rna_cls": 1 / 6,
    }
    for weights in (WSI, RNA):
        assert sum(BRANCH_JOINT[k] for k in weights) == pytest.approx(0.5)
    assert sum(BRANCH_JOINT[k] for k in ("rna", "mean", "std")) == pytest.approx(2 / 3)


def test_equal_coefficients_and_independent_intercept_equations(synthetic):
    train, time, event, labels, val = synthetic
    model = fit_branch_late(train, time, event, labels)
    assert isinstance(model, Readout)
    assert set(model.centers) == set(model.coefficients) == set(WSI) | set(RNA)
    branches = [fit_readout(train, time, event, labels, w) for w in (WSI, RNA)]
    for branch in branches:
        for k, beta in branch.coefficients.items():
            np.testing.assert_array_equal(model.centers[k], train[k].mean(0))
            np.testing.assert_allclose(model.coefficients[k], beta / 2, atol=1e-12, rtol=0)
    for data in (train, val):
        risk = np.mean([b.predict(data)[:, 0] - b.intercept[0] for b in branches], axis=0)
        np.testing.assert_allclose(model.predict(data), risk[:, None] + model.intercept, atol=1e-12)
    # Check each smoothed training score equation without the production offset solver.
    logits = model.predict(train)
    for k, b in enumerate(model.intercept):
        weights = (labels >= k) * (0.5 + 0.5 * event)
        observed = event[labels == k].sum()
        score = weights @ expit(logits[:, k]) - observed + expit(b) - 0.5
        assert abs(score) < 1e-9
    assert not np.allclose(model.intercept, np.mean([b.intercept for b in branches], axis=0))


def test_each_branch_solves_its_own_weighted_cox_equations_with_ties(synthetic):
    train, time, event, labels, _ = synthetic
    model = fit_branch_late(train, time, event, labels)
    for weights in (WSI, RNA):
        columns, slopes = [], []
        for k, w in weights.items():
            x = train[k] - train[k].mean(0)
            scale = np.sqrt(w / np.mean(np.sum(x**2, axis=1)))
            columns.append(x * scale)
            slopes.append(2 * model.coefficients[k][:, 0] / scale)
        design, beta = np.column_stack(columns), np.concatenate(slopes)
        risk = design @ beta
        # Enumerate the risk set separately for each event, including tied censorings.
        terms = []
        for i in np.flatnonzero(event):
            at_risk = time >= time[i]
            terms.append(softmax(risk[at_risk]) @ design[at_risk] - design[i])
        gradient = np.mean(terms, axis=0) + RIDGE * beta
        np.testing.assert_allclose(gradient, 0, rtol=0, atol=2e-6)


@pytest.mark.parametrize("changed, fixed", [(WSI, RNA), (RNA, WSI)])
def test_modality_models_fit_independently(synthetic, changed, fixed):
    train, time, event, labels, _ = synthetic
    original = fit_branch_late(train, time, event, labels)
    modified = dict(train)
    for key in changed:
        modified[key] = np.roll(train[key], 3, axis=0)
    after = fit_branch_late(modified, time, event, labels)
    for key in fixed:
        np.testing.assert_array_equal(after.coefficients[key], original.coefficients[key])
    for key in changed:
        assert not np.allclose(after.coefficients[key], original.coefficients[key])


def test_joint_cls_blocks_are_neither_required_nor_used(synthetic):
    train, time, event, labels, val = synthetic
    original = fit_branch_late(train, time, event, labels)
    extras = dict(fusion=np.full((len(time), 4), np.nan), synergy=np.full((len(time), 4), np.inf))
    with_extras = fit_branch_late({**train, **extras}, time, event, labels)
    np.testing.assert_array_equal(with_extras.intercept, original.intercept)
    for key in train:
        np.testing.assert_array_equal(with_extras.coefficients[key], original.coefficients[key])
    np.testing.assert_array_equal(with_extras.predict({**val, **extras}), original.predict(val))


def test_prediction_does_not_use_other_validation_patients_or_update_training_state(synthetic):
    train, time, event, labels, val = synthetic
    model = fit_branch_late(train, time, event, labels)
    before_train = model.predict(train).copy()
    before = model.predict(val)
    alone = model.predict({k: x[:1] for k, x in val.items()})
    np.testing.assert_allclose(alone, before[:1], rtol=0, atol=1e-12)
    for x in val.values():
        x[1:] += 1000
    after = model.predict(val)
    np.testing.assert_allclose(after[0], before[0], rtol=0, atol=1e-12)
    assert not np.allclose(after[1:], before[1:])
    np.testing.assert_array_equal(model.predict(train), before_train)
    with pytest.raises(ValueError, match="training features"):
        fit_branch_late({k: np.vstack((x, val[k])) for k, x in train.items()}, time, event, labels)


def test_bin_labels_calibrate_only_the_intercepts(synthetic):
    train, time, event, labels, _ = synthetic
    original = fit_branch_late(train, time, event, labels)
    changed = fit_branch_late(train, time, event, np.zeros_like(labels))
    for key in train:
        np.testing.assert_array_equal(changed.coefficients[key], original.coefficients[key])
    assert not np.allclose(original.intercept, changed.intercept)
