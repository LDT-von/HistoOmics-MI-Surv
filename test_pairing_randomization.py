"""Synthetic reference checks for within-site pathology reassignment."""

import json

import numpy as np
import pytest
from sksurv.metrics import concordance_index_censored

from scripts.pairing_randomization import pairing_randomization


def _fixtures():
    rng = np.random.default_rng(507)
    folds = []
    for ids in ([1, 1, 3, 5, 5, 5], [3, 3, 1, 1, 8]):
        sites = np.array(ids)
        n = len(ids)
        allowed = sites[:, None] == sites
        risks, losses = {}, {}
        for method in ("mixed", "late", "other"):
            risks[method] = np.where(allowed, rng.normal(size=(2, n, n)), np.nan)
            losses[method] = np.where(allowed, rng.uniform(size=(2, n, n)), np.nan)
        # A tied-time event/censor comparison at the edge of the risk tolerance.
        risks["late"][0, 0, :2] = 1e-8
        risks["late"][1, 0, :2] = 1.01e-8
        risks["late"][:, 1, :2] = 0
        folds.append(
            dict(
                sites=sites,
                time=np.array([1, 1, 1, 3, 2, 5])[:n],
                event=np.array([1, 0, 1, 1, 0, 1])[:n],
                risks=risks,
                losses=losses,
            )
        )
    return folds


def _explicit(folds, repeats, seed):
    rng = np.random.default_rng(seed)
    shape = (len(folds), 2, repeats + 1)
    names = folds[0]["risks"]
    scores = {k: {m: np.empty(shape) for m in ("c", "nll")} for k in names}
    changed = 0
    for i, fold in enumerate(folds):
        ids = fold["sites"]
        groups = [[j for j, code in enumerate(ids) if code == site] for site in sorted(set(ids))]
        for draw in range(repeats + 1):
            donors = list(range(len(ids)))
            if draw:
                for group in groups:
                    if len(group) > 1:
                        for person, donor in zip(group, rng.permutation(group)):
                            donors[person] = donor
                changed += sum(k != donor for k, donor in enumerate(donors))
            for name in names:
                for s in range(2):
                    risk = np.array([fold["risks"][name][s, k, j] for k, j in enumerate(donors)])
                    loss = np.array([fold["losses"][name][s, k, j] for k, j in enumerate(donors)])
                    scores[name]["c"][i, s, draw] = concordance_index_censored(
                        fold["event"].astype(bool), fold["time"], risk, tied_tol=1e-8
                    )[0]
                    scores[name]["nll"][i, s, draw] = loss.mean()
    return scores, changed


def _check_summary(report, data):
    if data.ndim == 3:
        draws = data.mean(axis=(0, 1))
        expected = np.percentile(draws, [2.5, 97.5])
        np.testing.assert_allclose(report["permutation_q025_q975"], expected, atol=1e-13)
        assert report["mc_se"] == pytest.approx(np.std(draws, ddof=1) / np.sqrt(len(draws)))
        data = data.mean(axis=-1)
    assert report["mean"] == pytest.approx(data.mean())
    np.testing.assert_allclose(report["per_seed"], data.mean(axis=0), atol=1e-13)
    np.testing.assert_allclose(report["per_fold"], data.mean(axis=1), atol=1e-13)
    np.testing.assert_allclose(report["per_fold_seed"], data, atol=1e-13)


def test_shared_permutations_match_independent_scalar_reference():
    folds = _fixtures()
    repeats, seed = 39, 71
    result = pairing_randomization(folds, repeats=repeats, seed=seed)
    json.dumps(result, allow_nan=False)
    scores, changed = _explicit(folds, repeats, seed)
    for name in scores:
        for metric, sign in (("c", 1), ("nll", -1)):
            raw = scores[name][metric]
            ref = scores["late"][metric]
            lost = sign * (raw[..., :1] - raw[..., 1:])
            excess = lost - sign * (ref[..., :1] - ref[..., 1:])
            report = result["methods"][name][metric]
            _check_summary(report["original"], raw[..., 0])
            _check_summary(report["permuted"], raw[..., 1:])
            _check_summary(report["degradation"], lost)
            _check_summary(report["excess_vs_reference"], excess)
    coverage = result["coverage"]
    assert coverage["patients"] == 11 and coverage["groups"] == 6
    assert coverage["exchangeable_groups"] == 4 and coverage["exchangeable_patients"] == 9
    assert coverage["expected_changed"] == 5
    assert coverage["expected_changed_fraction"] == pytest.approx(5 / 11)
    assert coverage["macro_expected_changed_fraction"] == pytest.approx((3 / 6 + 2 / 5) / 2)
    assert coverage["realized_changed_fraction"] == pytest.approx(changed / (repeats * 11))
    assert [r["expected_changed"] for r in coverage["per_fold"]] == [3, 2]


def test_signs_identity_draws_and_reversing_the_reference():
    # One tied-time pair, correctly ranked on the diagonal, reversed off it.
    paired = np.tile(np.array([[1.0, 0.0], [1.0, 0.0]]), (2, 1, 1))
    fixed = np.tile(np.array([[1.0, 1.0], [0.0, 0.0]]), (2, 1, 1))
    wrong_donor = np.tile(1.0 - np.eye(2), (2, 1, 1))
    fold = dict(
        time=[1, 1],
        event=[1, 0],
        sites=[3, 3],
        risks=dict(late=fixed, joint=paired),
        losses=dict(late=fixed, joint=wrong_donor),
    )
    result = pairing_randomization([fold], repeats=401)
    changed = result["coverage"]["realized_changed_fraction"]
    assert 0 < changed < 1
    reversed_result = pairing_randomization([fold], reference="joint", repeats=401)
    for metric in ("c", "nll"):
        report = result["methods"]["joint"][metric]
        assert report["degradation"]["mean"] == pytest.approx(changed)
        assert report["excess_vs_reference"]["mean"] == pytest.approx(changed)
        assert report["degradation"]["permutation_q025_q975"] == [0.0, 1.0]
        assert reversed_result["methods"]["late"][metric]["excess_vs_reference"][
            "mean"
        ] == pytest.approx(-changed)


def test_singleton_sites_and_one_repeat():
    folds = _fixtures()
    for fold in folds:
        fold["sites"] = np.arange(len(fold["sites"]))
    result = pairing_randomization(folds, repeats=1)
    assert result["coverage"]["exchangeable_groups"] == 0
    assert result["coverage"]["expected_changed_fraction"] == 0
    for method in result["methods"].values():
        for report in method.values():
            assert report["permuted"]["mc_se"] is None
            assert report["degradation"]["mean"] == 0
            assert report["excess_vs_reference"]["permutation_q025_q975"] == [0.0, 0.0]


def test_method_order_does_not_change_permutations():
    folds = _fixtures()
    first = pairing_randomization(folds, repeats=273)
    for fold in folds:
        for key in ("risks", "losses"):
            fold[key] = dict(reversed(list(fold[key].items())))
    assert pairing_randomization(folds, repeats=273) == first


@pytest.mark.parametrize(
    "bad",
    [
        {"sites": [1.0, 1.0, 3.0, 5.0, 5.0, 5.0]},
        {"sites": [1] * 5},
        {"event": [0] * 6},
        {"event": [1] * 5 + [2]},
        {"time": [0, 0, 1, 1, 2, np.nan]},
        {"risks": {}},
        {"losses": {"late": np.zeros((2, 6, 6))}},
    ],
)
def test_invalid_folds(bad):
    folds = _fixtures()
    folds[0].update(bad)
    with pytest.raises(ValueError):
        pairing_randomization(folds, repeats=3)


@pytest.mark.parametrize("key", ["risks", "losses"])
def test_invalid_within_site_cell_or_seed_shape(key):
    folds = _fixtures()
    folds[1][key]["late"][1, 0, 1] = np.nan
    with pytest.raises(ValueError, match="within-site"):
        pairing_randomization(folds, repeats=3)
    folds[1][key]["late"] = folds[1][key]["late"][:1]
    with pytest.raises(ValueError):
        pairing_randomization(folds, repeats=3)


@pytest.mark.parametrize(
    "args", [{"repeats": 0}, {"repeats": 1.1}, {"repeats": True}, {"seed": -1}, {"reference": "absent"}]
)
def test_invalid_arguments(args):
    with pytest.raises(ValueError):
        pairing_randomization(_fixtures(), **args)
