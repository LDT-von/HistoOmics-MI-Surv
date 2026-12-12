"""Compare site-pair aggregation to direct patient deletion and an independent concordance evaluator."""

import numpy as np
import pytest
from sksurv.metrics import concordance_index_censored

from scripts.paired_guided_blca import SEEDS
from scripts.patch_mass_sites import leave_one, site_decomposition, split_pairs
from scripts.site_survival import pair_matrices


def test_ties_and_empty_components():
    t = np.array([1, 1, 2])
    e = np.array([1, 0, 1])
    risks = dict(a=np.array([1.0, 1.0, 0.0]), b=np.array([1.0, 0.0, 1.0]))
    x = split_pairs(pair_matrices(t, e, np.array([0, 0, 1]), risks), "a", "b")
    assert x["within"]["pairs"] == 1
    assert x["within"]["contribution"] == 0.25
    assert x["across"]["contribution"] == -0.25
    m = pair_matrices(t, e, np.arange(3), risks)
    y = split_pairs(m, "a", "b")
    assert y["within"]["delta"] is None
    assert y["within"]["contribution"] == 0
    assert leave_one([m], 3, "a", "b") == dict(valid=2, min=-0.5, max=0.5, positive=1, negative=1)
    with pytest.raises(ValueError):
        split_pairs(dict(count=np.zeros((3, 3))), "a", "b")


def test_site_deltas_match_deleting_patients_across_all_folds_and_both_seeds():
    g = np.random.default_rng(43)
    rows, preds = [], []

    def score(p, z, keep):
        return concordance_index_censored(p["event"][keep].astype(bool), p["time"][keep], z[keep])[0]

    for n in (18, 31, 26):
        p = dict(
            time=np.arange(n),
            event=np.arange(n) % 3 != 1,
            sites=np.arange(n) % 4,
            risks={s: dict(a=g.integers(0, 5, size=n).astype(float), b=g.normal(size=n)) for s in SEEDS},
        )
        keep = np.ones(n, dtype=bool)
        rows.append(
            dict(
                scores={
                    s: {k: dict(c=score(p, z, keep)) for k, z in risks.items()}
                    for s, risks in p["risks"].items()
                }
            )
        )
        preds.append(p)
    result = site_decomposition(preds, rows, [("a", "b")])["b_minus_a"]

    def difference(site):
        return np.mean(
            [
                score(p, p["risks"][s]["b"], p["sites"] != site)
                - score(p, p["risks"][s]["a"], p["sites"] != site)
                for p in preds
                for s in SEEDS
            ]
        )

    values = [difference(i) for i in range(4)]
    assert result["delete_one"]["valid"] == 4
    assert result["delete_one"]["min"] == pytest.approx(min(values))
    assert result["delete_one"]["max"] == pytest.approx(max(values))
    assert sum(r["contribution"] for r in result["summary"].values()) == pytest.approx(difference(-1))
    rows[0]["scores"][SEEDS[0]]["a"]["c"] += 0.05
    with pytest.raises(AssertionError):
        site_decomposition(preds, rows, [("a", "b")])
