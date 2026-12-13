"""Analytic expectation of within-site permutation scores on fixed patients, without Monte Carlo noise."""

import numpy as np


def _concordance(diff):
    return (diff > 1e-8).astype(float) + 0.5 * (np.abs(diff) <= 1e-8)


def expected_fold(fold, method):
    """Return [seed, metric] expectations and exact changes on this validation fold."""
    s, t, e = (np.asarray(fold[k]) for k in ("sites", "time", "event"))
    risk, loss = (np.asarray(fold[k][method]) for k in ("risks", "losses"))
    allowed = s[:, None] == s[None, :]
    if (
        risk.ndim != 3
        or risk.shape[1:] != allowed.shape
        or loss.shape != risk.shape
        or not np.isfinite(risk[:, allowed]).all()
        or not np.isfinite(loss[:, allowed]).all()
    ):
        raise ValueError("Invalid pairing scores")
    i, j = np.nonzero((e[:, None] == 1) & ((t[:, None] < t) | ((t[:, None] == t) & (e == 0))))
    if not len(i):
        raise ValueError("No comparable pairs")
    within = s[i] == s[j]
    real = _concordance(risk[:, i, i] - risk[:, j, j])
    expected = np.empty_like(real)
    # Each ordered pair of distinct donors in a site has probability 1/(m*(m-1)).
    # Separate sites have independent permutations, hence the denominator m_i*m_j.
    different = ~np.eye(len(s), dtype=bool)
    for start in range(0, len(i), 64):
        part = slice(start, start + 64)
        a, b = i[part], j[part]
        valid = allowed[a, :, None] & allowed[b, None, :] & different
        row, left, right = np.nonzero(valid)
        credit = _concordance(risk[:, a[row], left] - risk[:, b[row], right])
        totals = np.stack([np.bincount(row, weights=x, minlength=len(a)) for x in credit])
        expected[:, part] = totals / valid.sum(axis=(1, 2))
    true_loss = np.diagonal(loss, axis1=1, axis2=2).mean(axis=1)
    permuted_loss = (np.where(allowed, loss, 0).sum(axis=2) / allowed.sum(axis=1)).mean(axis=1)
    delta = real - expected
    return dict(
        observed_c=real.mean(axis=1),
        expected_c=expected.mean(axis=1),
        drop_c=delta.mean(axis=1),
        within_contribution=delta[:, within].sum(axis=1) / len(i),
        across_contribution=delta[:, ~within].sum(axis=1) / len(i),
        observed_nll=true_loss,
        expected_nll=permuted_loss,
        rise_nll=permuted_loss - true_loss,
    )


def exact_expectation(folds, simulation):
    result = {}
    for name, report in simulation["methods"].items():
        values = [expected_fold(f, name) for f in folds]
        stack = {key: np.stack([r[key] for r in values]) for key in values[0]}
        np.testing.assert_allclose(
            stack["drop_c"],
            stack["within_contribution"] + stack["across_contribution"],
            rtol=0,
            atol=1e-12,
        )
        for metric in ("c", "nll"):
            for arm, key in (("original", "observed_"), ("permuted", "expected_")):
                rec = report[metric][arm]
                error = abs(rec["mean"] - stack[key + metric].mean())
                if error > 1e-11 + 8 * rec.get("mc_se", 0.0):
                    raise ValueError(f"Analytic and simulated {name} {metric} disagree")
        result[name] = {
            k: dict(
                mean=float(v.mean()), per_seed=v.mean(axis=0).tolist(), per_fold=v.mean(axis=1).tolist()
            )
            for k, v in stack.items()
        }
    return result
