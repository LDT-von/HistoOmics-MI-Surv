"""One pre-registered contrast. Reuse r100 exactly and change only the Four ranking score."""
import csv
import json
from pathlib import Path
from unittest.mock import patch

from scripts import risk234 as q
import numpy as np

m, r, v = q.m, q.r, q.v
ROOT = Path("risk_paired234")
PROTOCOL = "0967c2bddb2366854d4e51ff6efe5f61f500ec3a052cab03b7581965038cf89f"
CONFIG = {2: (1., 2.), 3: (.25, 2.), 4: (.25, .5)}
ORIGINAL_SCORE = q.score_locked


def reference(fold):
    row, head, checkpoint = q.n.reference(fold)
    conf = row["selected"]
    if (row["fold"] != fold or (conf["factor"], conf["alpha"]) != CONFIG[fold]
            or row["ssl"]["steps"] != 3800 or len(conf["inner"]) != 4):
        raise ValueError("Expected the frozen r100 selection")
    return row, head, checkpoint


def credit(time, event, old_risk, new_risk, old_c, new_c):
    """Account for transitions, including ties, at the project's concordance tolerance."""
    i, j = r.pairs(time, event)

    def points(risk):
        d = risk[i] - risk[j]
        if not np.isfinite(d).all():
            raise ValueError("Non-finite pair scores")
        return np.where(abs(d) <= 1e-8, 0.5, (d > 0).astype(float))

    before, after = points(old_risk), points(new_risk)
    if not np.allclose([before.mean(), after.mean()], [old_c, new_c], atol=1e-12, rtol=0):
        raise ValueError("Pair counts disagree with original Harrell C")
    delta = after - before
    return dict(pairs=len(i), corrected=int((delta == 1).sum()), broken=int((delta == -1).sum()),
                half_gain=int((delta == .5).sum()), half_loss=int((delta == -.5).sum()),
                unchanged=int((delta == 0).sum()), net=float(delta.sum()))


def check_metric(found, expected):
    if (found["pairs"] != expected["pairs"]
            or not all(np.isclose(found[k], expected[k], atol=1e-6, rtol=0) for k in ("c", "nll"))):
        raise ValueError("Frozen Four metric mismatch")


def train_locked(x, tr, edges, folder, previous, fold, prior):
    """Four conditional internal folds for diagnosis only. No new grid or selection."""
    t, e = tr
    if len(t) != 304 or len(x) != len(t) or not np.isfinite(x).all():
        raise ValueError("Invalid training split")
    y = m.base.discretize_labels(t, edges)
    factor, alpha = CONFIG[fold]
    trials, heads, rows = [], [], []
    cv = m.StratifiedKFold(4, shuffle=True, random_state=v.SEED)
    for k, (a, b) in enumerate(cv.split(x, e)):
        args = (r.design(x[a]), t[a], e[a], y[a], factor, alpha)
        old = r.solve(*args)
        z0 = r.logits(x[b], old)
        baseline, risk0 = v.metrics(z0, t[b], e[b], y[b])
        check_metric(baseline, prior["selected"]["inner"][k])
        new = q.solve(*args, trials)
        heads.append(new)
        z1 = r.logits(x[b], new)
        score, risk1 = v.metrics(z1, t[b], e[b], y[b])
        rows.append(dict(r100=baseline, aligned=score, proxy=q.reversals(z0, t[b], e[b]),
                         transitions=credit(t[b], e[b], risk0, risk1, baseline["c"], score["c"])))
    cv_mean = {name: {metric: float(np.mean([row[name][metric] for row in rows]))
                      for metric in ("c", "nll")} for name in ("r100", "aligned")}
    cv_mean["delta"] = {k: cv_mean["aligned"][k] - cv_mean["r100"][k] for k in ("c", "nll")}
    counts = {k: sum(row["proxy"][k] for row in rows) for k in ("pairs", "flips", "ties_either")}
    counts["fraction"] = counts["flips"] / counts["pairs"]
    # A diagnostic bound on changing the order of FIXED logits, not on relearning coefficients.
    counts["fixed_logits_bound"] = (counts["flips"] + .5*counts["ties_either"]) / counts["pairs"]
    summary = dict(means=cv_mean, proxy=counts, inner=rows)
    data = r.design(x)
    before = r.logits(x, previous)
    recovered = r.logits(x, r.solve(data, t, e, y, factor, alpha))
    if not np.allclose(before, recovered, rtol=0, atol=1e-5):
        raise ValueError("Stored and refit r100 training logits disagree")
    head = q.solve(data, t, e, y, factor, alpha, trials)
    if len(trials) != 5:
        raise RuntimeError("Expected four diagnostic fits and one final fit")
    explanation = q.audit.explain_train(x, t, e, y, heads, q.risk_jac)
    m.base.publish(folder / "paired_cv.json", summary)
    m.base.publish(folder / "optimization.json", trials)
    m.base.publish(folder / "explanation.json", explanation)
    np.savez(folder / "four.npz", **head)
    selected = dict(factor=factor, alpha=alpha, mean_c=cv_mean["aligned"]["c"],
                    nll=cv_mean["aligned"]["nll"], source="r100_locked")
    solver = dict(max_grad=max(s["grad_inf"] for f in trials for s in f["starts"]),
                  max_spread=max(f["spread"] for f in trials), final=trials[-1])
    return head, dict(selected=selected, diagnostic_cv=summary, solver=solver, explanation=explanation,
                      training=dict(r100=q.reversals(before, t, e),
                                    aligned=q.reversals(r.logits(x, head), t, e)))


def score_once(x, val, edges, previous, head, expected, fold, folder):
    # Capture the two vectors already returned by the original evaluator. Do not rescore.
    values = []
    metric = v.metrics

    def capture(*args):
        row, risk = metric(*args)
        values.append(risk)
        return row, risk

    with patch.object(v, "metrics", capture):
        out = ORIGINAL_SCORE(x, val, edges, previous, head, expected, fold, folder)
    if len(values) != 2 or len(x) != 76:
        raise ValueError("Expected one baseline and one candidate evaluation")
    check_metric(out["r100"], expected)
    out["transitions"] = credit(*val, *values, out["r100"]["c"], out["scores"]["four"]["c"])
    return out


def replay(task, folder, device, old):
    fold = task[1]
    prior, previous, checkpoint = reference(fold)

    def fit(x, tr, edges, dest, original):
        return train_locked(x, tr, edges, dest, original, fold, prior)

    with patch.object(q.n, "reference", return_value=(prior, previous, checkpoint)), \
            patch.object(q, "fit_train", fit), patch.object(q, "score_locked", score_once):
        return q.replay(task, folder, device, old)


def report(root):
    q.aggregate(root)
    full = json.loads((root / "comparison.json").read_text(encoding="utf8"))
    brief = {k: full[k] for k in ("macro", "r100", "gap", "macro_delta", "macro_paired", "all_reached")}
    brief["study"] = "risk_paired234"
    brief["folds"] = []
    for row in full["folds"]:
        sel, cv = row["selected"], row["diagnostic_cv"]
        trans = row["transitions"]
        if ((sel["factor"], sel["alpha"]) != CONFIG[row["fold"]] or sel["source"] != "r100_locked"
                or (row["train"], row["val"]) != (304, 76)
                or trans["pairs"] != row["scores"]["four"]["pairs"]
                or abs(trans["net"]/trans["pairs"] - row["delta"]["c"]) > 1e-12):
            raise ValueError("Unexpected paired summary")
        item = {key: row[key] for key in ("fold", "r100", "scores", "delta", "gap", "paired", "transitions")}
        item.update(factor=sel["factor"], alpha=sel["alpha"], cv=cv["means"], proxy=cv["proxy"],
                    max_grad=row["solver"]["max_grad"], max_spread=row["solver"]["max_spread"],
                    train_scale=row["training"]["r100"], abs_risk=row["explanation"]["mean_abs_risk"],
                    max_sum_error=max(p["risk_sum_error"] for p in row["explanation"]["inner"]))
        brief["folds"].append(item)
    json.dumps(brief, allow_nan=False)
    m.base.publish(root / "paired_brief.json", brief)


def scoped_tasks(args):
    """Use original queue metadata and checksums, only the requested three sets of input files."""
    if args.cancers!=["blca"] or args.folds!=[2,3,4] or args.encoder!="uni" or args.inputs:
        raise ValueError("Fixed task list only")
    jobs = m.base.jobs(args.runs,"uni",["blca"])["blca"]
    seen = set()
    roster = None
    for fold in args.folds:
        folder,report = jobs[fold]
        if (report["endpoint"]!="DSS" or report["rna_scaling"]!="clamp" or "prognosis_guidance" in report["ssl"]
                or report["train_patients"]!=304 or report["validation_patients"]!=76):
            raise ValueError("Unexpected archived cohort")
        paths = {}
        hashes = report["input_sha256"]
        needed = {hashes["manifest"],hashes["survival_reference"]}
        roots = [m.base.DEFAULT/"MULTICANCER_5FOLD_INPUTS"/f"blca_fold{fold}",folder]
        for root in roots:
            for p in root.rglob("*.csv"):
                if ("test" in str(p.relative_to(root)).lower()
                        or not any(k in p.name.lower() for k in ("manifest","reference"))):
                    continue
                key = m.base.digest(p)
                if key in needed:
                    paths.setdefault(key,p)
        if set(paths)!=needed:
            raise ValueError(f"Missing original fold {fold} manifest or reference in scoped input roots")
        manifest,ref = paths[hashes["manifest"]],paths[hashes["survival_reference"]]
        m.base.identity(manifest,ref,report)
        with ref.open(encoding="utf-8-sig",newline="") as stream:
            records = list(csv.DictReader(stream))
        if any(p["split"].strip() not in ("train","val") for p in records):
            raise ValueError("Only original train/val allowed")
        current = {p["patient_id"].strip():(float(p["time"]),float(p["event"])) for p in records}
        valid = {p["patient_id"].strip() for p in records if p["split"].strip()=="val"}
        m.base.sites_for(list(current))
        if (len(current)!=len(records) or len(current)!=380 or len(valid)!=76 or seen.intersection(valid)
                or (roster is not None and roster!=current)):
            raise ValueError("Unexpected membership in the original three folds")
        roster = current
        seen.update(valid)
        t,e = zip(*(a for key,a in current.items() if key not in valid))
        m.base.checked_edges(t,e,report)
        yield "blca",fold,manifest,ref,report


def main():
    import sys
    from scripts import risk_paired_guard as guard
    guard.check_child()
    if sys.argv[1:] == ["--report"]:
        return report(ROOT)
    if (sys.argv[1:] not in ([], ["--run"]) or list(m.FOLDS) != [2, 3, 4] or v.SEED != 13
            or v.signature() != PROTOCOL or q.n.o.WEIGHT != .25):
        raise RuntimeError("Only the fixed BLCA 2/3/4 protocol is permitted")
    for fold in m.FOLDS:
        reference(fold)
    with patch.object(m.base, "discover", scoped_tasks):
        m.main(replay, str(ROOT))


if __name__ == "__main__":
    main()
