"""Audit the frozen Four head. No fitting of a second survival model or use of outer test."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from cancer_parity import discrete_nll
from scripts import noon234 as n

REPEATS = 2000
REFS = ("rotate","r100")
METRICS = ("c","nll")
KEYS = tuple(n.v.sr.CLS)


def _risk_and_jac(z):
    survival = np.cumprod(expit(-z),axis=-1)
    jac = expit(z)*np.cumsum(survival[...,::-1],axis=-1)[...,::-1]
    return -survival.sum(-1),jac


def explanation(features,head):
    """Decompose actual cumulative-survival risk by a straight path from the training center."""
    if tuple(head["keys"])!=KEYS or features.ndim!=2 or features.shape[1]%4:
        raise ValueError("Expected a normalized Four head in F/W/R/S order")
    x = (features.astype(float)-head["center"])*head["scale"]
    w = head["coef"]
    b = head["bias"]
    pieces = np.stack([a@c for a,c in zip(np.split(x,4,1),np.split(w,4,0))],axis=1)
    z = n.r.logits(features.astype(float),head)
    if not np.allclose(pieces.sum(1)+b,z,atol=1e-9,rtol=0):
        raise ValueError("Four logit reconstruction failed")
    # This integral is for interpretation only. Scoring uses the original metrics function.
    nodes,weights = np.polynomial.legendre.leggauss(64)
    path = b[None,None,:]+.5*(1+nodes[:,None,None])*(z-b)[None,:,:]
    gradient = (.5*weights[:,None,None]*_risk_and_jac(path)[1]).sum(0)
    contributions = (pieces*gradient[:,None,:]).sum(2)
    err = float(np.max(np.abs(contributions.sum(1)+_risk_and_jac(b)[0]-_risk_and_jac(z)[0])))
    if not np.isfinite(err) or err>1.e-8:
        raise ValueError("Four risk reconstruction failed")
    return dict(mean_abs_risk=dict(zip(KEYS,np.abs(contributions).mean(0).tolist())),
                max_reconstruction_error=err)


def training_audit(features,head):
    """Fixed training-only KRR diagnostic. Predict S features, never outcomes or risk."""
    parts = np.split(features.astype(float),4,1)
    s = parts[3]
    groups = dict(wsi=parts[1],rna=parts[2],fusion=parts[0],fwr=np.concatenate(parts[:3],1))
    folds = np.array_split(np.random.default_rng(n.v.SEED).permutation(len(s)),4)
    result = explanation(features,head)
    result["s_recovery_r2"] = {}
    for label,x in groups.items():
        loss,base = 0.,0.
        d = (x*x).sum(1)
        dist = np.maximum(d[:,None]+d[None,:]-2*x@x.T,0.)
        for va in folds:
            tr = np.setdiff1d(np.arange(len(s)),va)
            train = dist[np.ix_(tr,tr)]
            med = float(np.median(train[np.triu_indices(len(tr),1)]))
            if not np.isfinite(med) or med<=1.e-12:
                raise ValueError("Degenerate input to training-only diagnostic")
            k = np.exp(-.5*train/med)
            kv = np.exp(-.5*dist[np.ix_(va,tr)]/med)
            center = s[tr].mean(0)
            y = s[tr]-center
            pred = kv@np.linalg.solve(k+.05*np.eye(len(tr)),y)
            target = s[va]-center
            loss += float(np.square(pred-target).sum())
            base += float(np.square(target).sum())
        if not np.isfinite([loss,base]).all() or base<=1.e-12:
            raise ValueError("Degenerate held-out training S")
        result["s_recovery_r2"][label] = 1.-loss/base
    return result


def interval(x):
    valid = x[np.isfinite(x)]
    if len(x)!=REPEATS or np.isinf(x).any() or not len(valid):
        raise ValueError("Invalid paired bootstrap")
    return dict(ci95=np.quantile(valid,[.025,.975]).tolist(),valid=int(len(valid)))


def paired(z,controls,val,edges,fold,folder):
    """Both baseline checkpoints have already been loaded. Verify each before candidate scoring."""
    if set(controls)!=set(REFS) or fold not in n.m.FOLDS:
        raise ValueError("Both prespecified controls are required")
    t,e = val
    y = n.m.base.discretize_labels(t,edges)
    if z.shape!=(len(t),4) or len(t)!=76:
        raise ValueError("Wrong validation size")
    baseline = {}
    for label in REFS:
        old_z,expected = controls[label]
        if old_z.shape!=z.shape:
            raise ValueError("Misaligned control predictions")
        b,risk0 = n.v.metrics(old_z,t,e,y)
        if (not all(np.isclose(b[k],expected[k],rtol=0,atol=1.e-6) for k in METRICS)
                or b["pairs"]!=expected["pairs"]):
            raise RuntimeError("Cannot reproduce archived Four metrics: "+label)
        baseline[label] = b,risk0
    score,risk = n.v.metrics(z,t,e,y)
    if not np.allclose(risk,_risk_and_jac(z)[0],rtol=0,atol=1.e-12):
        raise RuntimeError("Unexpected risk convention")
    def losses(a):
        return discrete_nll(torch.as_tensor(a),torch.as_tensor(y),torch.as_tensor(1-e),
                            alpha=.5,reduction="none").numpy()
    refs = {}
    samples = {}
    seed = n.v.SEED+fold
    counts = np.random.default_rng(seed).multinomial(len(e),np.full(len(e),1./len(e)),REPEATS)
    for label in REFS:
        b,risk0 = baseline[label]
        change = {k:score[k]-b[k] for k in METRICS}
        point,c = n.v._fold_delta(dict(time=t,event=e,baseline=risk0,candidate=risk),REPEATS,
                                  np.random.default_rng(seed))
        dn = losses(z)-losses(controls[label][0])
        if dn.shape!=(len(t),) or not np.allclose([point,dn.mean()],[change["c"],change["nll"]],
                                                rtol=0,atol=1e-12):
            raise ValueError("Paired C/NLL mismatch")
        draws = dict(c=c,nll=counts@dn/len(e))
        samples.update({label+"_"+k:a for k,a in draws.items()})
        refs[label] = dict(baseline=b,delta=change,paired={k:interval(a) for k,a in draws.items()})
    np.savez(folder/"paired.npz",**samples)
    return dict(scores=dict(four=score),gap=.68-score["c"],reached=bool(score["c"]>=.68),
                comparisons=refs)


def summarize(root):
    root = Path(root)
    data = json.loads((root/"summary.json").read_text(encoding="utf8"))
    rows = data["folds"]
    if [a["fold"] for a in rows]!=[2,3,4]:
        raise ValueError("Incomplete 234")
    brief = []
    draws = {label+"_"+k:[] for label in REFS for k in METRICS}
    for a in rows:
        fold = a["fold"]
        folder = root/f"fold{fold}"
        ssl = a["ssl"]
        if (json.loads((folder/"report.json").read_text(encoding="utf8"))!=a
                or (a["train"],a["val"],ssl["batch"],ssl["steps"])!=(304,76,16,19*ssl["epochs"])
                or set(a["scores"])!={"four"} or not 20<=ssl["selected_epoch"]<=ssl["epochs"]<=100
                or ssl["selected_epoch"]!=ssl["s_monitor"]["selected"]["epoch"]
                or a["gap"]!=.68-a["scores"]["four"]["c"]):
            raise ValueError("Inconsistent completed fold")
        with np.load(folder/"paired.npz",allow_pickle=False) as z:
            for label in REFS:
                comparison = a["comparisons"][label]
                for k in METRICS:
                    key = label+"_"+k
                    if (interval(z[key])!=comparison["paired"][k] or not np.isclose(
                            a["scores"]["four"][k]-comparison["baseline"][k],comparison["delta"][k],
                            atol=1.e-12,rtol=0)):
                        raise ValueError("Paired result mismatch")
                    draws[key].append(z[key])
        brief.append(dict(**{k:a[k] for k in ("fold","scores","gap","reached","comparisons","seconds",
                                               "training_diagnostics")},
                          **{k:ssl[k] for k in ("epochs","steps","selected_epoch","s_monitor")},
                          cv={k:a["selected"][k] for k in ("factor","alpha","mean_c","nll")}))
    macro = {k:float(np.mean([a["scores"]["four"][k] for a in rows])) for k in METRICS}
    if macro!=data["macro"]["four"] or not np.isclose(data["gap"],.68-macro["c"]):
        raise ValueError("Macro mismatch")
    comparisons = {}
    for label in REFS:
        comparisons[label] = {
            k:dict(delta=float(np.mean([a["comparisons"][label]["delta"][k] for a in rows])),
                   **interval(np.mean(draws[label+"_"+k],axis=0))) for k in METRICS}
    result = dict(folds=brief,macro=macro,gap=data["gap"],all_reached=all(a["reached"] for a in rows),
                  macro_comparisons=comparisons,seconds=data["seconds"],primary="rotate")
    n.m.base.publish(root/"brief.json",result)
    return result
