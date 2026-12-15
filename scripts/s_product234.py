"""Isolated S kernel term. Keep fixed-16 MIIB, 2 views and the original single Four head."""
import datetime as dt
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from scripts import rotate234 as ctrl
import numpy as np
import torch
from cancer_parity import discrete_nll

n = ctrl.n
m, r, v, o = n.m, n.r, n.v, n.o
ROOT = Path("s_product234")
S_WEIGHT = o.WEIGHT/3
ORIGINAL = n.geometry
KEYS = ("s_loss", "s_align", "old_vs_s", "old_u_vs_additive", "new_vs_additive", "target_norm")


def target(std, mean, clean):
    with torch.no_grad():
        path = o.unit(o.relation(std)+o.relation(mean))
        rna = o.relation(clean.clamp(-5.,5.))
        product = o.u_center(path*rna)
        return o.unit(product), o.unit(path+rna), product.norm()


def s_loss(cls, std, mean, clean, stats=None):
    if (len(cls) != 2 or cls[0].shape != cls[1].shape or cls[0].shape[1] % 4
            or not (len(std) == len(mean) == len(clean) == len(cls[0]) >= 4)):
        raise ValueError("Expected both aligned F/W/R/S training views")
    y, mix, norm = target(std, mean, clean)
    features = torch.stack([z.chunk(4, dim=1)[3] for z in cls])
    align = (o.relation(features)*y).sum(dim=(-2,-1)).mean()
    loss = 1.-align
    if stats is not None:
        with torch.no_grad():
            gram = v.miib.centered_unit_gram
            w = o.unit(gram(std)+gram(mean))
            old = w*gram(clean.clamp(-5.,5.))
            old = old-old.mean(0,keepdim=True)
            old = o.unit(old-old.mean(1,keepdim=True))
            raw_align = torch.stack([(gram(z)*old).sum() for z in features]).mean()
            stats.append(torch.stack([loss, align, raw_align, (o.unit(o.u_center(old))*mix).sum(),
                                      (y*mix).sum(), norm]).detach())
    return loss


def geometry(cls, std, mean, clean, stats=None):
    base, extra = ORIGINAL(cls, std, mean, clean)
    # Keep each of the three old offdiagonal terms at 0.25/3 and add the same for S.
    return base, extra + s_loss(cls, std, mean, clean, stats)/3


def fixed_train(primary, alternate, rna, device, folder, limit):
    monitor = []
    def measured(*args):
        return geometry(*args, stats=None if torch.is_grad_enabled() else monitor)
    with patch.object(n, "geometry", measured), patch.object(n, "benchmark", return_value={"skipped":True}):
        model, ssl = n.train(primary, alternate, rna, device, folder, limit, rotation=None)
    if len(monitor) != 19*ssl["epochs"] or ssl["steps"] != len(monitor):
        raise RuntimeError("Expected 19 updates and 19 fixed monitoring batches per epoch")
    values = torch.stack(monitor).double().cpu().numpy().reshape(ssl["epochs"],19,len(KEYS))
    if not np.isfinite(values).all() or values[:,:,-1].min() < 1e-8:
        raise RuntimeError("Nonfinite diagnostics or degenerate S product")
    rows = [dict(epoch=i+1, **dict(zip(KEYS, a.mean(0).tolist()))) for i,a in enumerate(values)]
    m.base.publish(folder/"s_monitor.json", rows)
    ssl["s_monitor"] = dict(first=rows[0],selected=rows[ssl["selected_epoch"]-1],last=rows[-1])
    return model, ssl


def reference(fold):
    result = ctrl.fixed_reference(fold)
    if result is None:
        raise ValueError("Completed original fixed-16 archive required")
    row, _, _ = result
    if "s_weight" in row or "s_monitor" in row["ssl"] or row["fold"] != fold:
        raise ValueError("Wrong control")
    return result


def paired(z, old_z, val, edges, prior, fold, folder):
    t, e = val
    y = m.base.discretize_labels(t,edges)
    baseline, risk0 = v.metrics(old_z, t, e, y)
    if not all(np.isclose(baseline[k],prior["scores"]["four"][k],rtol=0,atol=1e-6) for k in ("c","nll")):
        raise RuntimeError("Could not reproduce fixed-16 Four")
    score, risk = v.metrics(z,t,e,y)
    delta = {k:score[k]-baseline[k] for k in ("c","nll")}
    seed = v.SEED+fold
    change, c = v._fold_delta(dict(time=t,event=e,baseline=risk0,candidate=risk),
                              2000,np.random.default_rng(seed))
    def losses(a):
        return discrete_nll(torch.as_tensor(a),torch.as_tensor(y),torch.as_tensor(1-e),
                            alpha=.5,reduction="none").numpy()
    dn = losses(z)-losses(old_z)
    if not np.allclose([change,dn.mean()],[delta["c"],delta["nll"]],atol=1e-12,rtol=0):
        raise ValueError("Paired delta mismatch")
    weights = np.random.default_rng(seed).multinomial(len(e),np.full(len(e),1./len(e)),2000)
    draws = dict(c=c,nll=weights @ dn / len(e))
    np.savez(folder/"paired_fixed.npz",**draws)
    return dict(scores=dict(four=score),fixed16=baseline,delta=delta,gap=.68-score["c"],
                paired_ci95={k:np.nanquantile(a,[.025,.975]).tolist() for k,a in draws.items()})


def replay(task, folder, device, old):
    _,fold,manifest,ref,report = task
    prior,head,path = reference(fold)
    if old["scores"]["four"] != prior["references"]["v2"]:
        raise ValueError("V2 mismatch")
    encode = v.miib.encode_probe_features
    held = {}
    def capture(model,bags,rna,settings,device):
        # Monitor uses the cached fast encoder. Only the final pass reaches this adapter.
        if (len(bags) != 380 or len(rna) != 380 or held or model.training
                or any(p.requires_grad for p in model.parameters())):
            raise RuntimeError("Unexpected final encoding")
        held.update(bags=bags[304:],rna=rna[304:],settings=settings)
        return encode(model,bags,rna,settings,device)
    def compare(features,ref,edges,folder,fold):
        if features.shape[0] != 380 or len(ref["train"][0]) != 304 or len(ref["val"][0]) != 76:
            raise ValueError("Wrong patient split")
        # Sixth-round rank234 solver and grid only. No risk234 change here.
        selected,locked = o.fit_new(features[:304],ref["train"],edges,folder)
        z = r.logits(features[304:].astype(float),locked)
        state = torch.load(path,map_location="cpu",weights_only=True)
        if state["epoch"] != prior["ssl"]["selected_epoch"]:
            raise ValueError("Wrong fixed checkpoint")
        control = m.base.FlexibleMIIB(**state["model_kwargs"])
        control.load_state_dict(state["model_state"])
        control.to(device).eval().requires_grad_(False)
        x = encode(control,held["bags"],held["rna"],held["settings"],device)
        old_z = r.logits(x.numpy().astype(float),head)
        return dict(selected=selected,s_weight=S_WEIGHT,offdiag_weight=o.WEIGHT,
                    **paired(z,old_z,ref["val"],edges,prior,fold,folder))
    with patch.object(v,"train_encoder",fixed_train), patch.object(v,"compare",compare), \
            patch.object(v.miib,"encode_probe_features",capture):
        return v.run_fold(manifest,ref,report,fold,device,folder,100)


def summarize(root):
    data = json.loads((root/"summary.json").read_text())
    rows = data["folds"]
    if [row["fold"] for row in rows] != [2,3,4]:
        raise ValueError("Three complete folds required")
    intervals = {"c":[],"nll":[]}
    brief = []
    for row in rows:
        folder = root/f"fold{row['fold']}"
        if json.loads((folder/"report.json").read_text()) != row:
            raise RuntimeError("Fold mismatch")
        with np.load(folder/"paired_fixed.npz",allow_pickle=False) as a:
            for k in intervals:
                intervals[k].append(a[k])
        brief.append(dict(**{k:row[k] for k in ("fold","s_weight","fixed16","scores","delta","gap","paired_ci95","seconds")},
                          **{k:row["ssl"][k] for k in ("s_monitor","epochs","selected_epoch","steps")},
                          **{k:row["selected"][k] for k in ("factor","alpha")}))
    result=dict(folds=brief,macro=data["macro"]["four"],gap=data["gap"],seconds=data["seconds"],
                macro_delta={k:float(np.mean([a["delta"][k] for a in rows])) for k in intervals},
                macro_paired_ci95={k:np.nanquantile(np.mean(a,axis=0),[.025,.975]).tolist() for k,a in intervals.items()})
    m.base.publish(root/"brief.json",result)
    print(json.dumps(result,allow_nan=False))


if __name__ == "__main__":
    if sys.argv[1:] == ["--report"]:
        summarize(ROOT)
    else:
        if (dt.datetime.now().timestamp() >= dt.datetime.fromisoformat("2026-12-15T11:45:00+08:00").timestamp()
                or not os.path.samefile(9,"/data1/decur_runs/.blca234.lock")
                or not os.environ.get("CUDA_VISIBLE_DEVICES","").startswith("GPU-")):
            raise RuntimeError("Use s_product234.sh before 11:45 Beijing")
        for f in m.FOLDS:
            reference(f)
        m.main(replay,str(ROOT))
