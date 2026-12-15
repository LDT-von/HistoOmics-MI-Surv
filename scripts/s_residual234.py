"""One new loss relative to the archived rotate234 experiment. Locked Four head only."""
import csv
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from scripts import rotate234 as ctrl
from scripts import s_residual_report as audit
from scripts.s_residual_loss import ResidualResident, BLOCK, SIGMA, RIDGE_FLOOR

n = ctrl.n
m,v,r = n.m,n.v,n.r
ROOT = Path("s_residual234")
ROTATE = Path("/data1/HistoOmics-rotate234.ir9HRyIJ/rotate234")
POLICY = "fixed_primary_rotate_secondary_v1"
PROTOCOL = "0967c2bddb2366854d4e51ff6efe5f61f500ec3a052cab03b7581965038cf89f"


def references(fold):
    if fold not in (2,3,4):
        raise ValueError("Wrong fold")
    r100 = n.reference(fold)
    row,head = n.o.c.reference(ROTATE,fold)
    ssl = row["ssl"]
    selected = ssl["epochs"] if ssl["stop"]=="stable" else ssl["best_epoch"]
    if (row.get("view_policy")!=POLICY or ssl["batch"]!=16 or ssl["steps"]!=19*ssl["epochs"]
            or row["train"]!=304 or row["val"]!=76 or row["offdiag_weight"]!=n.o.WEIGHT
            or ssl["stop"] not in ("stable","max_epochs") or ssl["selected_epoch"]!=selected
            or not 20<=selected<=ssl["epochs"]<=100 or "coverage" not in ssl
            or row["references"]["v2"]!=r100[0]["references"]["v2"]
            or not all(np.isclose(row["references"]["r100"][k],r100[0]["scores"]["four"][k],
                                  atol=1.e-6,rtol=0) for k in audit.METRICS)):
        raise ValueError("Need the original seventh-round paired reference")
    tag = "last" if ssl["stop"]=="stable" else "best"
    path = ROTATE/f"fold{fold}"/f"encoder_{tag}.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return dict(rotate=(row,head,path),r100=r100)


def train_residual(primary,alternate,rna,device,folder,limit,rotation):
    if (len(primary)!=304 or len(alternate)!=304 or len(rna)!=304 or rotation is None
            or n.BATCH!=16 or BLOCK!=32 or v.SEED!=13):
        raise ValueError("Expected the locked 304-row rotation schedule")
    created = []
    def make(*args):
        if created:
            raise RuntimeError("Unexpected second training cache")
        created.append(ResidualResident(*args))
        return created[0]
    with patch.object(n,"Resident",make),patch.object(n,"benchmark",return_value={"skipped":True}):
        model,ssl = n.train(primary,alternate,rna,device,folder,limit,rotation=rotation)
    cache = created[0]
    rows = cache.monitor_rows
    if (len(rows)!=ssl["epochs"] or ssl["steps"]!=19*len(rows) or cache.position
            or model.training or any(p.requires_grad for p in model.parameters())
            or cache.epoch!=len(rows) or len(cache.fixed_windows)!=19):
        raise RuntimeError("Incomplete paired training or freezing")
    if [p["epoch"] for p in cache.probes]!=[e for e in (1,20,50,100) if e<=len(rows)]:
        raise RuntimeError("Missing gradient probe")
    m.base.publish(folder/"s_monitor.json",rows)
    m.base.publish(folder/"gradients.json",cache.probes)
    ssl["s_monitor"] = dict(first=rows[0],selected=rows[ssl["selected_epoch"]-1],last=rows[-1],
                            path_scale=cache.kernels.path_scale,rna_scale=cache.kernels.rna_scale)
    return model,ssl


def replay(task,folder,device,old):
    cancer,fold,manifest,reference,report = task
    if (cancer!="blca" or fold not in (2,3,4) or report["endpoint"]!="DSS"
            or report["train_patients"]!=304 or report["validation_patients"]!=76):
        raise ValueError("Unexpected task")
    prior = references(fold)
    if any(old["scores"]["four"]!=row["references"]["v2"] for row,_,_ in prior.values()):
        raise ValueError("V2 reference mismatch")
    load = m.base.load_stream_manifest
    encode = v.miib.encode_probe_features
    sources = []
    held = {}
    rotation = ctrl.Rotation(sources)

    def capture(manifest_,mode,*,include_test):
        if sources or include_test or mode!="single_view" or manifest!=manifest_:
            raise RuntimeError("Only original train/validation inputs allowed")
        cohort = load(manifest_,mode,include_test=False)
        sources.extend(cohort["train"]["bags"])
        return cohort

    def train(primary,alternate,rna,device,folder,limit):
        if limit!=100 or len(sources)!=304:
            raise ValueError("Wrong budget or training rows")
        return train_residual(primary,alternate,rna,device,folder,limit,rotation)

    def locked_encode(model,bags,rna,settings,device):
        if (len(bags)!=380 or len(rna)!=380 or held or model.training
                or any(p.requires_grad for p in model.parameters())):
            raise RuntimeError("Only one frozen final candidate encoding allowed")
        held.update(bags=bags,rna=rna,settings=settings)
        return encode(model,bags,rna,settings,device)

    def compare(features,ref,edges,folder,fold):
        if (len(ref["train"][0])!=304 or len(ref["val"][0])!=76 or features.shape[0]!=380
                or not np.isfinite(features).all() or not held):
            raise ValueError("Wrong rows or nonfinite features")
        # Exactly the original four candidates and train-only CV policy.
        selected,head = n.o.fit_new(features[:304],ref["train"],edges,folder)
        diag = dict(candidate=audit.training_audit(features[:304],head))
        candidate = r.logits(features[304:].astype(float),head)
        controls = {}
        for label,(row,prior_head,checkpoint) in prior.items():
            state = torch.load(checkpoint,map_location="cpu",weights_only=True)
            if state["epoch"]!=row["ssl"]["selected_epoch"] or row["fold"]!=fold:
                raise ValueError("Wrong reference checkpoint")
            model = m.base.FlexibleMIIB(**state["model_kwargs"])
            model.load_state_dict(state["model_state"])
            model.to(device).eval().requires_grad_(False)
            first = 0 if label=="rotate" else 304
            x = encode(model,held["bags"][first:],held["rna"][first:],held["settings"],device)
            x = x.cpu().numpy().astype(float)
            if len(x)!=380-first:
                raise ValueError("Incomplete archived encoding")
            if first==0:
                diag[label] = audit.training_audit(x[:304],prior_head)
            controls[label] = (r.logits(x[-76:],prior_head),row["scores"]["four"])
            del model
        scored = audit.paired(candidate,controls,ref["val"],edges,fold,folder)
        return dict(selected=selected,training_diagnostics=diag,**scored)

    with patch.object(m.base,"load_stream_manifest",capture),patch.object(v,"train_encoder",train), \
            patch.object(v,"compare",compare),patch.object(v.miib,"encode_probe_features",locked_encode):
        output = v.run_fold(manifest,reference,report,fold,device,folder,100)
    return dict(view_policy=POLICY,offdiag_weight=n.o.WEIGHT,loss="paired_s_residual_v1",
                window=BLOCK,sigma=SIGMA,ridge_floor=RIDGE_FLOOR,**output)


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
    if sys.argv[1:]==["--report"]:
        result = audit.summarize(ROOT)
        print(json.dumps(result["macro"],allow_nan=False))
        return
    from scripts.s_residual_guard import check_child
    check_child()
    if (sys.argv[1:] not in ([],["--run"]) or v.signature()!=PROTOCOL or m.FOLDS!=[2,3,4]
            or v.SEED!=13 or n.BATCH!=16 or n.LIMIT!=100 or n.o.WEIGHT!=.25
            or os.environ.get("NOON_BASE_DIR")!=n.DEFAULT):
        raise RuntimeError("Unexpected CLI, archive version or protocol")
    for fold in m.FOLDS:
        references(fold)
    with patch.object(m.base,"discover",scoped_tasks):
        m.main(replay,str(ROOT))


if __name__=="__main__":
    main()
