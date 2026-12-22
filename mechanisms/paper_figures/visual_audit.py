"""W5 frozen read-only geometry audit. Standalone, stdin-safe. No optimiser or disk writes."""
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import numpy as np

APP = "UNI2H_W5_native_10C5F_B32_P4096_E60_Every1_01"
SHA = "396aed4a638bfa303139015f6a9f479f92ca55a02849b59ec6852ad380348f45"
BRANCHES = "FWRS"
SEED, REPS, SUBSETS, KNN = 20261221, 2047, 64, 5


def check(ok, label):
    if not ok:
        raise ValueError(label)


def unit(x):
    norm = np.linalg.norm(x)
    check(np.isfinite(norm) and norm > 1e-12, "degenerate matrix")
    return x / norm


def inner(x, y):
    return float((x * y).sum())


def center(x):
    a = x - x.mean(axis=0, keepdims=True)
    return a - a.mean(axis=1, keepdims=True)


def gram(x):
    x = np.asarray(x, dtype=float)
    z = x - x.mean(0, keepdims=True)
    return unit(z @ z.T)


def ucenter(k):
    n = len(k)
    check(k.shape == (n, n) and n >= 4, "U needs n>=4")
    a = k.copy()
    np.fill_diagonal(a, 0.)
    s = a.sum(1)
    a -= (s[:, None] + s[None]) / (n - 2)
    a += s.sum() / ((n - 1) * (n - 2))
    np.fill_diagonal(a, 0.)
    return a


def split(k):
    n = len(k)
    check(np.allclose(k, k.T, atol=1e-11) and np.max(abs(k.sum(1))) < 1e-9, "uncentered")
    h = np.eye(n) - 1/n
    common = h * (np.trace(k)/(n-1))
    radial = n/(n-2) * center(np.diag(np.diag(k) - np.trace(k)/n))
    pair = ucenter(k)
    check(np.max(abs(common + radial + pair - k)) < 1e-10, "decomposition")
    check(max(abs(inner(a, b)) for a, b in itertools.combinations((common, radial, pair), 2)) < 1e-10,
          "orthogonality")
    return common, radial, pair


def decompose(x, y):
    n = len(x)
    a, b = split(x), split(y)
    terms = [inner(k, m) for k, m in zip(a, b)]
    energy = [inner(k, k) * inner(m, m) for k, m in zip(a, b)]
    var = energy[1]/(n-1) + 2*energy[2]/(n*(n-3))
    check(abs(sum(terms)-inner(x, y)) < 1e-9, "dot product identity")
    return dict(full=inner(x, y), common=terms[0], radial=terms[1], pair=terms[2],
                null_sd=math.sqrt(var), pair_capacity=math.sqrt(energy[2]))


def targets(mean, std, rna):
    m, s, r = gram(mean), gram(std), gram(np.clip(rna, -5., 5.))
    w = unit(m + s)
    full = dict(F=unit(w+r), W=w, R=r, S=unit(center(w*r)))
    wu = unit(unit(ucenter(m)) + unit(ucenter(s)))
    ru = unit(ucenter(r))
    # S diagnostic is not a training term. F and W normalize constituents before summing.
    off = dict(F=unit(wu+ru), W=wu, R=ru, S=unit(ucenter(full["S"])))
    return full, off


def neighbors(k, count=KNN):
    # Top similarities, excluding diagonal. Fractional weight at tied cutoffs.
    a = k.copy()
    np.fill_diagonal(a, -np.inf)
    cut = np.partition(a, -count, axis=1)[:, -count, None]
    hi, eq = a > cut, a == cut
    w = hi + eq * ((count-hi.sum(1))/eq.sum(1))[:, None]
    check(np.allclose(w.sum(1), count) and not w.diagonal().any(), "neighbors")
    return w


def residual(k, basis):
    x = np.stack([m.ravel() for m in basis], 1)
    return k - (x @ np.linalg.lstsq(x, k.ravel(), rcond=1e-12)[0]).reshape(k.shape)


def permute_eval(output, target, idx):
    out = []
    for j in range(0, len(idx), 64):
        ii = idx[j:j+64]
        out.append(np.einsum("bij,ij->b", output[ii[:, :, None], ii[:, None, :]], target))
    vals = np.concatenate(out)
    return dict(mean=float(vals.mean()), sd=float(vals.std(ddof=1)),
                q95=float(np.quantile(vals, .95)), ge=int((vals >= inner(output, target)).sum()))


def measure(mean, std, rna, features, permutations=None):
    full, off = targets(mean, std, rna)
    rep = {b: gram(x) for b, x in zip(BRANCHES, np.split(features, 4, axis=1), strict=True)}
    out = {}
    for b in BRANCHES:
        x, y = rep[b], full[b]
        a, v = unit(ucenter(x)), off[b]
        item = decompose(x, y)
        item.update(u_same_target=inner(a, unit(ucenter(y))), u=inner(a, v),
                    target_cos=inner(unit(ucenter(y)), v))
        if permutations is not None:
            item["shuffle_full"] = permute_eval(x, y, permutations)
            item["shuffle_u"] = permute_eval(a, v, permutations)
            item["nn"] = inner(neighbors(a), neighbors(v))/(KNN*len(x))
            item["nn_null"] = KNN/(len(x)-1)
            eig = np.linalg.eigvalsh(x).clip(0)
            eig = eig[eig > eig.max()*1e-12]
            p = eig/eig.sum()
            item.update(effective_rank=float(np.exp(-np.sum(p*np.log(p)))),
                        pc1=float(p[-1]), participation=float(1/(p@p)))
        out[b] = item
    # Does the product relation share an additional direction with S beyond
    # the two single-input kernels? No target labels or fitted survival models.
    basis = [unit(ucenter(full[k])) for k in "WR"]
    prod = residual(off["S"], basis)
    detail = {"product_residual_energy": inner(prod, prod)}
    for b in "SF":
        a = unit(ucenter(rep[b]))
        ar = residual(a, basis)
        partial = (inner(unit(ar), unit(prod)) if min(np.linalg.norm(ar), np.linalg.norm(prod)) > 1e-12
                   else None)
        detail[b] = dict(partial=partial, residual_energy=inner(ar, ar),
                         w=inner(a, basis[0]), r=inner(a, basis[1]), product=inner(a, off["S"]))
    detail["F_S"] = inner(unit(ucenter(rep["F"])), unit(ucenter(rep["S"])))
    return out, detail


def synthetic():
    rng = np.random.default_rng(SEED)
    maxerr = 0.
    trials = 0
    for n in [4, 5, 6, 7]:
        for case in range(3):
            x, y = [gram(rng.normal(size=(n, p))) for p in [3, 31]]
            if case == 1:
                y = x
            if case == 2:
                y = unit(np.eye(n)-1/n)
            d = decompose(x, y)
            ii = np.array(list(itertools.permutations(range(n))))
            vals = (x[ii[:, :, None], ii[:, None, :]] * y).sum((1, 2))
            maxerr = max(maxerr, abs(vals.mean()-d["common"]), abs(vals.var()-d["null_sd"]**2))
            if case != 2:
                a, b = [unit(ucenter(z)) for z in [x, y]]
                u = (a[ii[:, :, None], ii[:, None, :]] * b).sum((1, 2))
                maxerr = max(maxerr, abs(u.mean()), abs(u.var()-2/(n*(n-3))))
            trials += len(ii)
    check(maxerr < 1e-11, "exhaustive null")
    # Exact negative control: heterogeneous patient norms, no pair component.
    n = 32
    r = unit(center(np.diag(np.linspace(1., 20., n))))
    d = decompose(r, r)
    check(d["radial"] > .1 and abs(d["pair"]) < 1e-12, "radial case")
    # Four equally frequent independent input combinations repeated eight times.
    w, rna = np.array(list(itertools.product([-1., 1.], repeat=2))*8).T
    z = w*rna
    a, b, p = [unit(ucenter(gram(q[:, None]))) for q in (w, rna, z)]
    pu = unit(residual(p, (a, b)))
    check(abs(inner(pu, a))+abs(inner(pu, b)) < 1e-12, "single kernels")
    add = unit(ucenter(gram(np.stack([w, rna], 1))))
    check(abs(inner(pu, add)) < 1e-12 and inner(pu, p) > .98, "known interaction")
    try:
        unit(ucenter(np.eye(6)))
    except ValueError:
        pass
    else:
        raise AssertionError("zero must be undefined")
    check(abs(inner(neighbors(np.zeros((n,n))), neighbors(np.zeros((n,n))))/(n*KNN)
              - KNN/(n-1)) < 1e-12, "ties")
    # High-dimensional independent, no matched identities vs a shared signal.
    raw = []
    for _ in range(128):
        x, y = [rng.standard_normal((n, 1536)) for _ in range(2)]
        v = rng.standard_normal((n, 5))
        for tag, a0, b0 in (("independent", x, y),
                            ("shared", x+v@rng.normal(size=(5,1536))*.35,
                             y+v@rng.normal(size=(5,1536))*.35)):
            a, b = gram(a0), gram(b0)
            raw.append(dict(case=tag, **decompose(a,b), u=inner(unit(ucenter(a)),unit(ucenter(b)))))
    return dict(permutations=trials, max_error=float(maxerr), radial_only=d,
                xor=inner(pu, p), additive=inner(pu, add), simulations=raw)

"""Use with geometry_study.py. Data remain on the 5090 host. Output is aggregate JSON."""
import os
import sys
from pathlib import Path

if "decompose" not in globals():
    from geometry_study import *


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for x in iter(lambda: stream.read(2**20), b""):
            h.update(x)
    return h.hexdigest()


def runtime(bundle):
    check(digest(bundle) == SHA, "wrong W5")
    sys.path.insert(0, str(bundle.resolve()))
    import u2
    import torch
    s = u2.s
    check(all(str(bundle.resolve()) in m.__file__ for m in
              [u2, s, s.base, s.n, s.n.o, s.n.r, s.v.miib]), "source mismatch")
    check(s.NAME == APP and s.CONFIG["weights"] == [1,1,1,.02,.005,1.5,.125]
          and s.CONFIG["split_source"] == "native" and not s.CONFIG["test_evaluated"]
          and s.LIMIT == 60 and s.PATCHES == 4096 and s.CONFIG["endpoint"] == "DSS"
          and s.BATCH == 32 and s.CONFIG["width"] == 1536, "config mismatch")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    return s, torch


def native_parity(s, torch, arrays, stats):
    mean, std, rna, cls = [torch.as_tensor(v, dtype=torch.float32) for v in arrays]
    with torch.no_grad():
        g, u = s.n.geometry([cls, cls], std, mean, rna)
    errs = [abs(float(g)-(1-np.mean([stats[b]["full"] for b in "FWRS"]))),
            abs(float(u)-(1-np.mean([stats[b]["u"] for b in "FWR"])))]
    check(max(errs) < 2e-5, "W5 geometry mismatch")
    return float(max(errs))


def check_synthetic(s, torch):
    fit = synthetic()
    rng = np.random.default_rng(SEED)
    parity = []
    for n in [4, 7, 32, 76]:
        arrays = [rng.normal(size=(n,p)) for p in (17,17,39,4*17)]
        arrays[1] = np.abs(arrays[1])
        arrays[2] *= 4
        measures, extra = measure(*arrays)
        if n == 4:
            check(extra["S"]["partial"] is None, "no residual dimension")
        parity.append(native_parity(s,torch,arrays,measures))
        for row in measures.values():
            check(abs(row["pair"] - row["u_same_target"]*row["pair_capacity"]) < 1e-10,
                  "capacity")
        check(abs(measures["R"]["target_cos"]-1) < 1e-10, "RNA target")
        if n == 32:
            idx = rng.permutation(n)
            shuf, _ = measure(*(x[idx] for x in arrays))
            for b in BRANCHES:
                for key in measures[b]:
                    check(abs(shuf[b][key]-measures[b][key]) < 1e-10, "common permutation")
    # Exercise real archive's inference call on synthetic bags, no optimizer.
    torch.manual_seed(13)
    m = s.SharedMIIB(width=16,rna_dim=19,heads=8).eval().requires_grad_(False)
    bags = [s.base.RealBag(torch.randn(n,16)) for n in [8,9,10,11,12,13]]
    rna = torch.randn(len(bags),19)
    encode = s.v.miib.encode_probe_features
    z = encode(m,bags,rna,dict(patch_chunk_size=4096),torch.device("cpu"))
    check(z.shape == (6,64) and torch.isfinite(z).all(), "synthetic CLS")
    check(torch.equal(z,encode(m,bags,rna,dict(patch_chunk_size=4096),torch.device("cpu"))),
          "synthetic reproducibility")
    return dict(exhaustive=fit["permutations"], synthetic_error=fit["max_error"],
                geometry_error=max(parity), inference=True)


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def evaluate(s, torch, root, k, seen):
    dev = torch.device("cuda:0")
    f = root / "blca" / f"fold{k}"
    ip = root / "blca" / "inputs"
    mf = ip / f"fold{k}" / "manifest.csv"
    report = json.loads((f/"report.json").read_text())
    key = report["key"]
    check(key == json.loads((ip/"checked.json").read_text())[k] and key["bundle"] == SHA
          and key["config"] == s.CONFIG and key["fold"] == k and key["cancer"] == "blca"
          and key["torch"] == str(torch.__version__), "key mismatch")
    check(digest(mf) == key["input_files"][0], "roster drift")
    names = ("encoder_e60.pt", "rna_scaler.pt", "e60_four.npz", "e60_validation.csv")
    for name in names:
        check(report["files"][name] == digest(f/name), "checkpoint drift")
    cohort = s.base.load_stream_manifest(mf,"single_view",include_test=False)
    try:
        check(set(cohort) == {"train","val"} and
              s.base.stream_cohort_fingerprint(cohort,"single_view") == key["data"], "inputs")
        val = cohort["val"]
        ids = val["ids"]
        check(len(ids)==76 and len(cohort["train"]["ids"])==304 and
              not seen.intersection(ids) and not set(ids).intersection(cohort["train"]["ids"]), "split")
        seen.update(ids)
        state = torch.load(f/"encoder_e60.pt", weights_only=True, map_location="cpu")
        check(state["epoch"]==60 and state["model_kwargs"] ==
              dict(width=1536, rna_dim=17025, heads=8), "model")
        model = s.SharedMIIB(**state["model_kwargs"])
        model.load_state_dict(state["model_state"], strict=True)
        model.to(dev).eval().requires_grad_(False)
        scaler = torch.load(f/"rna_scaler.pt", weights_only=True, map_location="cpu")
        rna = s.base.transform_rna(val["rna"],scaler)
        bags, std, mean = [], [], []
        for i, source in enumerate(val["bags"]):
            x = s.read_rows(source,s.indices(source.n_patches,i,None),dev)
            bags.append(s.base.RealBag(x))
            a, b = torch.std_mean(x, dim=0, unbiased=False)
            std.append(a.cpu())
            mean.append(b.cpu())
        z = s.v.miib.encode_probe_features(model,bags,rna,dict(patch_chunk_size=s.PATCHES),dev).numpy()
        check(z.shape==(76,6144) and np.isfinite(z).all(), "CLS")
        with np.load(f/"e60_four.npz",allow_pickle=False) as head:
            logits = s.n.r.logits(z.astype(float),head)
        from cancer_parity import dct_risk, discrete_survival
        risk = dct_risk(discrete_survival(torch.as_tensor(logits)).numpy())
        old = read_csv(f/"e60_validation.csv")
        check([r["patient_id"] for r in old]==ids, "prediction ordering")
        error = float(np.max(np.abs(risk - [float(r["risk"]) for r in old])))
        check(error < 1e-8, "risk mismatch")
        arrays = [x.astype(float) for x in [torch.stack(mean).numpy(),torch.stack(std).numpy(),rna.numpy(),z]]
        del model, bags, state, x
    finally:
        s.base.close(cohort)
    rng = np.random.default_rng([SEED, k])
    permutations = np.array([rng.permutation(76) for _ in range(REPS)])
    scores, detail = measure(*arrays, permutations=permutations)
    err = native_parity(s,torch,arrays,scores)
    samples = []
    for _ in range(SUBSETS):
        j = rng.choice(76,32,replace=False)
        stats, diag = measure(*(x[j] for x in arrays))
        samples.append(dict(scores=stats, product=diag))
    return dict(fold=k, n=len(ids), risk_error=error, loss_error=err,
                hashes={name: report["files"][name] for name in names}, manifest=digest(mf),
                scores=scores, product=detail, subsets=samples)


def main():
    import subprocess
    import platform
    test = sys.argv[1] == "--synthetic"
    check(test or sys.argv[1:] == ["--frozen-blca"], "invalid mode")
    base = Path("/data1/decur_runs")
    package = Path(sys.argv[2]) if test else base/"dispatch_u2w5_native5f01"/(APP+".pyz")
    s, torch = runtime(package)
    synthetic_result = check_synthetic(s, torch)
    if test:
        print(json.dumps(synthetic_result))
        return
    check(not subprocess.check_output(["nvidia-smi","-i","0","--query-compute-apps=pid",
                                       "--format=csv,noheader"]).strip(), "GPU in use")
    check("5090" in torch.cuda.get_device_name(0) and torch.cuda.is_bf16_supported(), "device")
    check(torch.cuda.mem_get_info(0)[0]>8*1024**3,"free memory")
    folds, seen = [], set()
    with torch.no_grad():
        for k in range(5):
            folds.append(evaluate(s,torch,base/APP,k,seen))
            torch.cuda.empty_cache()
            print("checked fold",k,file=sys.stderr,flush=True)
    check(len(seen)==380, "incomplete coverage")
    print(json.dumps(dict(app=APP,sha=SHA,torch=str(torch.__version__),numpy=np.__version__,
                          python=platform.python_version(),gpu=torch.cuda.get_device_name(0),
                          device_peak=int(torch.cuda.max_memory_allocated()),epoch=60,
                          seed=SEED,permutations=REPS,subsets=SUBSETS,knn=KNN,
                          checks=synthetic_result,folds=folds),allow_nan=False,separators=(",",":")))



"""Decomposition of the pre-normalization pair part of the W5 product target."""
import numpy as np
if "decompose" not in globals():
    from geometry_study import check, unit, ucenter, center, inner, gram


def product_identity(w, r):
    n = len(w)
    h = np.eye(n) - 1/n
    a, b = np.trace(w)/(n-1), np.trace(r)/(n-1)
    p = center(w*r)
    u = ucenter(p)
    first = -a/n*ucenter(r) - b/n*ucenter(w)
    second = ucenter((w-a*h)*(r-b*h))
    check(np.max(np.abs(u-first-second))<2e-12, "product expansion")
    scale = np.linalg.norm(u)
    check(scale>1e-12, "no product pair direction")
    # These vectors need not be orthogonal, so their norms need not sum to one.
    m = np.stack([ucenter(w).ravel(), ucenter(r).ravel()],1)
    proj = m @ np.linalg.lstsq(m, u.ravel(),rcond=1e-12)[0]
    rest = u - proj.reshape(u.shape)
    pair = inner(u,u) / inner(p,p)
    return dict(pair_energy=pair, residual_fraction=inner(rest,rest)/inner(u,u),
                first_share=inner(first,u)/inner(u,u),
                second_share=inner(second,u)/inner(u,u),
                first_relative=float(np.linalg.norm(first)/scale),
                second_relative=float(np.linalg.norm(second)/scale),
                cos_w=inner(unit(u),unit(ucenter(w))),
                cos_r=inner(unit(u),unit(ucenter(r))) if np.linalg.norm(ucenter(r))>1e-12 else None)


def verify_identity():
    rng = np.random.default_rng(20261221)
    for n in [4,8,32,76]:
        h = unit(np.eye(n)-1/n)
        for _ in range(16):
            w = gram(rng.normal(size=(n,83)))
            for r in (h,gram(rng.normal(size=(n,257))),w):
                v = product_identity(w,r)
                check(abs(v["first_share"]+v["second_share"]-1)<1e-10,"additivity")
                if r is h:
                    check(abs(v["cos_w"]+1)<1e-10 and v["residual_fraction"]<1e-18,"equidistant")
    return 192


if __name__ == "__main__" and "decompose" not in globals():
    print("IDENTITY_OK",verify_identity())

"""On-host aggregation for the two mechanism plates. No patient rows leave memory."""
def block(x, ii, jj):
    n = len(ii)
    check(x.shape==(n,n) and n%4==0, 'block size')
    y=x[np.ix_(ii,jj)].reshape(n//4,4,n//4,4).mean(axis=(1,3))
    check(abs(y.mean()-x.mean())<1e-9,'mean preserved')
    return y.tolist()


def order(x):
    from scipy.cluster.hierarchy import linkage, leaves_list
    # Order *only* by input target. No output fitting and no outcome dependence.
    return leaves_list(linkage(x,method="average",metric="euclidean",optimal_ordering=True))


def energy_map(x):
    stats,d=anova(x)
    y=np.square(d).sum(-1)/stats["variance"]
    check(abs(stats["wr"]-y.mean())<1e-10,'energy accounting')
    return y


def summarize_maps(features, full, off, grids, k):
    n=len(features)
    scale=math.sqrt(n*(n-1))
    ix=np.triu_indices(n,1)
    rng=np.random.default_rng([SEED,99,k])
    perm=rng.permutation(n)
    maps={}
    for b,z in zip('FWRS',np.split(features,4,axis=1),strict=True):
        target=off[b]
        x=unit(ucenter(gram(z)))
        sh=x[np.ix_(perm,perm)]
        ids=order(target)
        def grouped(m):
            v=np.array(block(scale*m,ids,ids))
            np.fill_diagonal(v,0.)
            return v.tolist()
        def hist(m):
            # All pairs included. Values outside the display range enter outer bins.
            return np.histogram2d(np.clip(scale*target[ix],-3,3),np.clip(scale*m[ix],-3,3),
                    bins=60,range=((-3,3),(-3,3)))[0].astype(int).tolist()
        maps[b]=dict(target=grouped(target),cls=grouped(x),shuffle=grouped(sh),
                     hist=hist(x),sh_hist=hist(sh),u=inner(x,target),
                     shuffle_u=inner(sh,target),full=inner(gram(z),full[b]))
    ii,jj=order(off['W']),order(off['R'])
    # 4 WSI x 4 RNA. Same two orders for every response level.
    grid={label:block(matrix,ii,jj) for label,matrix in grids.items()}
    return dict(relations=maps,grid=grid)


def test_maps():
    rng=np.random.default_rng(SEED)
    n=76
    mu,sd,x=[rng.normal(size=(n,d)) for d in (18,18,23)]
    ff,oo=targets(mu,abs(sd),x)
    g=energy_map(np.multiply.outer(mu[:,0],x[:,0])[:,:,None])
    check(abs(g.mean()-1)<.2,'synthetic cross')
    m=summarize_maps(rng.normal(size=(n,44)),ff,oo,dict(S=g),0)
    check(np.array(m["grid"]["S"]).shape==(19,19),'grouped grid')
    check(abs(np.mean(m["grid"]["S"])-np.mean(g))<1e-10,'grouped mean')
    check(all(np.sum(a["hist"])==2850 and np.sum(a["sh_hist"])==2850 for a in m['relations'].values()),'pairs')
    return 'ok'


def collect(s,torch,model,k,bags,rna,full,g):
    dev=torch.device("cuda:0")
    val=[s.base.RealBag(b[0]) for b in bags]
    z=s.v.miib.encode_probe_features(model,val,rna.cpu(),dict(patch_chunk_size=4096),dev).numpy()
    sd,mu=zip(*(torch.std_mean(b[0],0,unbiased=False) for b in bags))
    ref,off=targets(torch.stack(mu).cpu().numpy().astype(float),torch.stack(sd).cpu().numpy().astype(float),
                    rna.cpu().numpy().astype(float))
    check(np.max(abs(full['S']-ref['S']))<1e-9,'target mismatch')
    g["figures"]=summarize_maps(z.astype(float),ref,off,g.pop("_internal_only"),k)

"""Factorial diagnostics at a fixed encoder, no optimization or external tests."""
if "decompose" not in globals():
    from geometry_study import *
    from kernel_identity import product_identity, verify_identity
    from frozen_blca import digest, runtime, read_csv


def anova(values):
    # Rows index WSI, columns index RNA. Empirical uniform product distribution.
    a = np.asarray(values, dtype=np.float64)
    a = a - a.mean((0,1), keepdims=True)
    x = a.mean(1,keepdims=True)
    y = a.mean(0,keepdims=True)
    d = a-x-y
    energy = lambda v: float((v*v).sum()/(v.shape[0]*v.shape[1]))
    e = energy(a)
    check(e > 1e-18 and np.isfinite(e), "zero total variance")
    result = dict(w=energy(x)/e, r=energy(y)/e, wr=energy(d)/e)
    check(abs(sum(result.values())-1) < 1e-10, "ANOVA")
    result["variance"] = e
    result["wr_variance"] = energy(d)
    return result, d


def summary_by_head(pool, path, genes, torch):
    # Split the exact CLS-only attention into two softmax partitions.
    # The constant CLS token is counted once, with the WSI partition.
    from torch.nn import functional as fn
    a = pool.attention
    check(a.query_length==1,"unexpected queries")
    hd = a.head_dim
    def pack(tokens):
        normalized = pool.before_attention(tokens)
        qkv = fn.linear(normalized.float(),a.in_proj_weight,a.in_proj_bias)
        q,k,v = [t.reshape(len(tokens),-1,a.heads,hd).transpose(1,2)
                 for t in qkv.chunk(3,-1)]
        log = (q[:,:,:1] @ k.transpose(-2,-1)) * math.sqrt(1./hd)
        return log.squeeze(2),v

    xmean, ymean, logx, logy = [], [], [], []
    max_conditional_error, max_change = 0.,0.
    for i, bag in enumerate(path):
        xval = bag + 0.
        lx,vx = pack(torch.cat([pool.cls,xval],1))
        ly,vy = pack(torch.cat([pool.cls,genes[i:i+1]],1))
        ly,vy = ly[:,:,1:],vy[:,:,1:,:]
        logx.append(lx.logsumexp(-1))
        logy.append(ly.logsumexp(-1))
        xmean.append((lx.softmax(-1).unsqueeze(-2) @ vx).squeeze(2))
        ymean.append((ly.softmax(-1).unsqueeze(-2) @ vy).squeeze(2))
        if i < min(len(path),8):
            # Swap RNA and compare the conditional distribution within WSI, per head.
            ly2 = pack(torch.cat([pool.cls,genes[(i+1)%len(path)].unsqueeze(0)],1))[0][:,:,1:]
            def weights(l):
                z = torch.cat([lx,l],-1).softmax(-1)[:,:,1:lx.shape[-1]]
                return z/z.sum(-1,keepdim=True),z.sum(-1)
            a1,b1=weights(ly)
            a2,b2=weights(ly2)
            max_conditional_error = max(max_conditional_error,(a1-a2).abs().max().item())
            max_change = max(max_change,(b1-b2).abs().max().item())
    lx,ly = torch.cat(logx),torch.cat(logy)
    gate = (ly[None,:,:] - lx[:,None,:]).sigmoid()
    avg = torch.cat(xmean)[:,None,:,:]*(1-gate.unsqueeze(-1)) + torch.cat(ymean)[None,:,:,:]*gate.unsqueeze(-1)
    n = len(path)
    attended = a.out_proj(avg.reshape(n*n,1,a.width))
    cls = (pool.cls+attended)[:,0]
    activation = pool.fc(pool.before_mlp(cls))
    cls = pool.output_norm(cls+pool.projection(activation*torch.sigmoid(1.702*activation)))
    return cls.reshape(n,n,a.width), dict(kernel_error=max_conditional_error,
                example_mass_change=max_change, rna_mass=float(gate.double().mean()),
                head_means=gate.double().mean((0,1)).tolist())


def diagnostics(model, raws, rna, torch, coef, timescale):
    # float32 inference for the grid, excluding mixed-precision rounding as an
    # artificial interaction source. Validate against direct float32 forward calls.
    path = [x+model.path_type for x in raws]
    genes = model.rna_input(rna)
    n = len(raws)
    fs = {}
    for b,pool in [('F',model.fusion),('S',model.synergy)]:
        fs[b] = summary_by_head(pool,path,genes,torch)
    err = 0.
    single = []
    for i in range(n):
        full = model.four_cls([raws[i]],rna[i:i+1])
        f,w,r,s = full.chunk(4,dim=-1)
        single.append(torch.cat([w,r],dim=-1))
        for b,actual in (("F",f),("S",s)):
            err = max(err,(fs[b][0][i,i] - actual).abs().max().item())
        j = (i+1)%n
        for b,pool in [('F',model.fusion),('S',model.synergy)]:
            direct = pool(torch.cat([path[i],genes[j:j+1]],1))
            err = max(err,(fs[b][0][i,j] - direct).abs().max().item())
    check(err < 1e-4, "direct FP32 grid mismatch")
    ww,rr = torch.cat(single).chunk(2,dim=-1)
    parts = [fs["F"][0],ww[:,None,:],rr[None,:,:],fs["S"][0]]
    result=dict(fp32_max_error=err)
    logits = []
    for b, block, weights in zip("FWRS",parts,np.split(coef,4),strict=True):
        a = block.cpu().numpy()
        ll = a.astype(float)@weights
        logits.append(ll)
        if b in "FS":
            result[b] = dict(cls=anova(a)[0], attn=fs[b][1])
    # Project in logit space before the nonlinear hazard/survival transform.
    total = sum(logits) + timescale
    result["logits"], dint = anova(total)
    for idx,b in [(0,"F"),(3,"S")]:
        local, diff = anova(logits[idx])
        result[b]["logits"] = local
        result[b]["wr_share"] = inner(dint,diff)/inner(dint,dint) if inner(dint,dint)>1e-18 else None
        result[b]["wr_over_total"] = local["wr_variance"]/result["logits"]["variance"]
    fpart = anova(logits[0])[1]
    spart = anova(logits[3])[1]
    check(np.max(np.abs(dint-fpart-spart)) < 1e-10, "decomposition of head")
    result["interaction_cross_term"] = 2*inner(fpart,spart)/(n*n*result["logits"]["variance"])
    h = 1/(1+np.exp(-np.clip(total,-600,600)))
    risk = -np.cumprod(1-h,axis=-1).sum(-1)
    result["risk"] = anova(risk)[0]
    check(max(result[b]["attn"]["kernel_error"] for b in "FS")<2e-6,"patch invariance")
    if n==76:
        result['_internal_only']={b:energy_map(parts[i].cpu().numpy()) for i,b in [(0,'F'),(3,'S')]}
        result['_internal_only']['head']=energy_map(total)
        result['_internal_only']['risk']=energy_map(risk[...,None])
    return result,np.diag(risk)


def grid_tests(s,torch):
    rng = np.random.default_rng(SEED)
    x = np.tile([-1.,1.],8)
    y = np.tile([-1.,-1.,1.,1.],4)
    check(anova(x[:,None]+y[None,:])[0]["wr"]==0, "additive")
    check(anova(x[:,None]*y[None,:])[0]["wr"]==1, "XOR")
    check(abs(anova(2*x[:,None]+y[None,:]+x[:,None]*y[None,:])[0]["wr"]-1/6)<1e-12, "mixed")
    torch.manual_seed(13)
    with torch.no_grad():
        model=s.SharedMIIB(width=32, rna_dim=47, heads=8).eval().requires_grad_(False)
        bags=[torch.randn(1,j,32) for j in [1,3,15,32,47,63,90,131]]
        rna = torch.randn(len(bags),47)
        coef = rng.normal(size=(128,4))
        bias = rng.normal(size=4)
        z,diag = diagnostics(model,bags,rna,torch,coef,bias)
        direct = np.empty((len(bags),len(bags),128))
        for i,bag in enumerate(bags):
            for j,vec in enumerate(rna):
                direct[i,j]=model.four_cls([bag],vec[None]).numpy()[0]
        exact=anova(direct@coef+bias)[0]
        check(abs(z['logits']['wr']-exact['wr'])<1e-6,"full grid reference")
        check(abs(z["F"]["wr_share"]+z["S"]["wr_share"]-1)<1e-9,"shares")
        check(np.max(abs(diag+np.cumprod(1/(1+np.exp((direct@coef+bias)[np.arange(8),np.arange(8)])),axis=1).sum(1)))<1e-4,"diag")
    return dict(identity=verify_identity(),full_grid=64,method_error=z["fp32_max_error"])


def run_grid():
    import subprocess
    test = sys.argv[1]=="--synthetic"
    check(test or sys.argv[1:]==["--crossed-blca"], "mode")
    root=Path("/data1/decur_runs")
    bundle=Path(sys.argv[2]) if test else root/"dispatch_u2w5_native5f01"/(APP+".pyz")
    s,torch=runtime(bundle)
    import u2
    tests=grid_tests(s,torch)
    tests["maps"]=test_maps()
    if test:
        print(json.dumps(tests))
        return
    free=lambda: not subprocess.check_output(["nvidia-smi","-i","0","--query-compute-apps=pid",
                                              "--format=csv,noheader"]).strip()
    check(free(), "other GPU users")
    base = root/APP/"blca"
    ip=base/"inputs"
    checked=json.loads((ip/"checked.json").read_text())
    records=[]
    for k in range(5):
        f=base/f"fold{k}"
        mf=ip/f"fold{k}"/"manifest.csv"
        report=json.loads((f/"report.json").read_text())
        key=report["key"]
        check(key==checked[k] and key["config"]==s.CONFIG and key["fold"]==k and
              key["cancer"]=="blca" and key["bundle"]==SHA and key["torch"]==str(torch.__version__)
              and digest(mf)==key["input_files"][0], "wrong source")
        names=("encoder_e60.pt","rna_scaler.pt","e60_four.npz","e60_validation.csv")
        hashes = {p:digest(f/p) for p in names}
        check(all(v==report["files"][p] for p,v in hashes.items()),"hash")
        records.append((f,mf,hashes,key))
    cohort=s.base.load_stream_manifest(records[0][1],"single_view",include_test=False)
    seen=set()
    try:
        byid={i:b for part in cohort.values() for i,b in zip(part['ids'],part['bags'],strict=True)}
        check(len(byid)==380 and free(),"roster or GPU")
        dev=torch.device('cuda:0')
        check('5090' in torch.cuda.get_device_name(0) and torch.cuda.mem_get_info(0)[0]>10*1024**3, "resources")
        folds=[]
        with torch.no_grad():
            for k,(f,mf,hashes,key) in enumerate(records):
                d=u2.fold_data(read_csv(mf),byid)
                check(s.base.stream_cohort_fingerprint(d,'single_view')==key['data'], "data")
                v=d['val']
                check(len(v['ids'])==76 and not seen.intersection(v['ids']),"split")
                seen.update(v['ids'])
                state=torch.load(f/"encoder_e60.pt",map_location="cpu",weights_only=True)
                check(state["epoch"]==60 and state['model_kwargs']==dict(width=1536,rna_dim=17025,heads=8),"epoch")
                model=s.SharedMIIB(**state['model_kwargs'])
                model.load_state_dict(state['model_state'],strict=True)
                model.to(dev).eval().requires_grad_(False)
                scaler=torch.load(f/"rna_scaler.pt",map_location="cpu",weights_only=True)
                rna=s.base.transform_rna(v["rna"],scaler).to(dev)
                bags=[s.read_rows(src,s.indices(src.n_patches,i,None),dev)[None] for i,src in enumerate(v['bags'])]
                with np.load(f/"e60_four.npz",allow_pickle=False) as h:
                    check(tuple(h['keys'])==s.n.r.v.sr.CLS,"order")
                    weights=h['coef'] * h['scale'][:,None]
                    bias=h['bias']-h['center']@weights
                g,diag=diagnostics(model,bags,rna,torch,weights,bias)
                old=read_csv(f/"e60_validation.csv")
                check(v["ids"]==[r["patient_id"] for r in old],"order")
                ref=np.array([float(r["risk"]) for r in old])
                g['native_bf16_max_risk_difference']=float(abs(diag-ref).max())
                g['native_bf16_mean_risk_difference']=float(abs(diag-ref).mean())
                # Compare direct residualized targets to the independent geometry audit.
                sd,mu=zip(*(torch.std_mean(x[0],0,unbiased=False) for x in bags))
                full,_=targets(torch.stack(mu).cpu().numpy(),torch.stack(sd).cpu().numpy(),
                               rna.cpu().numpy().astype(float))
                g['identity']=product_identity(full['W'],full['R'])
                collect(s,torch,model,k,bags,rna,full,g)
                folds.append(dict(fold=k,grid=76*76,hashes=hashes,manifest=digest(mf),**g))
                del model,bags,state,rna
                torch.cuda.empty_cache()
                print("grid OK",k,file=sys.stderr,flush=True)
        check(len(seen)==380,"coverage")
        print(json.dumps(dict(package=SHA,epoch=60,precision="float32",torch=str(torch.__version__),
                              numpy=np.__version__,checks=tests,folds=folds,
                              peak_allocated=torch.cuda.max_memory_allocated()),allow_nan=False))
    finally:
        s.base.close(cohort)


if __name__=="__main__":
    try:
        run_grid()
    except Exception as exc:
        import traceback
        print(type(exc).__name__,[(t.name,t.lineno) for t in traceback.extract_tb(exc.__traceback__)[-6:]],
              file=sys.stderr)
        raise SystemExit(1)
