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


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        print(type(exc).__name__, [(t.name,t.lineno) for t in traceback.extract_tb(exc.__traceback__)[-6:]],
              file=sys.stderr)
        if isinstance(exc, (ImportError,ModuleNotFoundError)):
            print(str(exc),file=sys.stderr)
        sys.exit(1)
