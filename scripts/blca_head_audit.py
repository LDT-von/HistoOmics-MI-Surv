"""Single matched BLCA fold 0 / seed 13. Default is a read-only, no-GPU preflight."""

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from cancer_parity import discretize_labels
from cancer_rna import fit_rna_scaler, transform_rna
from cancer_stream_data import load_stream_manifest, stream_cohort_fingerprint
from comparison_fold0 import close, digest, read_reference
from scripts import blca_fusion as fusion
from scripts import miib_branches as branches
from scripts.miib_alignment import alignment_report
from scripts import run_5090 as base
from scripts.four_cls_heads import DEVIATION_FACTOR, INDEPENDENT_RIDGE, fit_heads, four_blocks
from scripts.multiseed_survival import score
from scripts.paired_c_bootstrap import paired_interval
from scripts.summarize_5090 import single_report
from survival_readout import COMBINED, DIRECT, MODALITIES, RIDGE, feature_blocks, fit_equal_late, fit_readout

CELL = dict(encoder="uni", cancer="blca", fold=0, seed=13)
PRIOR = base.DEFAULT / "MIIB_PAIR_5090_uni/blca_fold0/s13/report.json"
OUTPUT = base.DEFAULT / "MIIB_HEADS_5090_uni/blca_fold0/s13/head_audit.json"
FUSION_OUTPUT = base.DEFAULT / "MIIB_FUSION_5090_uni/blca_fold0/s13/fusion_audit.json"
INTERPRET_OUTPUT = base.DEFAULT / "MIIB_INTERPRET_5090_uni/blca_fold0/s13/interpret.json"
REPEATS = 2000


def reference_scores(prior, report):
    """Require the original local report, including its source input fingerprint."""
    if any(prior.get(k) != v for k, v in CELL.items()):
        raise ValueError("Expected UNI BLCA fold 0 seed 13")
    if prior.get("data_hash") != base.fingerprint(report["input_sha256"]):
        raise ValueError("Prior report belongs to different source inputs")
    summary = single_report(prior)
    if (
        summary.get("train_size") != report["train_patients"]
        or summary["val_size"] != report["validation_patients"]
        or summary["val_events"] != report["validation_events"]
    ):
        raise ValueError("Prior split counts differ")
    first = summary.get("first_bag", {}).get("scores", {})
    if "matched_four" not in first or "probe_scores" not in summary:
        raise ValueError("Missing first-bag reference scores or original probe")
    return dict(
        probe=summary["probe_scores"]["matched"],
        cox=first["matched_four"],
        joint=first["matched_joint"],
        direct=first["direct"],
        late=first["late"],
        rna=first["rna"],
        wsi=first["wsi"],
    )


def head_references(previous, anchors, report):
    """Check the raw 8b76036 head report against the original seven first-bag arms."""
    expected = dict(
        **CELL,
        train_size=report["train_patients"],
        val_size=report["validation_patients"],
        val_events=report["validation_events"],
        ssl_pairing="matched",
        first_bag_only=True,
        ssl_epochs=20,
        probe_epochs=15,
        primary="pooled_vs_cox",
        ridge=RIDGE,
        independent_ridge=INDEPENDENT_RIDGE,
        deviation_factor=DEVIATION_FACTOR,
        conditional_bootstrap_repeats=REPEATS,
    )
    if any(previous.get(key) != value for key, value in expected.items()):
        raise ValueError("Expected original head audit for this matched run")
    scores = previous["scores"]
    if set(scores) != set(anchors) | {"historical_discrete", "pooled", "independent", "shared"}:
        raise ValueError("Expected all eleven head audit scores")
    for name, item in scores.items():
        if not (0 <= item["c"] <= 1 and 0 <= item["nll"] < np.inf):
            raise ValueError(f"Invalid head score for {name}")
        if name in anchors:
            for k in ("c", "nll"):
                if item[k] != anchors[name][k] or previous["reference_abs_errors"][name][k] != 0:
                    raise ValueError(f"Expected zero-error head replay for {name}")
    return scores


def compare_heads(first, probe, rna, stats, ref, edges, anchors, *, audit_fusion=False, single_sum=None):
    """Only training tensors enter fitting. Compare finished predictions on identical rows."""
    t, e = ref["train"]
    n = len(t)
    y = discretize_labels(t, edges)
    features = first.numpy()
    val = four_blocks(features[n:])
    heads = fit_heads(features[:n], t, e, y)
    predictions = {name: head.predict(val) for name, head in heads.items()}
    predictions["probe"] = probe

    # Reproduce the original raw-feature controls without passing them to the new head.
    blocks = feature_blocks(features, rna.numpy(), stats["mean"], stats["std"])
    tr = {k: x[:n] for k, x in blocks.items()}
    va = {k: x[n:] for k, x in blocks.items()}
    for name, weights in dict(**MODALITIES, direct=DIRECT, joint=COMBINED).items():
        if audit_fusion and name == "rna":
            continue  # The offset and reference use the same fitted RNA model.
        predictions[name] = fit_readout(tr, t, e, y, weights).predict(va)
    predictions["late"] = fit_equal_late(tr, t, e, y).predict(va)
    if single_sum is not None:
        if audit_fusion:
            raise ValueError("Choose branch interpretation or fixed-RNA fusion")
        ablations, attribution = branches.branch_audit(heads["independent"], blocks, single_sum, t, e, y)
        predictions.update(ablations)
    elif audit_fusion:
        predictions.update(fusion.predict_fusion(blocks, t, e, y))

    vt, ve = ref["val"]
    outcomes = (vt, ve, discretize_labels(vt, edges))
    scores, risks = score(predictions, outcomes)
    if any(not np.isfinite([v["c"], v["nll"]]).all() for v in scores.values()):
        raise ValueError("Nonfinite held-out scores")
    replay = {}
    for name, target in anchors.items():
        errors = {k: abs(scores[name][k] - target[k]) for k in ("c", "nll")}
        if errors["c"] > 1e-10 or errors["nll"] > 1e-5:
            raise ValueError(f"First-bag reference mismatch for {name}: {errors}")
        replay[name] = errors

    if single_sum is not None:
        contrasts = branches.CONTRASTS
    elif audit_fusion:
        contrasts = fusion.CONTRASTS
    else:
        contrasts = [("pooled", other) for other in predictions if other != "pooled"]
        contrasts += [
            ("historical_discrete", "probe"),
            ("independent", "historical_discrete"),
            ("shared", "independent"),
            ("cox", "shared"),
            ("cox", "probe"),
        ]
    comparisons = {}
    for a, b in contrasts:
        interval = paired_interval(
            [dict(time=vt, event=ve, baseline=risks[b], candidate=risks[a])], repeats=REPEATS
        )
        delta = scores[a]["c"] - scores[b]["c"]
        if not np.isclose(delta, interval["delta"], atol=1e-12, rtol=0):
            raise ValueError("Inconsistent paired concordance")
        comparisons[f"{a}_vs_{b}"] = dict(
            c=delta,
            nll=scores[a]["nll"] - scores[b]["nll"],
            c_interval=interval,
        )
    result = dict(
        **CELL,
        train_size=n,
        val_size=len(vt),
        val_events=int(ve.sum()),
        first_bag_only=True,
        ssl_pairing="matched",
        primary="pooled_vs_cox",
        ridge=RIDGE,
        independent_ridge=INDEPENDENT_RIDGE,
        deviation_factor=DEVIATION_FACTOR,
        conditional_bootstrap_repeats=REPEATS,
        reference_abs_errors=replay,
        scores=scores,
        comparisons=comparisons,
    )
    if audit_fusion or single_sum is not None:
        fusion.nll_intervals(predictions, outcomes, comparisons, REPEATS)
    if single_sum is not None:
        result.update(
            primary="_vs_".join(branches.PRIMARY),
            attribution=attribution,
            alignment=alignment_report(blocks, n),
        )
    elif audit_fusion:
        result.update(
            primary="_vs_".join(fusion.PRIMARY),
            penalty_multipliers=fusion.PLAN,
            decomposition=fusion.decomposition(scores),
        )
    return result


def replay_matched(
    manifest, reference, report, prior, device, *, epochs=20, probe_epochs=15, previous=None, interpret=False
):
    """Regenerate one matched arm. No site swaps, large-bag evaluation or test rows."""
    anchors = reference_scores(prior, report)
    if interpret and previous is None:
        raise ValueError("Interpretation requires the previous head audit")
    if previous is not None:
        anchors = head_references(previous, anchors, report)
    h = base.identity(manifest, reference, report)
    cohort = load_stream_manifest(manifest, "single_view", include_test=False)
    try:
        if stream_cohort_fingerprint(cohort, "single_view") != h["cohort_input"]:
            raise ValueError("Unexpected cohort input fingerprint")
        ref = read_reference(reference, cohort)
        edges = base.checked_edges(*ref["train"], report)
        tr, va = cohort["train"], cohort["val"]
        n = len(tr["ids"])
        sources = tr["bags"] + va["bags"]
        if (n, len(va["ids"]), ref["val"][1].sum(), sources[0].feature_dim) != (
            report["train_patients"],
            report["validation_patients"],
            report["validation_events"],
            report["pathology_width"],
        ):
            raise ValueError("Unexpected split counts or feature width")
        scaler = fit_rna_scaler(tr["rna"], "clamp")
        rna = transform_rna(torch.cat([tr["rna"], va["rna"]]), scaler)
        first_bags, alternate = [], []
        for i, src in enumerate(sources):
            ids = base.selection(src)
            first_bags.append(base.RealBag(base.rows(src, ids[0])))
            if i < n:
                alternate.append(base.RealBag(base.rows(src, ids[len(ids) // 2])))
        labels = discretize_labels(ref["train"][0], edges)
        model, first, probe = base.fit_arm(
            first_bags,
            alternate,
            rna,
            labels,
            ref["train"][1],
            torch.arange(n),
            CELL["seed"],
            device,
            epochs,
            probe_epochs,
        )
        stats = [torch.std_mean(b.x, dim=0, unbiased=False) for b in first_bags]
        raw = {k: torch.stack(xs).numpy() for k, xs in zip(("std", "mean"), zip(*stats))}
        for src in sources:
            src.assert_unchanged()
        base.identity(manifest, reference, report)
        single_sum = branches.synergy_single_inputs(model, first_bags, rna, device) if interpret else None
        result = compare_heads(
            first,
            probe,
            rna,
            raw,
            ref,
            edges,
            anchors,
            audit_fusion=previous is not None and not interpret,
            single_sum=single_sum,
        )
        return dict(result, ssl_epochs=epochs, probe_epochs=probe_epochs)
    finally:
        close(cohort)


def version():
    return base.fingerprint(
        dict(
            base=base.protocol(),
            files={
                name: digest(Path(__file__).with_name(name))
                for name in (
                    "blca_head_audit.py",
                    "four_cls_heads.py",
                    "paired_c_bootstrap.py",
                    "summarize_5090.py",
                    "blca_fusion.py",
                    "miib_alignment.py",
                    "miib_branches.py",
                    "residual_gain.py",
                )
            },
        )
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--prior", type=Path, default=PRIOR)
    parser.add_argument("--runs", type=Path, default=base.QUEUE)
    parser.add_argument("--inputs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    analysis = parser.add_mutually_exclusive_group()
    analysis.add_argument("--fusion", action="store_true", help="Audit RNA penalty and frozen-offset fusion")
    analysis.add_argument(
        "--interpret", action="store_true", help="Audit MIIB branches and patient alignment"
    )
    parser.add_argument(
        "--heads", type=Path, help="Raw completed head_audit.json for --interpret or --fusion"
    )
    parser.add_argument("--device", default="cuda:0")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="Read-only input and report checks (default)")
    mode.add_argument("--replay-matched", action="store_true", help="Run exactly one matched GPU replay")
    args = parser.parse_args(argv)
    needs_heads = args.fusion or args.interpret
    if args.heads and not needs_heads:
        parser.error("--heads requires --fusion or --interpret")
    default_output = FUSION_OUTPUT if args.fusion else OUTPUT
    args.out = args.out or (INTERPRET_OUTPUT if args.interpret else default_output)
    previous = None
    if needs_heads:
        heads = args.heads or OUTPUT
        head_source = heads.read_bytes()
        previous = json.loads(head_source)
        if not isinstance(previous, dict):
            raise ValueError("Expected a raw head report")
    source = args.prior.read_bytes()
    prior = json.loads(source)
    args.encoder, args.cancers, args.folds = "uni", ["blca"], [0]
    tasks = list(base.discover(args))
    if len(tasks) != 1 or tasks[0][:2] != ("blca", 0):
        raise ValueError("Expected exactly one UNI BLCA fold 0 input")
    _, _, manifest, ref, report = tasks[0]
    anchors = reference_scores(prior, report)
    if needs_heads:
        head_references(previous, anchors, report)
        print("Original matched report and 11 head scores checked.")
    if not args.replay_matched:
        print("Preflight only: original inputs and report metadata agree. No training.")
        return
    if args.out.exists():
        raise FileExistsError("Output already exists. Inspect it instead of repeating the replay.")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Replay requires the CUDA server")
    import fcntl

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with (args.out.parent / ".heads.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.out.exists():
            raise FileExistsError("Output already exists. Inspect it instead of repeating the replay.")
        torch.cuda.set_device(device)
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        signature = version()
        with threadpool_limits(limits=1):
            result = replay_matched(
                manifest, ref, report, prior, device, previous=previous, interpret=args.interpret
            )
        if needs_heads:
            if heads.read_bytes() != head_source:
                raise RuntimeError("Head report changed during replay")
            result["head_report_hash"] = base.fingerprint(previous)
        if args.prior.read_bytes() != source or signature != version():
            raise RuntimeError("Source or prior report changed during replay")
        base.publish(args.out, dict(result, protocol=signature))
        print("Completed one matched replay. Aggregate report:", args.out)
        if args.interpret:
            print("Primary:", result["primary"], result["comparisons"][result["primary"]])


if __name__ == "__main__":
    main()
