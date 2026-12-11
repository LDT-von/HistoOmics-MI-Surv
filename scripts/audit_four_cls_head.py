"""Audit train-mean centering and baseline hazard initialization on frozen four-CLS features."""

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from sksurv.metrics import concordance_index_censored

from cancer_parity import dct_bin_edges, dct_risk, discrete_nll, discrete_survival, discretize_labels
from cancer_parity_bag import BudgetedPatientBag
from cancer_rna import transform_rna
from cancer_stream_data import load_stream_manifest, stream_cohort_fingerprint
from comparison_batching import patient_batches
from comparison_fold0 import close, digest, read_reference
from comparison_miib import FullQueryMIIB, MIIB_SETTINGS, PROBE_FEATURES, encode_probe_features


def score(logits, times, events, labels):
    logits = logits.detach().cpu()
    survival = discrete_survival(logits).numpy()
    risk = dct_risk(survival)
    c = concordance_index_censored(events.astype(bool), times, risk, tied_tol=1e-8)[0]
    nll = discrete_nll(logits, labels.cpu(), torch.from_numpy(1 - events), alpha=.5)
    return dict(c_index=float(c), nll=float(nll), risk_sd=float(risk.std())), survival


def initial_bias(train_labels, train_events):
    """Train-only bin log odds for the alpha=.5 objective, with a half count per outcome."""
    events = torch.as_tensor(train_events).bool()
    bins = torch.arange(4)
    y = train_labels.cpu()[:, None]
    failures = (events[:, None] & (y == bins)).sum(dim=0)
    survived = (events[:, None] & (y > bins)).sum(dim=0)
    survived = survived + .5 * (~events[:, None] & (y >= bins)).sum(dim=0)
    return ((failures + .5) / (survived + .5)).log()


def replay(features, reference, labels, schedule, centered, contrast_epoch=None, bias=None):
    train, val = features
    if centered:
        mean = train.mean(dim=0)
        train, val = train - mean, val - mean
    device = train.device
    head = torch.nn.Linear(train.shape[1], 4, device=device)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    if bias is not None:
        with torch.no_grad():
            head.bias.copy_(bias)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0005, weight_decay=.0005)
    train_y = labels['train'].to(device)
    train_censor = torch.from_numpy(1 - reference['train'][1]).to(device)
    history = []
    earlier = None
    crossover = None
    for epoch, batches in enumerate(schedule, 1):
        for indices in batches:
            ix = indices.to(device)
            optimizer.zero_grad(set_to_none=True)
            nll = discrete_nll(head(train[ix]).double(), train_y[ix], train_censor[ix].double(), alpha=.5)
            loss = nll + MIIB_SETTINGS['probe_l2'] * head.weight.square().sum()
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite head loss at epoch {epoch}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():
            train_logits, val_logits = head(train), head(val)
            train_scores, _ = score(train_logits, *reference['train'], labels['train'])
            val_scores, val_survival = score(val_logits, *reference['val'], labels['val'])
            if epoch == contrast_epoch and epoch < len(schedule):
                earlier = (train_logits.mean(dim=0), val_logits)
            if epoch == len(schedule) and earlier is not None:
                early_mean, early_val = earlier
                last_mean = train_logits.mean(dim=0)
                # Each bin's logit is its training mean plus that patient's deviation.
                # Swap just the four means between the two fitted heads.
                early_mean_last_deviation = early_mean + (val_logits - last_mean)
                last_mean_early_deviation = last_mean + (early_val - early_mean)
                crossover = dict(earlier_epoch=contrast_epoch, last_epoch=epoch,
                                 early_mean_last_deviation=score(early_mean_last_deviation,
                                     *reference['val'], labels['val'])[0],
                                 last_mean_early_deviation=score(last_mean_early_deviation,
                                     *reference['val'], labels['val'])[0])
        history.append(dict(epoch=epoch, train=train_scores, val=val_scores))
    return history, val_survival, crossover


def verify_last(run, ids, result, last, survival):
    with (run / 'four_val_predictions.csv').open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    by_id = {r['patient_id']: r for r in rows}
    if len(by_id) != len(rows) or len(ids) != len(set(ids)) or set(by_id) != set(ids):
        raise ValueError('Saved validation IDs and replay IDs differ')
    expected = np.array([[float(by_id[i][f'survival_bin_{k}']) for k in range(4)] for i in ids])
    np.testing.assert_allclose(survival, expected, rtol=0, atol=2e-5)
    np.testing.assert_allclose([last['c_index'], last['nll']], [result['Harrell_C'], result['NLL']],
                               rtol=0, atol=1e-5)
    return float(np.abs(survival - expected).max())


def verify_replay(run, ids, result, history, survival):
    error = verify_last(run, ids, result, history[-1]['val'], survival)
    if 'validation_history' in result:
        saved = result['validation_history']
        if [p['epoch'] for p in saved] != [p['epoch'] for p in history]:
            raise ValueError('Saved and replayed epoch numbers differ')
        for old, new in zip(saved, history):
            np.testing.assert_allclose([new['val'][k] for k in ('c_index', 'nll')],
                                       [old[k] for k in ('c_index', 'nll')], rtol=0, atol=1e-5)
    return error


def fit_bin_offsets(train_logits, labels, events):
    """Fit additive constants at fixed slopes using the original weighted, clamped training NLL."""
    z = train_logits.detach().cpu().double()
    y = labels.detach().cpu()
    censor = 1 - torch.as_tensor(events, dtype=torch.float64)
    bins = torch.arange(z.shape[1])
    # For a bin with no failure or no survivor contribution there is no identified finite optimum.
    failures = ((censor == 0)[:, None] & (y[:, None] == bins)).any(0)
    survivors = ((y[:, None] > bins) | ((censor == 1)[:, None] & (y[:, None] == bins))).any(0)
    active = failures & survivors
    offsets = torch.zeros_like(bins, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([offsets], max_iter=100, tolerance_grad=1e-10,
                                  tolerance_change=1e-14, line_search_fn='strong_wolfe')

    def objective():
        return discrete_nll(z + offsets * active, y, censor, alpha=.5)

    def closure():
        optimizer.zero_grad()
        loss = objective()
        loss.backward()
        return loss

    initial = objective().item()
    optimizer.step(closure)
    final = closure().item()
    if not math.isfinite(final) or final > initial + 1e-9 or not (offsets.grad.abs().max() < 1e-6):
        raise ValueError('Could not verify the training-only offset fit')
    return offsets.detach() * active, active


def audit(args):
    report = json.loads((args.run / 'report.json').read_text(encoding='utf-8'))
    result = report['results']['four']
    checkpoint = args.run / 'checkpoint_last.pt'
    if (report['endpoint'] != 'DSS' or report['patch_budget'] != 4096 or report['probe_epochs'] != 15
            or report['patient_batch_size'] != 8 or report['rna_scaling'] != 'clamp'
            or tuple(result['feature_order']) != PROBE_FEATURES):
        raise ValueError('Expected a 4096-patch DSS run with the original 15-epoch four-CLS head')
    if digest(checkpoint) != report['checkpoint_sha256']:
        raise ValueError('Checkpoint digest differs from report')
    hashes = report['input_sha256']
    if digest(args.manifest) != hashes['manifest'] or digest(args.survival_reference) != hashes['survival_reference']:
        raise ValueError('Input file digests differ from report')
    with args.manifest.open(encoding='utf-8-sig', newline='') as handle:
        if any(r['split'].strip().lower() not in ('train', 'val') for r in csv.DictReader(handle)):
            raise ValueError('Expected a train/val-only manifest')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    device = torch.device(args.device or report['device'])
    model = FullQueryMIIB(**state['model_kwargs'])
    model.load_state_dict(state['model_state'], strict=True)
    model = model.to(device).eval().requires_grad_(False)
    del state['model_state']
    cohort = load_stream_manifest(args.manifest, 'single_view', include_test=False)
    try:
        if stream_cohort_fingerprint(cohort, 'single_view') != hashes['cohort_input']:
            raise ValueError('Cohort fingerprint differs from report')
        reference = read_reference(args.survival_reference, cohort)
        edges = dct_bin_edges(*reference['train'], 4)
        np.testing.assert_array_equal(edges, state['bin_edges'])
        features = []
        labels = {}
        for split in ('train', 'val'):
            group = cohort[split]
            bags = [BudgetedPatientBag(bag, 4096, 'eval', 3) for bag in group['bags']]
            rna = transform_rna(group['rna'], state['rna_scaler'])
            features.append(encode_probe_features(model, bags, rna, {'patch_chunk_size': 4096}, device).to(device))
            labels[split] = torch.from_numpy(discretize_labels(reference[split][0], edges))
        ids = list(cohort['val']['ids'])
        for group in cohort.values():
            for bag in group['bags']:
                bag.assert_unchanged()
    finally:
        close(cohort)
    del model
    metadata = dict(fold=report['fold'], pathology_features=report['pathology_features'],
                    ssl_epochs=report['ssl']['epochs'], source_commit=report['source_commit'],
                    input_sha256=hashes, checkpoint_sha256=report['checkpoint_sha256'],
                    device=str(device), torch=str(torch.__version__),
                    patients={s: len(t) for s, (t, _) in reference.items()},
                    events={s: int(e.sum()) for s, (_, e) in reference.items()})
    if getattr(args, 'fit_offsets_only', False):
        head = state['four_probe_state'] if 'four_probe_state' in state else state['probe_state']
        logits = {s: torch.nn.functional.linear(x, head['weight'].to(device), head['bias'].to(device)).cpu()
                  for s, x in zip(('train', 'val'), features)}
        train_scores, _ = score(logits['train'], *reference['train'], labels['train'])
        val_scores, survival = score(logits['val'], *reference['val'], labels['val'])
        before = dict(train=train_scores, val=val_scores)
        error = verify_last(args.run, ids, result, val_scores, survival)
        offsets, active = fit_bin_offsets(logits['train'], labels['train'], reference['train'][1])
        after = {s: score(z + offsets.to(z), *reference[s], labels[s])[0] for s, z in logits.items()}
        return dict(**metadata, replay_max_survival_error=error, original_last=before,
                    adjusted_last=after, logit_offsets=offsets.tolist(), fitted_bins=active.tolist())

    generator = torch.Generator().manual_seed(report['schedule_seed'])
    schedule = [patient_batches(torch.randperm(len(features[0]), generator=generator), 8, minimum=2)
                for _ in range(15)]
    earlier_epoch = result.get('best_c', {}).get('epoch')
    original, survival, crossover = replay(features, reference, labels, schedule,
                                           centered=False, contrast_epoch=earlier_epoch)
    error = verify_replay(args.run, ids, result, original, survival)
    centered, _, _ = replay(features, reference, labels, schedule, centered=True)
    bias = initial_bias(labels['train'], reference['train'][1])
    raw_prior, _, _ = replay(features, reference, labels, schedule, centered=False, bias=bias)
    centered_prior, _, _ = replay(features, reference, labels, schedule, centered=True, bias=bias)
    return dict(**metadata, replay_max_survival_error=error,
                original=original, train_mean_centered=centered, raw_with_train_bias=raw_prior,
                centered_with_train_bias=centered_prior, initial_train_bias=bias.tolist(),
                descriptive_peak_to_last_swap=crossover)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path, help='Original fold output containing report.json')
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--survival-reference', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path, help='New aggregate JSON file')
    parser.add_argument('--device', help='Defaults to the device in the source report')
    parser.add_argument('--fit-offsets-only', action='store_true',
                        help='Compare the saved last head with a training-only refit of four additive constants')
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f'Choose a new output file: {args.out}')
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    record = audit(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write('\n')
    if args.fit_offsets_only:
        print(record['fold'], 'original', record['original_last']['val'], 'adjusted', record['adjusted_last']['val'])
        return
    print(f"Replayed {record['fold']}. Fixed epoch 15 validation scores:")
    for arm in ('original', 'train_mean_centered', 'raw_with_train_bias', 'centered_with_train_bias'):
        print(arm, record[arm][-1]['val'])


if __name__ == '__main__':
    main()
