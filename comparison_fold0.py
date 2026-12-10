"""Locked one-fold BLCA driver for the ``miib_full_query`` arm.

Uses the published legacy parity scoring unchanged, including its short metric
grid conventions.

The arm list is a single entry.  The routed arms, the official comparators
(CAMR, MorphID, PIBD, DeReF, DIMAF), the project method and the five-fold
plumbing have been removed from the repository.
"""
import argparse
import csv
from dataclasses import asdict
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import time

import numpy as np
import torch

from cancer_parity import (_json_float, dct_bin_edges, discretize_labels, discrete_nll,
                           discrete_survival, dct_risk, parity_metrics, DISCRETE_NLL_VERSION)
from cancer_parity_bag import BudgetedPatientBag
from comparison_batching import ReferenceBatchConfig, patient_batches, validate_config
from cancer_rna import fit_rna_scaler, transform_rna
from cancer_stream_data import load_stream_manifest, stream_cohort_fingerprint
from comparison_miib import MIIB_MODEL, MIIB_SETTINGS, PROBE_EPOCHS
from comparison_miib_runner import run_miib


DEFAULT_MODEL = MIIB_MODEL
MIIB_REFERENCE_DONORS = 8
MODELS = (MIIB_MODEL,)
UNAVAILABLE = {'murrenet': 'Verified author implementation not available; no placeholder model.',
               'mohd': 'Verified author implementation and hierarchical input contract not available.'}
PROTOCOL = 'blca_fold0_full_dense_patientwise_v3'


def cohort_protocol(report, cohort):
    """Build the protocol identifier for the cohort actually being compared.

    The reference report records the split it was trained on, for example
    ``5fold/blca/fold_0 (legacy_val)``.  The cancer and the fold are taken
    from that string so the identifier cannot silently claim BLCA fold 0
    while another cohort is being run.  A reference that does not name a
    recognisable split keeps the historical BLCA identifier, which is the
    only cohort the constant was ever written for.
    """
    split = str((report.get('protocol') or {}).get('split') or '')
    match = re.search(r'5fold/([A-Za-z0-9_]+)/fold_(\d+)', split)
    if not match:
        return PROTOCOL
    cancer, fold = match.group(1), match.group(2)
    return f'{cancer}_fold{fold}_full_dense_patientwise_v3'


def cohort_identity(report, cohort):
    """Return the cancer and fold of the compared cohort, when it is known."""
    split = str((report.get('protocol') or {}).get('split') or '')
    match = re.search(r'5fold/([A-Za-z0-9_]+)/fold_(\d+)', split)
    if not match:
        return None, None
    return match.group(1), int(match.group(2))

SETTINGS = dict(fold=0, endpoint='DSS', time_unit='months', seed=3, epochs=PROBE_EPOCHS,
                init_seed=3,
                patient_batch_size=20, num_patches=4096, patch_chunk_size=4096,
                n_bins=4, alpha_surv=.5, lr=5e-4, weight_decay=5e-4,
                scheduler='CosineAnnealingLR(T_max=30)', rna_scale_policy='none',
                selection='maximum validation Harrell C, earliest exact tie',
                default_model=DEFAULT_MODEL,
                loss_version=DISCRETE_NLL_VERSION,
                metric_convention='legacy scoring plus separately labelled finite-edge audit',
                batching='same epoch order and merged tail for all arms; minimum B=hidden+1')
SOURCE_MODULES = ('comparison_fold0', 'comparison_miib', 'comparison_miib_runner',
                  'comparison_batching',
                  'cancer_parity', 'cancer_parity_bag', 'cancer_parity_audit',
                  'cancer_rna', 'cancer_metrics', 'cancer_stream_data',
                  'cancer_single_view')


def full_config(kwargs):
    dimensions = {key: kwargs[key] for key in ('hidden', 'common', 'local_dim', 'local_common',
                                              'interaction_strength', 'match_temperature')}
    return ReferenceBatchConfig(**dimensions, epochs=30, patience=31, lr=5e-4, weight_decay=5e-4,
                                seed=3, rna_scale_policy='none')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode('utf-8')).hexdigest()


def write_new(path, data):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def sources():
    return {name: digest(importlib.import_module(name).__file__) for name in SOURCE_MODULES}


def read_reference(path, cohort):
    values = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            identity, split = row['patient_id'].strip(), row['split'].strip()
            if not identity or identity in values or split not in ('train', 'val'):
                raise ValueError('Survival reference requires unique train/val identities, no test')
            t, e = float(row['time']), float(row['event'])
            if not math.isfinite(t) or t < 0 or e not in (0., 1.):
                raise ValueError('Invalid double-precision survival reference')
            values[identity] = (split, t, e)
    expected = {p for data in cohort.values() for p in data['ids']}
    if set(values) != expected:
        raise ValueError('Survival reference IDs differ from the complete train/val cohort')
    result = {}
    for split, data in cohort.items():
        rows = [values[p] for p in data['ids']]
        if any(r[0] != split for r in rows):
            raise ValueError('Survival reference split differs from manifest')
        t, e = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
        if (not np.array_equal(e, data['event'].numpy())
                or not np.allclose(t, data['time'].numpy(), atol=2e-6, rtol=2e-7)):
            raise ValueError('Double survival reference labels differ from manifest')
        result[split] = (t, e)
    return result


def load_inputs(manifest, survival_reference, reference_run):
    with Path(manifest).open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if any(r['split'].strip().lower() not in ('train', 'val') for r in rows):
        raise ValueError('Expected explicit train/val-only manifest; test rejected BEFORE input I/O')
    report_path = Path(reference_run)/'report.json'
    ckpt_path = Path(reference_run)/'checkpoint.pt'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if (report.get('endpoint') != 'DSS' or report.get('time_unit') != 'months'
            or report.get('n_bins') != 4 or report.get('alpha_surv') != .5
            or report.get('num_patches') != 4096 or report['config']['seed'] != 3
            or report['config']['epochs'] != 30 or len(report['history']) != 30
            or any(report['effective_loss_weights'].values())
            or report['config']['rna_scale_policy'] != 'none'):
        raise ValueError('Reference must be the completed 30-epoch seed3 DSS parity aux-off run')
    if report['manifest_sha256'] != digest(manifest):
        raise ValueError('Manifest differs from completed reference run')
    rna_files = sorted({str((Path(manifest).resolve().parent/r['rna_npy']).resolve()) for r in rows})
    file_hashes = {str(Path(p).resolve()): digest(p) for p in
                   [manifest, survival_reference, report_path, ckpt_path]+rna_files}
    cohort = load_stream_manifest(manifest, 'single_view', include_test=False)
    try:
        fingerprint = stream_cohort_fingerprint(cohort, 'single_view')
        if fingerprint != report['cohort_input_sha256']:
            raise ValueError('Patient inputs differ from completed parity reference')
        for split, data in cohort.items():
            if (len(data['ids']) != report['patients'][split]
                    or int(data['event'].sum()) != report['events'][split]):
                raise ValueError('Patient/event counts differ from parity reference')
        reference = read_reference(survival_reference, cohort)
        edges = dct_bin_edges(*reference['train'], 4)
        if [_json_float(x) for x in edges] != report['bin_edges']:
            raise ValueError('Train-fitted bin edges differ from parity reference')
        return cohort, reference, edges, report, file_hashes
    except BaseException:
        close(cohort)
        raise


def close(cohort):
    for data in cohort.values():
        for bag in data['bags']:
            if hasattr(bag, 'close'):
                bag.close()


def input_metadata(cohort, reference, edges, report, file_hashes):
    return {'file_sha256': file_hashes, 'cohort_input_sha256': report['cohort_input_sha256'],
            'bin_edges': [_json_float(x) for x in edges],
            'patients': {s: len(d['ids']) for s, d in cohort.items()},
            'events': {s: int(d['event'].sum()) for s, d in cohort.items()},
            'order_sha256': {s: json_hash(d['ids']) for s, d in cohort.items()},
            'double_labels_sha256': {s: json_hash([t.tolist(), e.tolist()]) for s, (t, e) in reference.items()},
            'path_dim': cohort['train']['bags'][0].feature_dim, 'rna_dim': cohort['train']['rna'].shape[1],
            'native_model_kwargs': report['model_kwargs'],
            'reference_role': 'Legacy run supplies input identity only; weights and scores are not reused.',
            'prior_sealed_patient_overlap': 'Not established by manifest without historical ID intersection; do not infer sealed status.'}


def hash_seed_state():
    """The **actual** hash-randomization state of this interpreter.

    ``PYTHONHASHSEED`` is only read when the interpreter starts, so checking
    ``os.environ`` at runtime only says what the value was *intended* to be;
    ``sys.flags.hash_randomization`` says whether it actually took effect.
    The patch sampler is now seeded through a SHA-256 digest and therefore
    does not depend on the hash state at all, but the state is still recorded
    so that a report never claims a determinism it did not have.
    """
    return {'python_hash_seed_env': os.environ.get('PYTHONHASHSEED'),
            'hash_randomization_active': bool(sys.flags.hash_randomization),
            'sampler_depends_on_python_hash': False}


def make_plan(manifest, survival_reference, reference_run, *, validation_curves=False,
              init_seed=None, epochs=None):
    cohort, reference, edges, report, file_hashes = load_inputs(manifest, survival_reference, reference_run)
    try:
        cancer, fold = cohort_identity(report, cohort)
        settings = {**SETTINGS, 'fold': fold if fold is not None else SETTINGS['fold']}
        if init_seed is not None:
            # The initialization seed is a separate, recorded quantity.  The
            # protocol seed stays fixed, so the donor reservation, the batch
            # order and the patch sampling are unchanged and only the random
            # initialization of the model differs.  That is what makes two
            # runs with different initialization seeds comparable.
            settings['init_seed'] = int(init_seed)
        if epochs is not None:
            # The supervised epoch budget belongs to the plan, not to the
            # runner, because the runner refuses to override it.  The self
            # supervised budget is separate and stays in MIIB_SETTINGS.
            if type(epochs) is not int or epochs < 1:
                raise ValueError('The epoch budget must be a positive integer')
            settings['epochs'] = int(epochs)
        return {'protocol': cohort_protocol(report, cohort),
                'cohort': {'cancer': cancer, 'fold': fold,
                           'reference_split': str((report.get('protocol') or {}).get('split') or '')},
                'settings': settings,
                'available_models': list(MODELS),
                'miib_reference_donors': MIIB_REFERENCE_DONORS,
                'validation_curves': validation_curves,
                'miib_settings': MIIB_SETTINGS,
                'full_model_config': asdict(full_config(report['model_kwargs'])),
                'unavailable_models': UNAVAILABLE, 'inputs': input_metadata(cohort, reference, edges, report, file_hashes),
                'source_sha256': sources(),
                'hash_seed_state': hash_seed_state(),
                'versions': {'python': platform.python_version(), 'torch': str(torch.__version__),
                             'numpy': np.__version__, 'sksurv': importlib.import_module('sksurv').__version__},
                'scope': 'one supplied legacy fold0 only; best/last EPOCH, not an independent test',
                'reference_run': str(Path(reference_run).resolve()),
                'manifest': str(Path(manifest).resolve()),
                'survival_reference': str(Path(survival_reference).resolve())}
    finally:
        close(cohort)


def evaluate_logits(logits, labels, reference, edges):
    survival = discrete_survival(logits).numpy()
    result = parity_metrics(*reference['train'], *reference['val'], survival, edges)
    from cancer_parity_audit import audit_parity_metrics
    result['finite_edge_audit'] = audit_parity_metrics(*reference['train'], *reference['val'], survival, edges)
    result['validation_nll'] = float(discrete_nll(logits, labels, torch.tensor(1-reference['val'][1]), alpha=.5))
    if result['c_index'] is None:
        raise ValueError('No defined validation Harrell C; keep errors, do not select a substitute metric')
    return result, survival


def save_predictions(path, ids, survival):
    with Path(path).open('x', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['patient_id', 'risk']+[f'survival_bin_{k}' for k in range(4)])
        writer.writerows([p, float(r), *map(float, s)] for p, r, s in zip(ids, dct_risk(survival), survival))


def run_model(plan_path, plan_sha256, model_id, out, device='cpu', smoke=False, epochs=None):
    if model_id not in MODELS:
        raise ValueError(UNAVAILABLE.get(model_id, 'Unknown model; no implicit substitute'))
    if epochs is not None:
        raise ValueError('MIIB epochs are fixed by the plan; use --smoke for one-epoch checks')
    destination = Path(out)
    if destination.exists():
        raise FileExistsError(destination)
    if digest(plan_path) != plan_sha256:
        raise ValueError('Plan SHA mismatch')
    plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
    # Rebuild and compare ALL inputs, code, settings and RNG signature before training.
    curve_mode = plan.get('validation_curves', False)
    actual = make_plan(plan['manifest'], plan['survival_reference'], plan['reference_run'],
                       validation_curves=curve_mode,
                       init_seed=plan['settings'].get('init_seed'),
                       epochs=plan['settings'].get('epochs'))
    if actual != plan:
        raise ValueError('Plan no longer matches inputs/source/runtime/sampling settings')
    cohort, reference, edges, original_report, hashes = load_inputs(
        plan['manifest'], plan['survival_reference'], plan['reference_run'])
    started = time.perf_counter()
    try:
        if input_metadata(cohort, reference, edges, original_report, hashes) != plan['inputs']:
            raise ValueError('Inputs changed between plan verification and training load')
        destination.mkdir(parents=True, exist_ok=False)  # Atomically reserve this run, including failures.
        device = torch.device(device)
        if device.type == 'cuda':
            torch.zeros(1, device=device)
            torch.cuda.synchronize(device)
        # The initialization seed is recorded in the plan and is the only
        # quantity that differs between two runs that are meant to differ in
        # their initialization.  The protocol seed stays fixed.
        torch.manual_seed(plan['settings'].get('init_seed', SETTINGS['init_seed']))
        # warn_only=False is required, not optional: with warn_only=True PyTorch
        # keeps the non deterministic Flash Attention backward kernel
        # (flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel), whose reduction order
        # follows the thread schedule. The forward output and the loss stay bit
        # identical while the attention gradient diverges by ~1e-6, which over
        # the training budget moves the validation concordance by ~0.11.
        # See MIIB_ATTENTION_NONDETERMINISM_20261201.md.
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        runtime = {'device': str(device), 'cuda_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                   'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                   'deterministic_algorithms': 'strict', 'tf32': False}
        bags = {s: [BudgetedPatientBag(b, SETTINGS['num_patches'],
                                      'train' if s == 'train' else 'eval', SETTINGS['seed'])
                    for b in d['bags']] for s, d in cohort.items()}
        labels = {s: torch.from_numpy(discretize_labels(t, edges)) for s, (t, _) in reference.items()}
        cfg = full_config(original_report['model_kwargs'])
        minimum = validate_config(cfg, 'feature_noise', SETTINGS['patient_batch_size'], SETTINGS['patch_chunk_size'])

        def check_inputs():
            verify_run_inputs(cohort, plan, plan_path, plan_sha256)

        return run_miib(plan, plan_sha256, destination, device, runtime, smoke,
                        cohort, bags, labels, reference, edges, minimum, check_inputs)
    finally:
        close(cohort)


def verify_run_inputs(cohort, plan, plan_path, plan_sha256, *, source_hashes=None):
    expected_sources = plan['source_sha256'] if source_hashes is None else source_hashes
    for data in cohort.values():
        for bag in data['bags']:
            bag.assert_unchanged()
    if (any(digest(p) != h for p, h in plan['inputs']['file_sha256'].items())
            or sources() != expected_sources or digest(plan_path) != plan_sha256):
        raise RuntimeError('Input, code or plan changed during run; refuse to publish comparison output')


def summarize(run_dirs, out):
    """Collect the reports of the runs and write one summary.

    The arm list is a single entry, so the summary is the report of one
    non-smoke MIIB run.  Three guards apply.

    First, every summarized run must come from the same plan.  Second, the
    protocol identifier must be one this protocol layer can legitimately
    produce, and the loss version must be the current one in both the report
    and its settings; a missing field is a refusal, not a default.  Third, a
    smoke run or a run that touched the test split is refused.
    """
    records = [json.loads((Path(d)/'report.json').read_text(encoding='utf-8')) for d in run_dirs]
    if not records or len({r['plan_sha256'] for r in records}) != 1:
        raise ValueError('Every compared model must use exactly the same input/protocol plan')
    # Every arm of one fold shares a single plan, so the protocol identifier
    # is taken from the records themselves and must be identical across them.
    # A fixed constant would reject any cohort other than the historical BLCA
    # fold 0, but a merely self-consistent identifier would also accept a
    # damaged or invented one, so the value is checked against the set of
    # identifiers this protocol layer can legitimately produce.
    protocols = {r.get('protocol') for r in records}
    if len(protocols) != 1:
        raise ValueError('Every compared model must use exactly the same protocol identifier')
    protocol = protocols.pop()
    if not isinstance(protocol, str) or not re.fullmatch(
            r'[a-z0-9]+_fold\d+_full_dense_patientwise_v3', protocol):
        raise ValueError('Refuse missing or different protocol/loss versions; current patientwise V3 reports required')
    if any(r.get('loss_version') != DISCRETE_NLL_VERSION
           or not isinstance(r.get('settings'), dict)
           or r['settings'].get('loss_version') != DISCRETE_NLL_VERSION for r in records):
        raise ValueError('Refuse missing or different protocol/loss versions; current patientwise V3 reports required')
    if len(records) != 1 or records[0]['smoke_only'] or records[0]['test_evaluated']:
        raise ValueError('Summarize standalone non-smoke MIIB runs individually')
    if records[0].get('model_id') != MIIB_MODEL:
        raise ValueError('The only summarized arm is miib_full_query')
    write_new(out, records[0])
    return records[0]



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('plan')
    p.add_argument('--manifest', required=True)
    p.add_argument('--survival-reference', required=True)
    p.add_argument('--reference-run', required=True)
    p.add_argument('--validation-curves', action='store_true',
                   help='Validate MIIB after each supervised training epoch')
    p.add_argument('--init-seed', type=int, default=None,
                   help='Random initialization seed recorded in the plan; the protocol seed '
                        'and therefore the cohort, the batch order and the patch sampling '
                        'stay fixed. Defaults to the protocol seed.')
    p.add_argument('--epochs', type=int, default=None,
                   help='Supervised epoch budget recorded in the plan. The runner refuses to '
                        'override it, so the budget is locked here and travels with the plan.')
    p.add_argument('--out', required=True)
    p = sub.add_parser('run')
    p.add_argument('--plan', required=True)
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--model', choices=MODELS+tuple(UNAVAILABLE), default=DEFAULT_MODEL,
                   help='The only arm is miib_full_query: full MIIB self-supervision '
                        'followed by a frozen-Fusion patientwise survival probe')
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--smoke', action='store_true', help='One-epoch engineering check; excluded from comparison')
    p.add_argument('--epochs', type=int, default=None,
                   help='Override the protocol epoch count; the summary refuses runs that differ')
    p = sub.add_parser('summary')
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--out', required=True)
    a = parser.parse_args()
    if Path(a.out).exists():
        raise FileExistsError(a.out)
    if a.action == 'plan':
        write_new(a.out, make_plan(a.manifest, a.survival_reference, a.reference_run,
                                   validation_curves=a.validation_curves,
                                   init_seed=a.init_seed,
                                   epochs=a.epochs))
    elif a.action == 'run':
        run_model(a.plan, a.plan_sha256, a.model, a.out, a.device, a.smoke, a.epochs)
    else:
        summarize(a.runs, a.out)
    print(json.dumps({'action': a.action, 'out': a.out}), flush=True)


if __name__ == '__main__':
    main()
