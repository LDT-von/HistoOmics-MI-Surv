"""Short diagnostic: is the CUDA attention backward reproducible for the old MIIB?

Scope, as requested:
  * old code at commit f2e3978, BLCA fold 0, arm miib_full_query
  * the archived plan is verified by SHA-256 before anything is loaded
  * at most two training batches, forward and backward only
  * no optimizer.step, no survival probe

For each batch the same forward and backward is repeated at least three
times under two settings that differ only in warn_only:

  A: torch.use_deterministic_algorithms(True, warn_only=True)
  B: torch.use_deterministic_algorithms(True, warn_only=False)

Every repetition restores the same initial weights and buffers, restores
the CPU and CUDA RNG state, clears the gradients and reuses the same
loaded WSI and RNA input.  The two view noises are hashed so that the
augmentation can be shown to be identical across repetitions.

Reported per batch and per group:
  * whether the repeats are bit identical
  * the number of differing elements and the maximum absolute difference
  * for the attention forward output, the self supervised loss, and the
    attention in_proj_weight gradient of the fusion and synergy blocks

The actual SDPA forward and backward operators are recorded with the
profiler.  A strict mode error or an automatic backend switch is recorded
as it happens and the run is not silently continued with another backend.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

OLD_TREE = Path('/data1/routed-five-curves-f2e3978')
sys.path.insert(0, str(OLD_TREE))

ARCHIVE = Path('/data1/decur_runs/ROUTED_FIVE_ARM_CURVES_FOLD0_20261130_154931_rtvT11')
EXPECTED_PLAN_SHA = 'c9fa46d586a0d9e4111072935db75f4ab079e509fe938d80fbef2e298f71fba9'
OUT = Path('/data1/decur_runs/DIAG_MIIB_ATTN_20261201')
DEVICE = torch.device('cuda:0')

REPEATS = 3
MAX_BATCHES = 2

PLAN = None


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def tensor_hash(t):
    return hashlib.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def tree_hash(value):
    """Hash a nested tuple of tensors, so the view noise can be compared."""
    if torch.is_tensor(value):
        return tensor_hash(value)
    return [tree_hash(item) for item in value]


def write_json(name, payload):
    path = OUT / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'  wrote {path}', flush=True)


def log(message):
    print(message, flush=True)


def verify_plan():
    plan_path = ARCHIVE / 'plan.json'
    actual = sha256_file(plan_path)
    log(f'plan sha256 actual   : {actual}')
    log(f'plan sha256 expected : {EXPECTED_PLAN_SHA}')
    if actual != EXPECTED_PLAN_SHA:
        raise SystemExit('REFUSE: the archived plan does not match the expected SHA-256')
    log('plan sha256 verified OK')
    return json.loads(plan_path.read_text(encoding='utf-8'))


def build_inputs(plan):
    """Reproduce the archived run's data path without training anything."""
    from comparison_fold0 import load_inputs, full_config, validate_config
    from comparison_routed import ROUTED_SETTINGS
    from cancer_parity_bag import BudgetedPatientBag
    from dense_routed_runner import reserve_routed_reference
    from cancer_pathway_stream import patient_batches
    from cancer_rna import fit_rna_scaler, transform_rna

    settings = plan['settings']
    manifest = str((ARCHIVE / '../PARITY_DCT_FOLD0/manifest.csv').resolve())
    survival = str((ARCHIVE / '../PARITY_DCT_FOLD0/survival_reference.csv').resolve())
    reference_run = str((ARCHIVE / '../PARITY_DCT_FOLD0/run_fold0_30ep').resolve())

    cohort, reference, edges, report, file_hashes = load_inputs(manifest, survival, reference_run)
    cfg = full_config(report['model_kwargs'])
    minimum = validate_config(cfg, 'feature_noise', settings['patient_batch_size'],
                              settings['patch_chunk_size'])

    seed = settings['seed']
    bags = {split: [BudgetedPatientBag(b, settings['num_patches'],
                                       'train' if split == 'train' else 'eval', seed)
                    for b in data['bags']]
            for split, data in cohort.items()}

    fit, (donors, donor_ids) = reserve_routed_reference(cohort['train'],
                                                         ROUTED_SETTINGS['donors'], minimum, seed)
    fit_ids = set(fit['ids'])
    fit_rows = torch.tensor([i for i, identity in enumerate(cohort['train']['ids'])
                             if identity in fit_ids])
    scaler = fit_rna_scaler(fit['rna'], settings['rna_scale_policy'])
    train = dict(rna=transform_rna(fit['rna'], scaler),
                 bags=[bags['train'][i] for i in fit_rows.tolist()])

    # The archived run uses evenly spaced evaluation rows for every patient.
    fixed = [BudgetedPatientBag(bag, settings['num_patches'], 'eval', seed) for bag in fit['bags']]

    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(fit_rows), generator=generator)
    batches = patient_batches(order, settings['patient_batch_size'], minimum)

    log(f'train fit patients : {len(fit_rows)}')
    log(f'patient batch size : {settings["patient_batch_size"]}')
    log(f'first batch sizes  : {[len(b) for b in batches[:4]]}')
    return train, fixed, batches, settings


def make_model(plan, device):
    from comparison_miib import FullQueryMIIB
    settings, cfg = plan['settings'], plan['miib_settings']
    kwargs = dict(width=plan['inputs']['path_dim'],
                  rna_dim=plan['inputs']['rna_dim'], heads=cfg['heads'])
    torch.manual_seed(3)
    model = FullQueryMIIB(**kwargs).to(device)
    return model, kwargs


def initial_state(model):
    """Weights and buffers, including the BatchNorm running statistics."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def run_one(model, plan, bags, rna, indices, device):
    """One forward and backward.  No optimizer step, no probe."""
    from comparison_miib import load_patches, miib_loss
    settings, cfg = plan['settings'], plan['miib_settings']

    captured = {}

    def hook(module, args, output):
        # nn.MultiheadAttention returns (attn_output, attn_weights).
        value = output[0] if isinstance(output, tuple) else output
        captured['fusion_attention_output'] = value.detach().clone()

    handle = model.fusion.attention.register_forward_hook(hook)

    model.train()
    model.zero_grad(set_to_none=True)
    patches = load_patches(bags, indices, settings['patch_chunk_size'], device)
    rna_batch = rna[indices].to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        views = tuple(model.ssl_view(patches, rna_batch, cfg['view_noise']) for _ in range(2))
    loss = miib_loss(views, cfg)
    loss.backward()
    handle.remove()

    return dict(loss=float(loss.detach()),
                views=[tree_hash(view) for view in views],
                fusion_forward=captured['fusion_attention_output'],
                fusion_grad=model.fusion.attention.in_proj_weight.grad.detach().clone(),
                synergy_grad=model.synergy.attention.in_proj_weight.grad.detach().clone())


def compare(reference, other):
    if reference.shape != other.shape:
        return dict(bit_equal=False, differing_elements=-1, max_abs_diff=float('inf'),
                    shape_reference=list(reference.shape), shape_other=list(other.shape))
    diff = (reference != other)
    n = int(diff.sum())
    return dict(bit_equal=(n == 0), differing_elements=n,
                max_abs_diff=float((reference - other).abs().max()) if n else 0.0,
                shape_reference=list(reference.shape))


def group_repeatability(records):
    base = records[0]
    out = {}
    values = [r['loss'] for r in records]
    out['loss'] = dict(values=values, bit_equal_all_equal=len(set(values)) == 1,
                       max_abs_diff=(max(values) - min(values)) if values else 0.0)
    for key in ('fusion_forward', 'fusion_grad', 'synergy_grad'):
        rows = [compare(base[key], r[key]) for r in records[1:]]
        out[key] = dict(bit_equal_all=all(r['bit_equal'] for r in rows),
                        differing_elements=max((r['differing_elements'] for r in rows), default=0),
                        max_abs_diff=max((r['max_abs_diff'] for r in rows), default=0.0),
                        per_repetition=rows)
    out['view_hashes'] = [r['views'] for r in records]
    out['view_hashes_identical'] = all(r['views'] == records[0]['views'] for r in records)
    return out


def sdpa_operators(model, bags, rna, indices, device):
    """Record the SDPA forward and backward operators with the profiler."""
    from comparison_miib import load_patches, miib_loss
    settings, cfg = PLAN['settings'], PLAN['miib_settings']
    model.train()
    model.zero_grad(set_to_none=True)
    patches = load_patches(bags, indices, settings['patch_chunk_size'], device)
    rna_batch = rna[indices].to(device)
    names = []
    try:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                views = tuple(model.ssl_view(patches, rna_batch, cfg['view_noise']) for _ in range(2))
            loss = miib_loss(views, cfg)
            loss.backward()
        for event in prof.key_averages():
            key = event.key.lower()
            if ('scaled_dot_product' in key or 'flash' in key or 'attention' in key
                    or 'mem_efficient' in key or 'cudnn' in key or 'aten::_scaled' in key):
                names.append(dict(name=event.key, count=event.count))
    except Exception as exc:
        names.append(dict(name='profiler_failed', error=f'{type(exc).__name__}: {exc}'))
    finally:
        model.zero_grad(set_to_none=True)
    return names


def main():
    global PLAN
    OUT.mkdir(parents=True, exist_ok=True)

    log('=== environment ===')
    env = dict(python=sys.version.split()[0], torch=torch.__version__,
               device=str(DEVICE),
               cuda_name=torch.cuda.get_device_name(DEVICE) if DEVICE.type == 'cuda' else None,
               cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
               pythonhashseed=os.environ.get('PYTHONHASHSEED'),
               old_tree=str(OLD_TREE),
               old_commit=os.popen(f'git -C {OLD_TREE} rev-parse HEAD').read().strip())
    for key, value in env.items():
        log(f'  {key}: {value}')

    log('')
    log('=== plan verification ===')
    PLAN = verify_plan()

    log('')
    log('=== building the archived data path ===')
    train, fixed, batches, settings = build_inputs(PLAN)
    rna = train['rna']

    results = dict(environment=env, plan_sha256=EXPECTED_PLAN_SHA, batches=[])

    for batch_index in range(min(MAX_BATCHES, len(batches))):
        indices = batches[batch_index]
        log('')
        log(f'=== batch {batch_index + 1} (patients {len(indices)}) ===')

        model, kwargs = make_model(PLAN, DEVICE)
        state = initial_state(model)

        torch.manual_seed(3)
        if DEVICE.type == 'cuda':
            torch.cuda.manual_seed_all(3)
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if DEVICE.type == 'cuda' else None

        batch_record = dict(index=batch_index + 1, patients=len(indices), groups={})

        for label, warn_only in (('A_warn_only_true', True), ('B_warn_only_false', False)):
            log(f'  --- group {label} ---')
            records = []
            error = None
            for repetition in range(REPEATS):
                torch.set_rng_state(cpu_rng)
                if DEVICE.type == 'cuda':
                    torch.cuda.set_rng_state_all(cuda_rng)
                model.load_state_dict(state, strict=True)
                try:
                    torch.use_deterministic_algorithms(True, warn_only=warn_only)
                except Exception as exc:
                    error = f'use_deterministic_algorithms raised {type(exc).__name__}: {exc}'
                    log(f'    repetition {repetition + 1}: {error}')
                    break
                try:
                    record = run_one(model, PLAN, fixed, rna, indices, DEVICE)
                except Exception as exc:
                    import traceback
                    error = f'forward/backward raised {type(exc).__name__}: {exc}'
                    log(f'    repetition {repetition + 1}: {error}')
                    log(traceback.format_exc())
                    break
                records.append(record)
                log(f'    repetition {repetition + 1}: loss = {record["loss"]:.10f}')
            if error:
                batch_record['groups'][label] = dict(error=error, repeats_completed=len(records))
                torch.use_deterministic_algorithms(True, warn_only=True)
                continue
            summary = group_repeatability(records)
            summary['warn_only'] = warn_only
            summary['repeats'] = len(records)
            batch_record['groups'][label] = summary
            log(f'    repeats bit identical: loss={summary["loss"]["bit_equal_all_equal"]} '
                f'fwd={summary["fusion_forward"]["bit_equal_all"]} '
                f'grad_fusion={summary["fusion_grad"]["bit_equal_all"]} '
                f'grad_synergy={summary["synergy_grad"]["bit_equal_all"]}')
            log(f'    max abs diff: fwd={summary["fusion_forward"]["max_abs_diff"]:.3e} '
                f'grad_fusion={summary["fusion_grad"]["max_abs_diff"]:.3e} '
                f'grad_synergy={summary["synergy_grad"]["max_abs_diff"]:.3e}')
            log(f'    view noise hashes identical across repeats: {summary["view_hashes_identical"]}')

        torch.set_rng_state(cpu_rng)
        if DEVICE.type == 'cuda':
            torch.cuda.set_rng_state_all(cuda_rng)
        model.load_state_dict(state, strict=True)
        torch.use_deterministic_algorithms(True, warn_only=True)
        batch_record['sdpa_operators'] = sdpa_operators(model, fixed, rna, indices, DEVICE)
        log(f'    sdpa operators: {json.dumps(batch_record["sdpa_operators"], ensure_ascii=False)}')

        a = batch_record['groups'].get('A_warn_only_true', {})
        b = batch_record['groups'].get('B_warn_only_false', {})
        if a.get('repeats') and b.get('repeats'):
            batch_record['cross_group'] = dict(
                loss_a=a['loss']['values'][0], loss_b=b['loss']['values'][0],
                loss_abs_diff=abs(a['loss']['values'][0] - b['loss']['values'][0]))

        results['batches'].append(batch_record)
        write_json(f'diagnostic_batch{batch_index + 1}.json', batch_record)

    write_json('diagnostic_summary.json', results)
    log('')
    log('diagnostic finished')


if __name__ == '__main__':
    main()
