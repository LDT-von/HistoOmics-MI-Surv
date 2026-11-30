"""Paired, CPU-only generated-data study of the routed Dense survival model."""

import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
from statistics import mean
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dense_routed_baseline import ROUTED_LOSS_WEIGHTS, RoutedBaseline, baseline_objective
from dense_routed_synergy import RoutedSynergy, fit_routed_head
from scripts.check_dense_transformer_ablation import (
    BATCH, CHUNK, DONORS, GENE_GROUPS, PATCHES, SCENARIOS, SEEDS, TEST, TRAIN,
    cohort, metrics, nll,
)


# Locked before evaluation. Auxiliary leave-one-out uses the same generated
# holdout as the trigger, so its results are exploratory.
EPOCHS = 5
LR, DECAY, BETA = .003, .0005, .2
HIDDEN, WIDTH, BINS = 16, 8, 3
WEIGHTS = (.05, .005, .0005)
STUDENT_ARMS = {'s_nll': (0., 0., 0.), 's_miib': WEIGHTS}
LEAVE_ONE_OUT = {f'without_{name}': tuple(0. if i == j else w for i, w in enumerate(WEIGHTS))
                 for j, name in enumerate(('alignment', 'hsic', 'entropy'))}


def state_digest(model):
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    return hashlib.sha256(stream.getvalue()).hexdigest()


def source_hashes():
    paths = ('dense_routed_baseline.py', 'dense_routed_synergy.py', 'dense_transformer.py',
             'dense_adaptive_three_features.py', 'dense_adaptive_three_training.py', 'dense_pairing.py',
             'dense_three_training.py', 'cancer_parity.py', 'scripts/check_dense_routed_synergy.py',
             'scripts/check_dense_transformer_ablation.py', 'scripts/check_interaction_candidate_synthetic.py')
    return {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths}


def tensor_digest(*tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


def batches(n, epoch, seed):
    generator = torch.Generator().manual_seed(seed * 100 + epoch)
    return torch.randperm(n, generator=generator).split(BATCH)


def encode_dataset(model, data, offset, view_seed):
    keys = ('baseline', 'path', 'rna', 'global_common_mask', 'dense_common_mask')
    parts = {key: [] for key in keys}
    with torch.no_grad():
        for start in range(offset, len(data['bags']), BATCH):
            rows = slice(start, start + BATCH)
            output = model(data['bags'][rows], data['rna'][rows], CHUNK, view_seed=view_seed)
            for key in keys:
                parts[key].append(output[key].detach())
    return {**{key: torch.cat(value) for key, value in parts.items()},
            **{key: data[key][offset:] for key in ('label', 'censorship')}}


def mask_summary(encoded):
    summary = {}
    for key in ('global_common_mask', 'dense_common_mask'):
        counts = encoded[key].detach().long().sum(-1).flatten()
        summary[key] = {
            'units': counts.numel(), 'fraction_with_common': counts.gt(0).float().mean().item(),
            'mean_common_coordinates': counts.float().mean().item(),
            'common_count_histogram': torch.bincount(counts, minlength=WIDTH + 1).tolist(),
        }
    return summary


def flatten_numeric(stats, prefix=''):
    for key, value in stats.items():
        name = prefix + key
        if isinstance(value, dict):
            yield from flatten_numeric(value, name + '.')
        elif isinstance(value, (int, float)):
            yield name, float(value)


def train_baseline(train, seed, adaptive):
    torch.manual_seed(seed)
    model = RoutedBaseline(train['bags'][0].feature_dim, train['rna'].shape[1], GENE_GROUPS,
                           bins=BINS, hidden=HIDDEN, local_dim=WIDTH, local_common=WIDTH // 2,
                           adaptive_partition=adaptive, pairing_reference_size=DONORS)
    model.set_reference(train['rna'][:DONORS], [bag.patient_id for bag in train['bags'][:DONORS]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
    epochs = []
    for epoch in range(1, EPOCHS + 1):
        stats_by_batch = []
        for rows in batches(TRAIN, epoch, seed):
            rows = rows + DONORS
            batch = {key: train[key][rows] for key in ('label', 'censorship', 'rna')}
            batch['bags'] = [train['bags'][i] for i in rows.tolist()]
            optimizer.zero_grad(set_to_none=True)
            loss, stats = baseline_objective(model, batch, CHUNK, seed * 1000 + epoch, nll)
            loss.backward()
            if not torch.isfinite(loss) or any(
                    p.grad is not None and not p.grad.isfinite().all() for p in model.parameters()):
                raise FloatingPointError('Non-finite R/U loss or gradient')
            optimizer.step()
            stats_by_batch.append(dict(flatten_numeric(stats)))
        epochs.append({key: mean(batch_stats[key] for batch_stats in stats_by_batch)
                       for key in stats_by_batch[0]})
    model.eval().requires_grad_(False)
    return model, epochs


def train_head(head, encoded, seed, stage, *, weights=WEIGHTS, teacher=None):
    def batches_for_epoch(epoch):
        for rows in batches(len(encoded['baseline']), epoch, seed):
            yield {key: encoded[key][rows] for key in ('baseline', 'path', 'rna', 'label', 'censorship')}
    return fit_routed_head(head, batches_for_epoch, epochs=EPOCHS, lr=LR, survival_loss=nll,
                           stage=stage, teacher=teacher, weights=weights, weight_decay=DECAY)


@torch.no_grad()
def score(head, encoded, *, mismatch=False):
    path, rna = encoded['path'][:, 0], encoded['rna'][:, 0]
    if mismatch:
        rna = rna.roll(1, dims=0)
    logits = head.logits(encoded['baseline'], path, rna)
    return metrics(logits, encoded)


def gain(reference, candidate):
    return {'nll_reduction': reference['nll'] - candidate['nll'],
            'c_index_gain': candidate['c_index'] - reference['c_index']}


def fit_arm(context, weights):
    train, holdout = context['train'], context['holdout']
    head = copy.deepcopy(context['initial'])
    history = train_head(head, train, context['seed'], 'student',
                         weights=weights, teacher=context['teacher'] if any(weights) else None)
    head.eval()
    matched = score(head, holdout)
    mismatch = score(head, holdout, mismatch=True)
    return {'training': score(head, train), 'holdout': matched, 's_only_rna_mismatch': mismatch,
            'benefit_of_correct_rna_pair': gain(mismatch, matched),
            'gain_over_frozen_ru': gain(metrics(holdout['baseline'], holdout), matched),
            'stage_history': history}


def run_case(scenario, seed, adaptive):
    source = cohort(scenario, TRAIN + DONORS, seed, 'train')
    target = cohort(scenario, TEST, seed + 10000, 'holdout')
    fit_rna = source['rna'][DONORS:]
    center, scale = fit_rna.mean(0), fit_rna.std(0, unbiased=False).clamp_min(1e-6)
    for data in (source, target):
        data['rna'] = (data['rna'] - center) / scale
    model, history = train_baseline(source, seed, adaptive)
    baseline_hash = state_digest(model)
    train = encode_dataset(model, source, DONORS, view_seed=seed * 1000 + 900)
    holdout = encode_dataset(model, target, 0, view_seed=None)

    torch.manual_seed(seed + 1100)
    teacher = RoutedSynergy(HIDDEN, BINS, beta=BETA)
    teacher.initialize_from_fusion(model.fusion)
    teacher_history = train_head(teacher, train, seed, 'teacher')
    teacher.eval().requires_grad_(False)
    teacher_hash = state_digest(teacher)
    torch.manual_seed(seed + 2100)
    initial = RoutedSynergy(HIDDEN, BINS, beta=BETA)
    context = {'train': train, 'holdout': holdout, 'initial': initial, 'teacher': teacher, 'seed': seed}
    arms = {name: fit_arm(context, w) for name, w in STUDENT_ARMS.items()}
    teacher_score = score(teacher, holdout)
    ru_score = metrics(holdout['baseline'], holdout)
    with torch.no_grad():
        teacher_f = teacher(holdout['path'][:, 0], holdout['rna'][:, 0])
    if state_digest(model) != baseline_hash or state_digest(teacher) != teacher_hash:
        raise AssertionError('Stage 2 mutated the frozen R/U or teacher')
    case = {
        'scenario': scenario, 'seed': seed, 'routing': 'adaptive' if adaptive else 'fixed',
        'baseline_sha256': baseline_hash, 'teacher_sha256': teacher_hash,
        'identical_student_initial_state_sha256': state_digest(initial),
        'student_epoch_orders_sha256': tensor_digest(
            *[torch.cat(batches(TRAIN, e, seed)) for e in range(1, EPOCHS + 1)]),
        'fixed_training_views_sha256': tensor_digest(train['baseline'], train['path'], train['rna']),
        'frozen_holdout_offset_sha256': tensor_digest(holdout['baseline']),
        'preprocessing_sha256': tensor_digest(center, scale), 'bins': BINS,
        'ru': {'training': metrics(train['baseline'], train), 'holdout': ru_score,
               'stage_history_mean_per_batch': history,
               'training_masks': mask_summary(train), 'holdout_masks': mask_summary(holdout)},
        'teacher': {'training': score(teacher, train), 'holdout': teacher_score,
                    'gain_over_frozen_ru': gain(ru_score, teacher_score),
                    'holdout_f_mean_coordinate_variance': teacher_f.var(0, unbiased=False).mean().item(),
                    'stage_history': teacher_history},
        **arms,
        'miib_gain_over_s_nll': gain(arms['s_nll']['holdout'], arms['s_miib']['holdout']),
    }
    return case, context


def means(cases, name):
    group = [case[name]['holdout'] for case in cases]
    return {metric: mean(row[metric] for row in group) for metric in ('nll', 'c_index')}


def run():
    frozen_source = source_hashes()
    cases, grouped, exploratory = [], [], []
    start = time.monotonic()
    for scenario, adaptive in [*((scenario, True) for scenario in SCENARIOS), ('xor', False)]:
        contexts, rows = [], []
        for seed in SEEDS:
            case, ctx = run_case(scenario, seed, adaptive)
            cases.append(case)
            contexts.append(ctx)
            rows.append(case)
            print(f'{scenario} {case["routing"]} seed={seed} finished ({time.monotonic()-start:.1f}s)',
                  flush=True)
        scores = {name: means(rows, name) for name in ('ru', 's_nll', 's_miib', 'teacher')}
        summary = {'scenario': scenario, 'routing': rows[0]['routing'], **scores,
                   's_gain_over_ru': gain(scores['ru'], scores['s_nll']),
                   'miib_gain_over_s_nll': gain(scores['s_nll'], scores['s_miib'])}
        grouped.append(summary)
        if adaptive and summary['miib_gain_over_s_nll']['nll_reduction'] > 0:
            for case, context in zip(rows, contexts):
                for name, weights in LEAVE_ONE_OUT.items():
                    result = fit_arm(context, weights)
                    exploratory.append({'scenario': scenario, 'seed': case['seed'], 'arm': name,
                                        'full_vs_omitted': gain(result['holdout'], case['s_miib']['holdout']),
                                        **result})
                if state_digest(context['teacher']) != case['teacher_sha256']:
                    raise AssertionError('Exploratory ablation mutated the teacher')
    if frozen_source != source_hashes():
        raise RuntimeError('An experiment source changed during the study')
    return {'scope': 'CPU synthetic D4 image and RNA pairs with generated censored outcomes',
            'protocol': {'seeds': SEEDS, 'scenarios': SCENARIOS, 'fixed_split_control': 'xor, all seeds',
                         'fit': TRAIN, 'reserved_training_donors': DONORS, 'independent_holdout': TEST,
                         'patches': PATCHES, 'pathway_gene_indices': GENE_GROUPS, 'bins': BINS,
                         'time_axis': 'generator-defined integer bins 0, 1, 2; no learned bin edges',
                         'c_index_time': 'observed generator bin; identical to previous synthetic protocol',
                         'nll_survival_alpha': 0., 'seed_of_holdout': 'seed+10000', 'batch': BATCH,
                         'rna_standardization': 'population mean/std of the 96 fit rows only',
                         'hidden': HIDDEN, 'projection_width': WIDTH, 'fixed_common': WIDTH // 2,
                         'beta': BETA, 'epochs_each_ru_teacher_student': EPOCHS, 'learning_rate': LR,
                         'optimizer': 'AdamW', 'weight_decay': DECAY, 'cpu_threads': torch.get_num_threads(),
                         'student_weights_alignment_hsic_entropy': STUDENT_ARMS,
                         'baseline_correlation_weights': ROUTED_LOSS_WEIGHTS,
                         'stage_one_views': 'cached distinct image D4 and seeded RNA A/B per patient and epoch',
                         'stage_two_views': 'same frozen A/B tensors for both teacher and all students; one pair per patient',
                         'checkpoint_selection': 'fixed final epoch in each stage, same offset and head init across student arms',
                         'mismatch': 'roll only the holdout S RNA token rows by one, fixed patient R/U offset',
                         'conditional_leave_one_out': 'adaptive scenarios with positive three-seed mean holdout NLL reduction from MIIB; same holdout, exploratory',
                         'leave_one_out_weights': LEAVE_ONE_OUT},
            'source_sha256': frozen_source,
            'cases': cases, 'means': grouped, 'exploratory_leave_one_out': exploratory}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose an unused output path')
    torch.set_num_threads(1)
    receipt = run()
    encoded = json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    with args.out.open('x', encoding='utf-8') as out:
        out.write(encoded)


if __name__ == '__main__':
    main()
