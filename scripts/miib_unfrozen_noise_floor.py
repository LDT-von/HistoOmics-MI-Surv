"""Noise floor of the unfrozen-Fusion arm on BLCA fold 0.

The proposed next batch compares "frozen Fusion" against "only Fusion is
trainable".  For that comparison to mean anything, the *same* unfrozen
configuration run twice must land close together.

This script runs one complete unfrozen arm from the archived MIIB checkpoint:
fine-tune the whole Fusion block plus a zero-initialised linear discrete-hazard
head on the fit patients, then evaluate on the 77 development validation
patients.

Running it twice in two independent processes gives the noise floor that the
frozen-vs-unfrozen comparison has to exceed.
"""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cancer_parity import discrete_nll, discretize_labels
from cancer_parity_bag import BudgetedPatientBag
from comparison_batching import (patient_batches, reference_donor_count,
                                 reserve_reference_donors, validate_config)
from cancer_rna import transform_rna
from comparison_fold0 import (close, evaluate_logits, full_config, load_inputs,
                              save_predictions)
from comparison_miib_policy import FullQueryMIIB, load_patches


ARCHIVE_RUN = Path('/data1/decur_runs/ROUTED_FIVE_ARM_CURVES_FOLD0_20261130_154931_rtvT11')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


@torch.no_grad()
def encode_val(model, bags, rna, settings, device):
    model.eval()
    rows = []
    for i in range(len(bags)):
        patches = load_patches(bags, torch.tensor([i]), settings['patch_chunk_size'], device)
        with model.encoder_precision(device):
            rows.append(model.fused(patches, rna[i:i+1].to(device)).float().cpu())
    model.train()
    return torch.cat(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--attention', default='legacy', choices=('legacy', 'explicit_fp32'))
    parser.add_argument('--head-lr', type=float, default=5e-4)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be a new file')
    device = torch.device(args.device)

    plan = read_json(ARCHIVE_RUN / 'plan.json')
    settings = plan['settings']
    torch.manual_seed(settings['seed'])
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    cohort, reference, edges, report, input_hashes = load_inputs(
        plan['manifest'], plan['survival_reference'], plan['reference_run'])
    try:
        miib = torch.load(ARCHIVE_RUN / 'miib_full_query' / 'checkpoint_last.pt',
                          map_location='cpu', weights_only=True)
        minimum = validate_config(full_config(report['model_kwargs']), 'feature_noise',
                                  settings['patient_batch_size'], settings['patch_chunk_size'])
        fit, (_, _) = reserve_reference_donors(cohort['train'], reference_donor_count(plan),
                                              minimum, settings['seed'])
        fit_ids = set(fit['ids'])
        fit_rows = [i for i, p in enumerate(cohort['train']['ids']) if p in fit_ids]
        scaler = {key: miib[key] for key in ('rna_mean', 'rna_scale', 'rna_mask')}
        scaler['rna_preprocessing'] = miib.get('rna_preprocessing', {'policy': 'none'})
        rna = transform_rna(fit['rna'], scaler)
        val_rna = transform_rna(cohort['val']['rna'], scaler)
        train_bags = [BudgetedPatientBag(bag, settings['num_patches'], 'eval', settings['seed'])
                      for bag in fit['bags']]
        val_bags = [BudgetedPatientBag(bag, settings['num_patches'], 'eval', settings['seed'])
                    for bag in cohort['val']['bags']]
        print(json.dumps({'stage': 'bags ready', 'train': len(train_bags),
                          'val': len(val_bags)}), flush=True)

        model = FullQueryMIIB(**{'attention_policy': args.attention,
                                 **miib['model_kwargs']}).to(device)
        model.load_state_dict(miib['model_state'], strict=True)
        model.train()
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        head = nn.Linear(model.width, settings['n_bins']).to(device)
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        encoder_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            [{'params': encoder_params, 'lr': args.lr},
             {'params': list(head.parameters()), 'lr': args.head_lr}],
            weight_decay=settings['weight_decay'])

        labels = {split: torch.from_numpy(discretize_labels(t, edges))
                  for split, (t, _) in reference.items()}
        y = labels['train'][torch.tensor(fit_rows)]
        c = torch.as_tensor(1 - reference['train'][1])[torch.tensor(fit_rows)]

        generator = torch.Generator().manual_seed(settings['seed'])
        schedules = [patient_batches(torch.randperm(len(fit_rows), generator=generator),
                                     settings['patient_batch_size'], minimum)
                     for _ in range(args.epochs)]
        steps = 0
        for schedule in schedules:
            for indices in schedule:
                optimizer.zero_grad(set_to_none=True)
                rows = []
                for i in indices.tolist():
                    loaded = load_patches([train_bags[i]], torch.tensor([0]),
                                          settings['patch_chunk_size'], device)
                    rows.append(loaded[0])
                rna_rows = rna[indices].to(device)
                with model.encoder_precision(device):
                    cls = model.fused(rows, rna_rows)
                logits = head(cls.float())
                loss = discrete_nll(logits, y[indices], c[indices], settings['alpha_surv'])
                if not torch.isfinite(loss):
                    raise FloatingPointError('Unfrozen training produced a nonfinite loss')
                loss.backward()
                optimizer.step()
                steps += 1
        print(json.dumps({'stage': 'training done', 'steps': steps}), flush=True)

        val_cls = encode_val(model, val_bags, val_rna, settings, device)
        with torch.no_grad():
            logits = head(val_cls.to(device)).cpu()
        metrics, survival = evaluate_logits(logits, labels['val'], reference, edges)
        result = {'attention': args.attention, 'epochs': args.epochs, 'steps': steps,
                  'encoder_lr': args.lr, 'head_lr': args.head_lr,
                  'val_c_index': metrics['c_index'],
                  'val_validation_nll': metrics['validation_nll'],
                  'val_c_index_ipcw': metrics['c_index_ipcw'],
                  'val_ibs': metrics['ibs'], 'val_iauc': metrics['iauc']}
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        save_predictions(args.out.with_suffix('.predictions.csv'), cohort['val']['ids'], survival)
        print(json.dumps(result), flush=True)
    finally:
        close(cohort)


if __name__ == '__main__':
    main()
