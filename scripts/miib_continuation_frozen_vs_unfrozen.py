"""Frozen vs only-Fusion-trainable continuation on BLCA fold 0.

Both arms start from the **same** archived MIIB checkpoint (SHA-256 prefix
``cafaa2a1``) and the **same** D-group survival-head start (the zero-initialised
linear head that the frozen read-out already uses).  They share the patient
split, the DSS labels, the training-fold bin edges, the pathology patch rows,
the batch order, the loss, the learning-rate rule and the number of continuation
steps.  The **only** difference is whether the Fusion block can update.

The attention backend is a flag.  ``legacy`` reproduces the archived execution
protocol (``nn.MultiheadAttention`` + BF16 autocast, which dispatches Flash
Attention and is non-deterministic in the backward).  ``explicit_fp32`` is the
deterministic alternative: the attention is written out in float32 and only the
CLS query row is computed.

Because an unfrozen arm runs the attention backward, the arm's own run-to-run
spread is the noise floor the comparison has to exceed.  ``--repeats`` runs the
whole pair that many times so the spread can be reported next to the effect.
"""
import argparse
import json
import os
from pathlib import Path

import torch
from torch import nn

from cancer_parity import DISCRETE_NLL_VERSION, discrete_nll, discretize_labels
from cancer_parity_bag import BudgetedPatientBag
from cancer_pathway_stream import patient_batches, validate_config
from cancer_rna import transform_rna
from comparison_fold0 import (close, digest, evaluate_logits, full_config, load_inputs,
                              save_predictions, write_new)
from comparison_miib_policy import FullQueryMIIB, load_patches
from dense_routed_runner import reserve_routed_reference
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


ARCHIVE_RUN = Path('/data1/decur_runs/ROUTED_FIVE_ARM_CURVES_FOLD0_20261130_154931_rtvT11')
MIIB_CHECKPOINT = 'miib_full_query/checkpoint_last.pt'
ARMS = ('frozen', 'unfrozen_fusion')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def build_cohort(plan, cohort, report, minimum):
    settings = plan['settings']
    seed = settings['seed']
    fit, (_, donor_ids) = reserve_routed_reference(cohort['train'], plan['routed_settings']['donors'],
                                                   minimum, seed)
    fit_ids = set(fit['ids'])
    fit_rows = [i for i, p in enumerate(cohort['train']['ids']) if p in fit_ids]
    train_bags = [BudgetedPatientBag(bag, settings['num_patches'], 'eval', seed)
                  for bag in fit['bags']]
    val_bags = [BudgetedPatientBag(bag, settings['num_patches'], 'eval', seed)
                for bag in cohort['val']['bags']]
    generator = torch.Generator().manual_seed(seed)
    schedules = [patient_batches(torch.randperm(len(fit_rows), generator=generator),
                                 settings['patient_batch_size'], minimum)
                 for _ in range(plan['settings']['epochs'] + 60)]
    return fit, fit_rows, train_bags, val_bags, schedules


@torch.no_grad()
def encode_val(model, bags, rna, settings, device):
    was_training = model.training
    model.eval()
    rows = []
    for i in range(len(bags)):
        patches = load_patches(bags, torch.tensor([i]), settings['patch_chunk_size'], device)
        with model.encoder_precision(device):
            rows.append(model.fused(patches, rna[i:i+1].to(device)).float().cpu())
    if was_training:
        model.train()
    return torch.cat(rows)


def build_model(miib, attention, device):
    model = FullQueryMIIB(**{'attention_policy': attention, **miib['model_kwargs']}).to(device)
    model.load_state_dict(miib['model_state'], strict=True)
    return model


def run_arm(arm, miib, attention, fit, fit_rows, train_bags, val_bags, schedules, rna, val_rna,
            labels, reference, edges, plan, device, *, epochs, encoder_lr, head_lr, evaluate_each):
    """Run one continuation arm and return its per-epoch validation curve."""
    settings = plan['settings']
    model = build_model(miib, attention, device)
    head = nn.Linear(model.width, settings['n_bins']).to(device)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)

    if arm == 'frozen':
        model.eval().requires_grad_(False)
        trainable = list(head.parameters())
    elif arm == 'unfrozen_fusion':
        model.train()
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        trainable = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    else:
        raise ValueError(f'Unknown arm: {arm}')

    optimizer = torch.optim.AdamW(
        [{'params': trainable, 'lr': head_lr if arm == 'frozen' else encoder_lr}], lr=head_lr,
        weight_decay=settings['weight_decay'])
    if arm == 'unfrozen_fusion':
        # The head keeps the archived learning rate; the encoder gets the smaller one.
        optimizer = torch.optim.AdamW(
            [{'params': [p for p in model.parameters() if p.requires_grad], 'lr': encoder_lr},
             {'params': list(head.parameters()), 'lr': head_lr}],
            weight_decay=settings['weight_decay'])

    y = labels['train'][torch.tensor(fit_rows)]
    c = torch.as_tensor(1 - reference['train'][1])[torch.tensor(fit_rows)]
    curve = []
    steps = 0
    for epoch, schedule in enumerate(schedules[:epochs], 1):
        for indices in schedule:
            optimizer.zero_grad(set_to_none=True)
            rows = []
            for i in indices.tolist():
                loaded = load_patches([train_bags[i]], torch.tensor([0]),
                                      settings['patch_chunk_size'], device)
                rows.append(loaded[0])
            rna_rows = rna[indices].to(device)
            if arm == 'frozen':
                with torch.no_grad():
                    with model.encoder_precision(device):
                        cls = model.fused(rows, rna_rows)
                logits = head(cls.float())
            else:
                with model.encoder_precision(device):
                    cls = model.fused(rows, rna_rows)
                logits = head(cls.float())
            loss = discrete_nll(logits, y[indices], c[indices], settings['alpha_surv'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Continuation training produced a nonfinite loss')
            loss.backward()
            optimizer.step()
            steps += 1
        if evaluate_each or epoch == epochs:
            val_cls = encode_val(model, val_bags, val_rna, plan['settings'], device)
            with torch.no_grad():
                logits = head(val_cls.to(device)).cpu()
            metrics, survival = evaluate_logits(logits, labels['val'], reference, edges)
            curve.append({'epoch': epoch, 'Harrell_C': metrics['c_index'],
                          'NLL': metrics['validation_nll']})
            print(json.dumps({'arm': arm, 'epoch': epoch, 'Harrell_C': metrics['c_index'],
                              'NLL': metrics['validation_nll']}), flush=True)
    return model, head, curve, survival, steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--encoder-lr', type=float, default=5e-5)
    parser.add_argument('--head-lr', type=float, default=5e-4)
    parser.add_argument('--attention', default='explicit_fp32',
                        choices=('legacy', 'explicit_fp32'))
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--evaluate-each-epoch', action='store_true')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be a new directory')
    args.out.mkdir(parents=True)

    plan = read_json(ARCHIVE_RUN / 'plan.json')
    settings = plan['settings']
    device = torch.device(args.device)
    if device.type == 'cuda':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.manual_seed(settings['seed'])
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    cohort, reference, edges, report, input_hashes = load_inputs(
        plan['manifest'], plan['survival_reference'], plan['reference_run'])
    try:
        miib = torch.load(ARCHIVE_RUN / MIIB_CHECKPOINT, map_location='cpu', weights_only=True)
        minimum = validate_config(full_config(report['model_kwargs']), 'feature_noise',
                                  settings['patient_batch_size'], settings['patch_chunk_size'])
        fit, fit_rows, train_bags, val_bags, schedules = build_cohort(plan, cohort, report, minimum)
        scaler = {key: miib[key] for key in ('rna_mean', 'rna_scale', 'rna_mask')}
        scaler['rna_preprocessing'] = miib.get('rna_preprocessing', {'policy': 'none'})
        rna = transform_rna(fit['rna'], scaler)
        val_rna = transform_rna(cohort['val']['rna'], scaler)
        labels = {split: torch.from_numpy(discretize_labels(t, edges))
                  for split, (t, _) in reference.items()}
        print(json.dumps({'stage': 'ready', 'train': len(fit_rows), 'val': len(val_bags)}),
              flush=True)

        repeats = []
        for repeat in range(args.repeats):
            record = {'repeat': repeat}
            for arm in ARMS:
                torch.manual_seed(settings['seed'])
                model, head, curve, survival, steps = run_arm(
                    arm, miib, args.attention, fit, fit_rows, train_bags, val_bags, schedules,
                    rna, val_rna, labels, reference, edges, plan, device, epochs=args.epochs,
                    encoder_lr=args.encoder_lr, head_lr=args.head_lr,
                    evaluate_each=args.evaluate_each_epoch)
                record[arm] = {'final': curve[-1], 'curve': curve, 'steps': steps}
                out = args.out / f'repeat{repeat}' / arm
                out.mkdir(parents=True, exist_ok=True)
                torch.save(dict(arm=arm, repeat=repeat, attention=args.attention,
                                epochs=args.epochs, encoder_lr=args.encoder_lr,
                                head_lr=args.head_lr,
                                miib_sha256=digest(ARCHIVE_RUN / MIIB_CHECKPOINT),
                                probe_state={k: v.detach().cpu()
                                             for k, v in head.state_dict().items()}),
                           out / 'checkpoint_last.pt')
                save_predictions(out / 'val_predictions_last.csv', cohort['val']['ids'], survival)
                write_new(out / 'report.json', dict(
                    arm=arm, repeat=repeat, attention=args.attention,
                    supervised_epochs=args.epochs, optimizer_steps=steps,
                    encoder_lr=args.encoder_lr, head_lr=args.head_lr,
                    train_fit_patients=len(fit_rows), validation_patients=len(val_bags),
                    patientwise_discrete_nll_version=DISCRETE_NLL_VERSION,
                    endpoint=settings['endpoint'], time_unit=settings['time_unit'],
                    evaluation='BLCA fold 0 development validation fold; outer test never read',
                    rna_standardization='upstream whole-cohort z-score (rna_scale_policy=none)',
                    results=curve))
            record['delta_c_index'] = (record['frozen']['final']['Harrell_C']
                                       - record['unfrozen_fusion']['final']['Harrell_C'])
            record['delta_nll'] = (record['frozen']['final']['NLL']
                                   - record['unfrozen_fusion']['final']['NLL'])
            repeats.append(record)
            print(json.dumps({'repeat': repeat, 'delta_c_index': record['delta_c_index'],
                              'delta_nll': record['delta_nll']}), flush=True)

        frozen_c = [r['frozen']['final']['Harrell_C'] for r in repeats]
        unfrozen_c = [r['unfrozen_fusion']['final']['Harrell_C'] for r in repeats]
        summary = dict(
            attention=args.attention, supervised_epochs=args.epochs,
            encoder_lr=args.encoder_lr, head_lr=args.head_lr, repeats=args.repeats,
            source_run=str(ARCHIVE_RUN),
            miib_sha256=digest(ARCHIVE_RUN / MIIB_CHECKPOINT),
            device=str(device),
            protocol=plan['protocol'],
            endpoint=settings['endpoint'], time_unit=settings['time_unit'],
            loss_version=DISCRETE_NLL_VERSION,
            arm_frozen_c_index=frozen_c, arm_unfrozen_c_index=unfrozen_c,
            frozen_c_index_mean=float(sum(frozen_c) / len(frozen_c)),
            unfrozen_c_index_mean=float(sum(unfrozen_c) / len(unfrozen_c)),
            frozen_c_index_spread=(max(frozen_c) - min(frozen_c)) if len(frozen_c) > 1 else 0.0,
            unfrozen_c_index_spread=(max(unfrozen_c) - min(unfrozen_c)) if len(unfrozen_c) > 1 else 0.0,
            delta_c_index_per_repeat=[r['delta_c_index'] for r in repeats],
            repeats_detail=repeats,
        )
        write_new(args.out / 'summary.json', summary)
        print(json.dumps({k: summary[k] for k in
                          ('frozen_c_index_mean', 'unfrozen_c_index_mean',
                           'frozen_c_index_spread', 'unfrozen_c_index_spread',
                           'delta_c_index_per_repeat')}), flush=True)
    finally:
        close(cohort)


if __name__ == '__main__':
    main()
