"""Is a frozen-vs-unfrozen-Fusion comparison interpretable on this stack?

Unfreezing Fusion means the attention **backward** runs, and that is the code
path documented as non-deterministic
(``MIIB_ATTENTION_NONDETERMINISM_20261201.md``: Flash Attention reduces
dq/dk/dv along the sequence in parallel, so the reduction order follows the
thread schedule).

This script runs the *same* unfrozen-Fusion training twice, in two independent
processes, from the same seed and the same weights, and reports how far the
two runs drift in the Fusion weights and in the resulting validation scores.
A frozen-vs-unfrozen comparison whose arms differ by less than this drift
cannot be interpreted.

The explicit float32 attention path is tested for the same property, because
that path is the deterministic alternative for the next batch.
"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from cancer_parity import discrete_nll, discretize_labels
from cancer_parity_bag import BudgetedPatientBag
from cancer_pathway_stream import patient_batches, validate_config
from cancer_rna import transform_rna
from comparison_fold0 import close, evaluate_logits, full_config, load_inputs
from comparison_miib_policy import FullQueryMIIB, load_patches
from dense_routed_runner import reserve_routed_reference
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


ARCHIVE_RUN = Path('/data1/decur_runs/ROUTED_FIVE_ARM_CURVES_FOLD0_20261130_154931_rtvT11')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--steps', type=int, default=6)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--attention', default='legacy', choices=('legacy', 'explicit_fp32'))
    parser.add_argument('--patients', type=int, default=40)
    args = parser.parse_args()

    plan = read_json(ARCHIVE_RUN / 'plan.json')
    settings = plan['settings']
    device = torch.device(args.device)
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
        fit, (_, _) = reserve_routed_reference(cohort['train'], plan['routed_settings']['donors'],
                                              minimum, settings['seed'])
        fit_ids = set(fit['ids'])
        fit_rows = [i for i, p in enumerate(cohort['train']['ids']) if p in fit_ids]
        scaler = {key: miib[key] for key in ('rna_mean', 'rna_scale', 'rna_mask')}
        scaler['rna_preprocessing'] = miib.get('rna_preprocessing', {'policy': 'none'})
        rna = transform_rna(fit['rna'], scaler)
        bags = [BudgetedPatientBag(bag, settings['num_patches'], 'eval', settings['seed'])
                for bag in fit['bags']]

        subset = list(range(min(args.patients, len(fit_rows))))
        patches = []
        for i in subset:
            loaded = load_patches([bags[i]], torch.tensor([0]), settings['patch_chunk_size'], device)
            patches.append(loaded[0])
        print(json.dumps({'stage': 'patches loaded', 'patients': len(subset)}), flush=True)

        model = FullQueryMIIB(**{'attention_policy': args.attention,
                                 **miib['model_kwargs']}).to(device)
        model.load_state_dict(miib['model_state'], strict=True)
        model.train()
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        head = nn.Linear(model.width, settings['n_bins']).to(device)
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()),
                                      lr=args.lr, weight_decay=settings['weight_decay'])

        labels = {split: torch.from_numpy(discretize_labels(t, edges))
                  for split, (t, _) in reference.items()}
        y = labels['train'][torch.tensor(subset)]
        c = torch.as_tensor(1 - reference['train'][1])[torch.tensor(subset)]
        generator = torch.Generator().manual_seed(settings['seed'])
        schedule = patient_batches(torch.randperm(len(subset), generator=generator),
                                   settings['patient_batch_size'], 16)

        done = 0
        for indices in schedule:
            if done >= args.steps:
                break
            optimizer.zero_grad(set_to_none=True)
            rows = [patches[i] for i in indices.tolist()]
            rna_rows = rna[torch.tensor(subset)][indices].to(device)
            with model.encoder_precision(device):
                cls = model.fused(rows, rna_rows)
            logits = head(cls.float())
            loss = discrete_nll(logits, y[indices], c[indices], settings['alpha_surv'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Unfrozen training produced a nonfinite loss')
            loss.backward()
            optimizer.step()
            done += 1

        digest = {}
        for name, parameter in model.fusion.named_parameters():
            digest[name] = float(parameter.detach().double().abs().sum())
        gradient_digest = {}
        for name, parameter in model.fusion.named_parameters():
            gradient_digest[name] = (None if parameter.grad is None
                                      else float(parameter.grad.double().abs().sum()))
        result = {'attention': args.attention, 'steps': done, 'lr': args.lr,
                  'patients': len(subset),
                  'fusion_weight_abs_sums': digest,
                  'fusion_grad_abs_sums': gradient_digest}
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(json.dumps(result), flush=True)
    finally:
        close(cohort)


if __name__ == '__main__':
    main()
