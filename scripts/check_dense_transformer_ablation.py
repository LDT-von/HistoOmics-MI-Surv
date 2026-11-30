"""Train matched Dense Transformer ablations with synthetic D4 image pairs."""

import argparse
import json
from pathlib import Path
from statistics import mean
import sys
import time

import torch
from sksurv.metrics import concordance_index_censored

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cancer_parity import discrete_nll, discrete_survival, dct_risk
from cancer_pathway_stream import PathwayConfig
from dense_three_training import (FrozenHazardReadout, collect_three_branch_reference,
                                  configure_three_branch_stage, fit_three_branch_projection,
                                  refit_three_branch_additive)
from dense_transformer import DenseTransformerSurvival, dense_transformer_objective
from scripts.check_interaction_candidate_synthetic import generate
from uni_views.core import view_codes


SCENARIOS = ('xor', 'shared_plus_xor', 'continuous_redundancy', 'null')
SEEDS = (241, 251, 263)
TRAIN, TEST, DONORS, PATCHES = 96, 192, 8, 12
BATCH, CHUNK, EPOCHS, READOUT_STEPS = 16, 16, 6, 6
GENE_GROUPS = [[0, 1], [0, 2], [1, 3], [4, 5]]
ARMS = {
    'full': (True, True, .05, 1.),
    'no_dense_decorrelation': (True, True, .05, 0.),
    'no_miib': (True, True, 0., 1.),
    'fixed_partition': (True, False, .05, 1.),
    'tokenwise_attention': (False, True, .05, 1.),
    'no_two_view_ssl': (True, True, 0., 0.),
    'duplicate_pathology_view': (True, True, .05, 1.),
}


class ImageBag:
    view_source = 'cached_uni'
    distinct_d4_views = True
    padding = 0

    def __init__(self, identity, image_rows, seed):
        self.patient_id = identity
        views = {'features_reference': image_rows, 'features_a': [], 'features_b': []}
        for index, image in enumerate(image_rows):
            a, b = view_codes(seed, identity, index, distinct_views=True)
            for code, name in zip((a, b), ('features_a', 'features_b')):
                reflected = image.flip((-1,)) if code >= 4 else image
                views[name].append(reflected.rot90(code % 4, dims=(-2, -1)))
            if a == b or torch.equal(views['features_a'][-1], views['features_b'][-1]):
                raise AssertionError('Expected distinct transformations of this asymmetric synthetic patch')
        # A deterministic image encoder keeps global color and a spatial grid.
        self.features = {}
        for name, images in views.items():
            images = images if isinstance(images, torch.Tensor) else torch.stack(images)
            self.features[name] = torch.cat((images.mean(dim=(-1, -2)), images.flatten(1)), dim=-1)
        self.n_patches, self.feature_dim = self.features['features_reference'].shape

    def blocks(self, size):
        for start in range(0, self.n_patches, size):
            yield self.patient_id, start, min(start + size, self.n_patches)

    def read_block(self, block, names):
        return tuple(self.features[name][block[1]:block[2]] for name in names)


def cohort(scenario, size, seed, split):
    rows = generate(scenario, size, seed)
    generator = torch.Generator().manual_seed(seed + 100_000)
    images = .35 * torch.randn(size, PATCHES, 3, 4, 4, generator=generator)
    images -= images.mean(dim=(-1, -2), keepdim=True)
    morphology = rows['path'].mean(1)
    images[:, :, :2] += morphology[:, None, :, None, None]
    rna = torch.randn(size, 6, generator=generator)
    rna[:, :2] = rows['rna'].mean(1)
    bags = [ImageBag(f'{split}:{i}', image_rows, seed) for i, image_rows in enumerate(images)]
    return {**rows, 'bags': bags, 'rna': rna}


def nll(logits, data):
    return discrete_nll(logits, data['label'], data['censorship'], alpha=0.)


def metrics(logits, data):
    survival = discrete_survival(logits)
    c_index = concordance_index_censored((data['censorship'] == 0).numpy(),
                                         data['label'].numpy(), dct_risk(survival.numpy()))[0]
    return {'nll': float(nll(logits, data)), 'c_index': float(c_index)}


def duplicate_augmented_pathology(_module, _inputs, encoded):
    """Give both losses the same encoded image view, keeping the RNA views intact."""
    if len(encoded) == 3:
        return encoded.index_select(0, torch.tensor([0, 1, 1], device=encoded.device))
    return encoded


@torch.no_grad()
def reference_views(model, test, *, view_seed=None):
    groups = [model.extract_view(test['bags'][i:i+BATCH], test['rna'][i:i+BATCH], CHUNK,
                                 view_seed=view_seed, include_fused=False)[0]
              for i in range(0, len(test['bags']), BATCH)]
    return {name: torch.cat([group[name] for group in groups]) for name in groups[0]}


def routing_funnel(views):
    has_reference = (views['pairing_reference_count'] > 0)[:, None].expand_as(views['pairing_gate'])
    positive_gate = views['pairing_gate'] > 0
    allocated = views['common_count'] > 0
    return {'entries': positive_gate.numel(), 'without_reference': int((~has_reference).sum()),
            'with_reference_gate_closed': int((has_reference & ~positive_gate).sum()),
            'positive_gate': int(positive_gate.sum()),
            'positive_gate_no_common': int((positive_gate & ~allocated).sum()),
            'opened_with_positive_gate': int((positive_gate & allocated).sum()),
            'opened_with_zero_gate': int((~positive_gate & allocated).sum())}


def train_representation(model, train, seed, alignment=.05, dense=1.):
    configure_three_branch_stage(model, 'representation')
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0005)
    order = torch.Generator().manual_seed(seed)
    all_dense_terms_valid = dense_patients = allocated_tokens = 0
    for epoch in range(1, EPOCHS + 1):
        for indices in (torch.randperm(TRAIN, generator=order) + DONORS).split(BATCH):
            batch = {name: train[name][indices] for name in ('rna', 'label', 'censorship')}
            batch['bags'] = [train['bags'][index] for index in indices.tolist()]
            optimizer.zero_grad(set_to_none=True)
            loss, stats = dense_transformer_objective(
                model, batch, PathwayConfig(), CHUNK, seed * 1000 + epoch, epoch,
                survival_loss=nll, alignment_weight=alignment, dense_weight=dense)
            loss.backward()
            if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all()
                                                for p in model.parameters()):
                raise FloatingPointError('Nonfinite ablation loss or gradient')
            support = stats['dense_view_support']
            all_dense_terms_valid += support['all_terms_valid']
            dense_patients += support['patients_with_terms']
            allocated_tokens += ((1 - stats['common_inactive_fraction'])
                                 * len(indices) * len(GENE_GROUPS))
            optimizer.step()
    return all_dense_terms_valid, dense_patients, allocated_tokens


def fit_readouts(model, train, *, fixed=None):
    configure_three_branch_stage(model, 'interaction')
    fitted_bags = train['bags'][DONORS:]
    fitted_rna, labels, censor = (train[key][DONORS:] for key in ('rna', 'label', 'censorship'))
    if fixed is None:
        fixed = collect_three_branch_reference(model, fitted_bags, fitted_rna, CHUNK, BATCH)
    refit_three_branch_additive(model, fixed, labels, censor, 0.)
    projection = fit_three_branch_projection(
        model, fitted_bags, fitted_rna, labels, CHUNK, BATCH, censorship=censor, reference_views=fixed)
    readout = FrozenHazardReadout(model, fixed, labels, censor, 0.)
    for _ in range(READOUT_STEPS):
        readout.step()
    return projection


def run(train, test, scenario, seed, arm, *, pairing_threshold='strongest',
        coordinate_allocation='threshold', audit_routing=False):
    contextual, adaptive, alignment, dense = ARMS[arm]
    torch.manual_seed(seed)
    model = DenseTransformerSurvival(train['bags'][0].feature_dim, 6, GENE_GROUPS,
                                     bins=3, hidden=8, common=4, local_dim=4, local_common=2,
                                     contextual=contextual, adaptive_partition=adaptive,
                                     pairing_threshold=pairing_threshold, coordinate_allocation=coordinate_allocation,
                                     pairing_reference_size=DONORS, interaction_mode='score_unscreened')
    if arm == 'duplicate_pathology_view':
        model.path_attention.register_forward_hook(duplicate_augmented_pathology)
    # This separate synthetic reference bank is drawn from training patients.
    model.pairing_reference.set_training_rows(train['rna'][:DONORS],
                                             [bag.patient_id for bag in train['bags'][:DONORS]])
    all_dense_terms_valid, dense_patients, allocated_tokens = train_representation(
        model, train, seed, alignment, dense)
    model.pairing_reference.refresh(model.pathways, model.local_rna_projector)
    projection = fit_readouts(model, train)

    with torch.no_grad():
        views = reference_views(model, test)
        additive = model.additive_logits(views)
        mismatch = {**views, 'synergy_rna': views['synergy_rna'].roll(1, dims=0)}
        mismatch_logits = additive + model.interaction_strength * model.adjusted_joint_logits(mismatch)
        counts = views['common_count']
        result = {'scenario': scenario, 'seed': seed, 'arm': arm, 'full': metrics(model.logits(views), test),
                'interaction_off_same_checkpoint': metrics(additive, test),
                'interaction_rna_mismatch': metrics(mismatch_logits, test),
                'oracle_nll': float(nll(test['oracle_logits'], test)),
                'train_pathways_with_common_fraction': allocated_tokens / (EPOCHS * TRAIN * len(GENE_GROUPS)),
                'holdout_pathways_with_common_fraction': float((counts > 0).float().mean()),
                'holdout_mean_common_dimensions': float(counts.float().mean()),
                'holdout_dimension_counts': torch.bincount(counts.flatten(), minlength=model.local_dim).tolist(),
                'dense_all_terms_valid_fraction': all_dense_terms_valid / dense_patients if dense_patients else None,
                'interaction_active': bool(projection['score_direction']['active']),
                'estimable_bins': sum(item['estimable'] for item in projection['bins'])}
        if audit_routing and adaptive:
            result['routing_funnel'] = routing_funnel(views)
            if pairing_threshold == 'strongest' and coordinate_allocation == 'threshold':
                revised = {}
                try:
                    for alternative in (('strongest', 'rank'), ('upper_median', 'threshold'),
                                        ('upper_median', 'rank')):
                        model.pairing_threshold, model.coordinate_allocation = alternative
                        revised['/'.join(alternative)] = routing_funnel(reference_views(model, test))
                finally:
                    model.pairing_threshold, model.coordinate_allocation = pairing_threshold, coordinate_allocation
                result['frozen_routing_counterfactual'] = revised
        return result


def summarize(cases):
    metrics_names = ('full', 'interaction_off_same_checkpoint', 'interaction_rna_mismatch')
    return [{'scenario': scenario, 'arm': arm,
             **{key: {metric: mean(row[key][metric] for row in group) for metric in ('nll', 'c_index')}
                for key in metrics_names},
             'holdout_pathways_with_common_fraction': mean(
                 row['holdout_pathways_with_common_fraction'] for row in group),
             'full_nll_by_seed': [row['full']['nll'] for row in group]}
            for scenario in SCENARIOS for arm in ARMS
            if (group := [row for row in cases if row['scenario'] == scenario and row['arm'] == arm])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--arm', choices=ARMS, help='Run one arm with the same cohorts and protocol')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new output path')
    torch.set_num_threads(1)
    cases = []
    arms = tuple(ARMS) if args.arm is None else (args.arm,)
    start = time.monotonic()
    for scenario in SCENARIOS:
        for seed in SEEDS:
            train = cohort(scenario, TRAIN + DONORS, seed, 'train')
            test = cohort(scenario, TEST, seed + 10000, 'holdout')
            for arm in arms:
                cases.append(run(train, test, scenario, seed, arm))
            print(f'{scenario} seed {seed}: {len(cases)} fits, {time.monotonic() - start:.1f}s', flush=True)
    receipt = {'scope': 'Generated images, RNA and censored outcomes; independent generated holdout',
               'protocol': {'seeds': SEEDS, 'train': TRAIN, 'donors': DONORS, 'test': TEST,
                            'patches': PATCHES, 'batch': BATCH, 'epochs': EPOCHS, 'readout_steps': READOUT_STEPS,
                            'survival_alpha': 0., 'attention': 'dual contextual vs diagonal same parameter count',
                            'ablation_settings': {arm: ARMS[arm] for arm in arms},
                            'interaction_selection': 'fit split survival score, unscreened',
                            'image_views': 'same synthetic image initialized once, two distinct D4 codes'},
               'cases': cases, 'means': summarize(cases)}
    with args.out.open('x', encoding='utf-8') as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    main()
