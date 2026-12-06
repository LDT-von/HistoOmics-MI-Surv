"""Batch and donor selection for replaying the archived comparison protocol."""
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class ReferenceBatchConfig:
    hidden: int = 16
    common: int = 8
    local_dim: int = 8
    local_common: int = 4
    interaction_strength: float = .2
    match_temperature: float = .2
    epochs: int = 80
    patience: int = 15
    lr: float = .003
    weight_decay: float = .001
    seed: int = 17
    rna_noise: float = .05
    feature_noise: float = .05
    rna_scale_policy: str = 'mask'
    rna_min_std: float = 1e-6
    common_mode: str = 'uniform'
    strength: float = 2.
    min_weight: float = .1
    global_path_within: float = .0005
    global_rna_within: float = .0005
    global_common: float = .001
    global_unique: float = .001
    patch_within: float = .001
    pathway_path_within: float = .0005
    pathway_rna_within: float = .0005
    pathway_common: float = .001
    pathway_unique: float = .001
    matched_common: float = .0005
    matched_unique: float = .0005


LOSS_NAMES = ('global_path_within', 'global_rna_within', 'global_common', 'global_unique',
              'patch_within', 'pathway_path_within', 'pathway_rna_within',
              'pathway_common', 'pathway_unique', 'matched_common', 'matched_unique')


def effective_weights(cfg):
    weights = {name: getattr(cfg, name) for name in LOSS_NAMES}
    if cfg.common_mode == 'off':
        weights['global_common'] = 0.
    return weights


def minimum_batch_size(cfg):
    """Necessary rank bound for active identity-correlation targets.

    This is a necessary condition only, not a claim of stable estimation.
    """
    w = effective_weights(cfg)
    required = 2 if any(w.values()) else 1
    for enabled, dim in ((w['global_path_within'] or w['global_rna_within'], cfg.hidden),
                         (w['global_common'], cfg.common),
                         (w['pathway_path_within'] or w['pathway_rna_within'], cfg.local_dim),
                         (w['pathway_common'] or w['matched_common'], cfg.local_common)):
        if enabled:
            required = max(required, dim+1)
    return required


def validate_config(cfg, view_source, patient_batch_size, chunk_size):
    if view_source not in ('feature_noise', 'image_d4'):
        raise ValueError('Choose explicit feature_noise or image_d4 pathology view source')
    if cfg.common_mode not in ('off', 'uniform', 'stability', 'shuffled'):
        raise ValueError('Invalid global common mode')
    all_weights = [getattr(cfg, name) for name in LOSS_NAMES]
    if any(not math.isfinite(x) or x < 0 for x in all_weights):
        raise ValueError('All auxiliary weights must be finite and nonnegative')
    if (type(cfg.hidden) is not int or cfg.hidden < 2 or type(cfg.common) is not int
            or not 0 < cfg.common < cfg.hidden or type(cfg.local_dim) is not int
            or type(cfg.local_common) is not int or not 0 < cfg.local_common < cfg.local_dim
            or type(cfg.epochs) is not int or cfg.epochs < 1 or type(cfg.patience) is not int or cfg.patience < 1
            or type(patient_batch_size) is not int or type(chunk_size) is not int or chunk_size < 1
            or not math.isfinite(cfg.lr) or cfg.lr <= 0 or not math.isfinite(cfg.weight_decay) or cfg.weight_decay < 0
            or not math.isfinite(cfg.rna_noise) or cfg.rna_noise < 0
            or not math.isfinite(cfg.feature_noise) or cfg.feature_noise < 0
            or not math.isfinite(cfg.interaction_strength) or cfg.interaction_strength < 0
            or not math.isfinite(cfg.match_temperature) or cfg.match_temperature <= 0
            or not math.isfinite(cfg.rna_min_std) or cfg.rna_min_std <= 0
            or cfg.rna_scale_policy not in ('mask', 'clamp', 'none')
            or not math.isfinite(cfg.strength) or cfg.strength < 0
            or not math.isfinite(cfg.min_weight) or not 0 < cfg.min_weight <= 1):
        raise ValueError('Invalid archived batch configuration')
    required = minimum_batch_size(cfg)
    if patient_batch_size < required:
        raise ValueError(f'Active identity correlations require patient_batch_size >= {required}; '
                         'the bound is necessary, not sufficient for stable estimation')
    if view_source == 'feature_noise' and any(effective_weights(cfg).values()) and cfg.feature_noise <= 0:
        raise ValueError('feature_noise views require a positive noise level when auxiliary losses are active')
    return required


def patient_batches(order, size, minimum):
    if len(order) < minimum:
        raise ValueError(f'The training split needs at least {minimum} patients for active correlation terms')
    batches = list(order.split(size))
    if len(batches[-1]) < minimum:
        if len(batches) == 1:
            raise ValueError('Not enough patients for active correlation terms')
        batches[-2] = torch.cat((batches[-2], batches[-1]))
        batches.pop()
    return batches


def reference_donor_count(plan):
    """Read the fit-cohort reservation from current and historical plans."""
    if 'miib_reference_donors' in plan:
        return plan['miib_reference_donors']
    return plan['routed_settings']['donors']


def reference_stage0_epochs(plan):
    """Read the archived Stage-0 epoch budget from current and historical plans.

    The current plan no longer carries a routed stage, so the key is optional
    and a missing value means "no stage-0 budget to check".
    """
    routed = plan.get('routed_settings') or {}
    return routed.get('ru_epochs')


def reserve_reference_donors(train, count, minimum, seed):
    if len(train['ids']) - count < minimum:
        raise ValueError('Insufficient model-fit patients after reserving the requested training RNA donors')
    order = torch.randperm(len(train['ids']), generator=torch.Generator().manual_seed(seed)).tolist()
    donor, fit = sorted(order[:count]), sorted(order[count:])
    subset = {key: values[fit] if torch.is_tensor(values) else [values[i] for i in fit]
              for key, values in train.items()}
    return subset, (train['rna'][donor], [train['ids'][i] for i in donor])
