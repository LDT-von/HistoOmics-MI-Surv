"""Train the pathway model under the reference protocol so numbers compare.

Use --three-branch for the common/private/interaction Dense variant.
This runner uses the full dense-token extension by default. The historical
prediction architecture requires --legacy-architecture; disabling auxiliaries
is an explicit ablation. Both use the streaming pathway inputs and the
following reference survival conventions:

* the survival likelihood becomes the reference discrete-time likelihood over
  train-only quantile bins instead of the continuous piecewise likelihood;
* the patch bag is reduced to the reference patch budget with the reference
  sampling rule;
* the risk score becomes the reference "minus the summed survival";
* the checkpoint is selected by the reference validation C-index peak;
* the reported metrics come from the reference metric implementations.

All auxiliary terms are enabled by default. Disabling them is an explicit
survival-only training ablation that retains the selected prediction
architecture. This entry point records its own configuration and report.
"""
import argparse
from dataclasses import asdict, dataclass
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch

from cancer_parity import (_json_float, discrete_nll, discrete_survival, dct_bin_edges,
                           discretize_labels, dct_risk, parity_metrics,
                           parity_report_protocol, DISCRETE_NLL_VERSION)
from cancer_parity_bag import BudgetedPatientBag
from cancer_pathway import PathwayLocalSurvival, read_pathway_mapping
from cancer_pathway_stream import (PathwayConfig, effective_weights, minimum_batch_size,
                                   patient_batches, pathway_objective, pathway_stream_forward, validate_config)
from cancer_dense_model import (DensePathwayConfig, DensePathwaySurvival, DENSE_LOSS_NAMES,
                                dense_pathway_objective, dense_weights, disable_all_auxiliary,
                                require_full_auxiliary)
from dense_calibration_protocol import fit_reference_pool, read_pairing_strata, split_pairing_reference
from dense_pairing import PAIRING_CALIBRATORS, PAIRING_MODES, PAIRING_REFERENCE_SIZE
from dense_screened import fit_screened_readouts, screened_logits
from dense_three_features import ThreeBranchDenseSurvival
from dense_adaptive_three_features import AdaptiveThreeBranchDenseSurvival
from dense_adaptive_three_training import adaptive_three_branch_objective
from dense_transformer import (DENSE_COORDINATE_ALLOCATIONS, DENSE_PAIRING_THRESHOLDS,
                               DenseTransformerSurvival, dense_transformer_objective)
from dense_three_training import (FrozenHazardReadout, collect_three_branch_reference,
                                  configure_three_branch_stage, fit_three_branch_projection,
                                  refit_three_branch_additive, three_branch_objective)
from cancer_rna import fit_rna_scaler, transform_rna
from cancer_stream_data import load_stream_manifest, stream_cohort_fingerprint
from parity_checkpoint_controls import (INPUT_CONTROL_VERSION, ZeroPatientBag,
                                         apply_checkpoint_controls)

@dataclass(frozen=True)
class ThreeBranchConfig:
    """Parameters actually used by the two-stage Dense training objective."""
    lr: float
    weight_decay: float
    epochs: int
    seed: int
    rna_scale_policy: str
    hidden: int = PathwayConfig.hidden
    common: int = PathwayConfig.common
    local_dim: int = PathwayConfig.local_dim
    local_common: int = PathwayConfig.local_common
    rna_min_std: float = PathwayConfig.rna_min_std
    rna_noise: float = PathwayConfig.rna_noise
    feature_noise: float = PathwayConfig.feature_noise
    interaction_strength: float = PathwayConfig.interaction_strength
    match_temperature: float = PathwayConfig.match_temperature


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True,
                        help='Explicit train/val CSV; the split membership is authoritative')
    parser.add_argument('--survival-reference', required=True,
                        help='Double-precision follow-up times and event indicators')
    parser.add_argument('--genes', required=True, help='Ordered gene names, one per line')
    parser.add_argument('--pathways', required=True, help='Explicit GMT with gene symbols')
    parser.add_argument('--out', required=True, help='New output directory; never overwritten')
    parser.add_argument('--num-patches', type=int, required=True,
                        help='Reference patch budget per patient')
    parser.add_argument('--n-bins', type=int, default=4, help='Number of discrete survival bins')
    parser.add_argument('--alpha-surv', type=float, default=.5,
                        help='Censored likelihood weight is 1-alpha; event likelihood retains unit weight')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patient-batch-size', type=int, default=20)
    parser.add_argument('--batch-tail-minimum', type=int, default=None,
                        help='Shared tail-merge minimum for matched arms; at least the active rank bound')
    parser.add_argument('--patch-chunk-size', type=int, default=4096)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--seed', type=int, default=3)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--rna-scale-policy', choices=['mask', 'clamp', 'none'], default='none',
                        help='The reference pipeline feeds the raw expression values')
    parser.add_argument('--disable-auxiliary', action='store_true',
                        help='Explicit ablation only: turn every legacy+dense auxiliary term off')
    parser.add_argument('--shuffle-train-labels', action='store_true',
                        help='Null control: jointly permute training time/event labels; validation remains unchanged')
    parser.add_argument('--freeze-modality', choices=['none', 'pathology', 'rna'], default='none',
                        help='Input-zero control in train and validation; requires --disable-auxiliary')
    architecture = parser.add_mutually_exclusive_group()
    architecture.add_argument('--legacy-architecture', action='store_true',
                              help='Explicit historical architecture; default is full dense-token model')
    architecture.add_argument('--three-branch', action='store_true',
                              help='Train the two-view common, private and interaction Dense variant')
    architecture.add_argument('--adaptive-three-branch', action='store_true',
                              help='Calibrated hard common/private dimensions and survival-score interaction')
    architecture.add_argument('--dense-transformer', action='store_true',
                              help='Dual Transformer, distinct image views, dense SSL and adaptive three branches')
    architecture.add_argument('--dense-routed-synergy', action='store_true',
                              help='Fit two-scale R/U once, then compare NLL-only and MIIB-regularized '
                                   'Synergy Transformers. --epochs sets each student budget.')
    parser.add_argument('--routed-baseline-epochs', type=int, help='R/U training epochs (default 5)')
    parser.add_argument('--routed-teacher-epochs', type=int, help='Joint teacher epochs (default 5)')
    parser.add_argument('--routed-donors', type=int, help='Patients reserved from training for RNA reference (default 8)')
    parser.add_argument('--routed-beta', type=float,
                        help='Scale on the teacher/student hazard correction (default: 0.2)')
    parser.add_argument('--routed-path-views', choices=('image_d4', 'feature_noise'),
                        help='Use cached D4 images (default) or controlled noise on existing patch features')
    parser.add_argument('--routed-miib-weights', nargs=3, type=float, metavar=('ALIGN', 'HSIC', 'ENTROPY'),
                        help='Student-only coefficients (default .05 .005 .0005)')
    parser.add_argument('--dense-token-ssl-weight', type=float,
                        help='Multiplier on the four dense token losses in --dense-transformer (default: 1)')
    parser.add_argument('--dense-transformer-pairing-threshold', choices=DENSE_PAIRING_THRESHOLDS,
                        help='Compare paired RNA to the strongest donor or the upper median donor')
    parser.add_argument('--dense-transformer-allocation', choices=('fixed', *DENSE_COORDINATE_ALLOCATIONS),
                        help='Coordinate allocation in --dense-transformer (default: threshold)')
    parser.add_argument('--dense-cohort-calibration-fraction', type=float,
                        help='Reserve this training fraction for cohort routing (default: 1/3); '
                             'explicitly set the same fraction for its matched fixed control')
    parser.add_argument('--dense-decomposition', choices=PAIRING_MODES,
                        help='Dense local decomposition (default: fixed). calibrated uses rematched reference '
                             'queries; constant uses the same readout with a fixed gate.')
    parser.add_argument('--dense-calibration-strata', type=Path,
                        help='CSV with patient_id,stratum. Reserve an independent within-stratum RNA '
                             'reference from the original training split in every Dense arm.')
    parser.add_argument('--dense-calibration-donors', type=int,
                        help='References per supported stratum (default: 16).')
    parser.add_argument('--dense-calibration-score', choices=PAIRING_CALIBRATORS,
                        help='Calibrated pairing score (default: single_scale). '
                             'multiscale_joint compares each pathway against all pathways of the same-stratum donors.')
    parser.add_argument('--dense-calibration-patches', type=int,
                        help='Maximum real patch rows used only for calibrated pairing search (default: 128).')
    parser.add_argument('--dense-screen-pathways', type=int,
                        help='Fit a frozen Dense pathway screen and matched readouts using the model-fit split.')
    parser.add_argument('--three-branch-interaction',
                        choices=['direct', 'projected', 'raw', 'off', 'score_projected',
                                 'score_unscreened', 'rank_one_cov'],
                        help='Interaction protocol (default: projected). direct trains all branches '
                             'together with the survival and two-view losses. score_projected '
                             'uses the training survival score and an empirical screen; '
                             'score_unscreened omits the screen; rank_one_cov fits an '
                             'outcome-independent rank-one direction.')
    parser.add_argument('--three-branch-alignment', type=float,
                        help='Weight of the two-view auxiliary objective (default: 0.05)')
    parser.add_argument('--three-branch-warmup', type=int,
                        help='Representation epochs (default: 5, capped to leave a second-stage epoch)')
    parser.add_argument('--three-branch-path-views', choices=['feature_noise', 'image_d4'],
                        help='Encoded-patch noise on PT or verified same-row image views in UNI H5 (default: feature_noise)')
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--time-unit', required=True)
    parser.add_argument('--split-name', required=True, help='Name of the split, for the report')
    parser.add_argument('--auxiliary-weight', action='append', default=[], metavar='NAME=VALUE',
                        help='Explicit auxiliary tuning/ablation; repeatable. Zero disables the '
                             'named term, and the run is recorded as a non-full reference.')
    parser.add_argument('--common-mode', choices=['off', 'uniform', 'stability', 'shuffled'],
                        default=None,
                        help='How the global common subspace is estimated; the default keeps the '
                             'configured value')
    return parser


def _finite_or_none(value):
    """Keep the JSON report free of NaN and infinity."""
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _parse_auxiliary_overrides(values, *, allow_dense=True):
    """Turn ``NAME=VALUE`` strings into a validated weight mapping."""
    from cancer_pathway_stream import LOSS_NAMES
    overrides = {}
    for item in values:
        if '=' not in item:
            raise ValueError(f'Expected NAME=VALUE for --auxiliary-weight, got {item!r}')
        name, _, raw = item.partition('=')
        name = name.strip()
        allowed = (*LOSS_NAMES, *DENSE_LOSS_NAMES) if allow_dense else LOSS_NAMES
        if name not in allowed:
            raise ValueError(f'Unknown auxiliary loss term {name!r}; expected one of {allowed}')
        try:
            weight = float(raw)
        except ValueError as error:
            raise ValueError(f'Auxiliary weight for {name!r} is not a number') from error
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f'Auxiliary weight for {name!r} must be finite and nonnegative')
        overrides[name] = weight
    return overrides


def _budget(data, num_patches, mode, seed):
    """Wrap every patient bag with the reference patch budget."""
    return dict(data, bags=[BudgetedPatientBag(bag, num_patches, mode, seed)
                            for bag in data['bags']])


def _attach_pairing_strata(bags, strata):
    for bag in bags:
        bag.pairing_stratum = strata.get(bag.patient_id)


_ZeroBag = ZeroPatientBag  # Backward-compatible import; replay uses the same implementation.


def _freeze_bags(bags, num_patches):
    """Replace every patch row with zeros."""
    return [_ZeroBag(bag, num_patches) for bag in bags]

def _configure_three_branch(args):
    adaptive = args.adaptive_three_branch or args.dense_transformer
    mode = args.three_branch_interaction or ('score_unscreened' if adaptive else 'projected')
    if adaptive and mode not in ('off', 'score_projected', 'score_unscreened'):
        raise ValueError('Adaptive three-branch requires off, score_projected or score_unscreened')
    if mode == 'direct':
        if args.epochs < 1 or args.three_branch_warmup is not None:
            raise ValueError('Direct three-branch training requires at least one epoch and has no warmup stage')
        warmup = 0
    else:
        if args.epochs < 2:
            raise ValueError('--three-branch requires at least two epochs, one in each training stage')
        warmup = 5 if args.three_branch_warmup is None else args.three_branch_warmup
        if warmup < 1:
            raise ValueError('Three-branch warmup must be positive')
    if args.auxiliary_weight or args.common_mode is not None:
        raise ValueError('--three-branch uses --three-branch-alignment instead of legacy auxiliary weights')
    weight = .05 if args.three_branch_alignment is None else args.three_branch_alignment
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('Three-branch alignment must be finite and nonnegative')
    if args.disable_auxiliary:
        if args.three_branch_alignment not in (None, 0.):
            raise ValueError('--disable-auxiliary conflicts with a positive --three-branch-alignment')
        weight = 0.
    if (not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.weight_decay)
            or args.weight_decay < 0 or args.patch_chunk_size < 1):
        raise ValueError('Expected positive learning rate and chunk size, and nonnegative weight decay')
    minimum = 2 if weight else 1
    tail = minimum if args.batch_tail_minimum is None else args.batch_tail_minimum
    if not minimum <= tail <= args.patient_batch_size:
        raise ValueError('Three-branch batch-tail-minimum must fit the patient batch and active objective')
    cfg = ThreeBranchConfig(lr=args.lr, weight_decay=args.weight_decay, epochs=args.epochs,
                            seed=args.seed, rna_scale_policy=args.rna_scale_policy)
    controls = {
        'input_control_version': INPUT_CONTROL_VERSION,
        'frozen_modality': args.freeze_modality, 'shuffled_train_labels': args.shuffle_train_labels,
        'is_full_reference': False, 'role': 'adaptive_three_branch_dense' if adaptive else 'three_branch_dense',
        'three_branch_interaction': mode,
        'three_branch_alignment': weight,
        'three_branch_warmup_requested': warmup, 'three_branch_warmup': min(warmup, args.epochs - 1),
        'three_branch_path_views': args.three_branch_path_views or 'feature_noise',
    }
    if adaptive:
        controls['dense_decomposition'] = 'calibrated'
    if args.dense_transformer:
        if args.three_branch_path_views not in (None, 'image_d4'):
            raise ValueError('--dense-transformer requires distinct cached image_d4 views')
        dense_weight = args.dense_token_ssl_weight
        if dense_weight is not None and (not math.isfinite(dense_weight) or dense_weight < 0.):
            raise ValueError('Dense token SSL weight must be finite and nonnegative')
        if args.disable_auxiliary and dense_weight not in (None, 0.):
            raise ValueError('--disable-auxiliary conflicts with positive --dense-token-ssl-weight')
        threshold = args.dense_transformer_pairing_threshold or 'strongest'
        allocation = args.dense_transformer_allocation or 'threshold'
        cohort_fraction = args.dense_cohort_calibration_fraction
        if allocation == 'cohort' and cohort_fraction is None:
            cohort_fraction = 1/3
        if cohort_fraction is not None:
            if allocation not in ('cohort', 'fixed') or not 0 < cohort_fraction < 1:
                raise ValueError('Cohort calibration needs cohort or fixed allocation and a fraction in (0,1)')
            if any(value is not None for value in (args.dense_transformer_pairing_threshold,
                                                   args.dense_calibration_score, args.dense_calibration_donors,
                                                   args.dense_calibration_patches)):
                raise ValueError('Cohort calibration reserves patients for permutation rather than donor scoring')
        if allocation == 'cohort' and args.freeze_modality == 'pathology':
            raise ValueError('Cohort allocation requires distinct pathology views during prediction')
        if threshold != 'strongest' and args.dense_calibration_score == 'multiscale_joint':
            raise ValueError('Joint pathway calibration requires the strongest donor threshold')
        controls.update(role='dense_transformer', three_branch_path_views='image_d4',
                        dense_transformer_pairing_threshold=threshold, dense_transformer_allocation=allocation,
                        dense_cohort_calibration_fraction=cohort_fraction,
                        dense_token_ssl_weight=(0. if args.disable_auxiliary else
                                                1. if dense_weight is None else dense_weight))
    return cfg, controls, minimum, tail


def _configure(args):
    """Resolve every explicit change before deciding whether this is full."""
    if args.dense_routed_synergy:
        from dense_routed_runner import routed_config
        cfg = ThreeBranchConfig(lr=args.lr, weight_decay=args.weight_decay, epochs=args.epochs,
                                seed=args.seed, rna_scale_policy=args.rna_scale_policy)
        return routed_config(args, cfg)
    if any(value is not None for value in (args.routed_baseline_epochs, args.routed_teacher_epochs,
                                           args.routed_donors, args.routed_miib_weights, args.routed_beta,
                                           args.routed_path_views)):
        raise ValueError('Routed synergy options require --dense-routed-synergy')
    adaptive = args.adaptive_three_branch or args.dense_transformer
    if not args.dense_transformer and any(value is not None for value in
                                          (args.dense_token_ssl_weight, args.dense_transformer_pairing_threshold,
                                           args.dense_transformer_allocation, args.dense_cohort_calibration_fraction)):
        raise ValueError('Dense Transformer routing and token SSL options require --dense-transformer')
    decomposition = args.dense_decomposition or ('calibrated' if adaptive else 'fixed')
    if ((args.dense_decomposition is not None or args.dense_calibration_strata is not None)
            and (args.three_branch or args.legacy_architecture)):
        raise ValueError('Dense decomposition and calibration require the original Dense architecture')
    if adaptive and (decomposition != 'calibrated' or args.dense_screen_pathways is not None):
        raise ValueError('Adaptive three-branch requires calibrated pairing without the original Dense screen')
    if args.dense_calibration_donors is not None and args.dense_calibration_strata is None:
        raise ValueError('--dense-calibration-donors requires --dense-calibration-strata')
    if args.dense_calibration_score is not None and decomposition != 'calibrated':
        raise ValueError('--dense-calibration-score requires --dense-decomposition calibrated')
    if args.dense_calibration_score == 'multiscale_joint' and args.dense_calibration_strata is None:
        raise ValueError('multiscale_joint requires --dense-calibration-strata')
    if (args.dense_screen_pathways is not None and
            (args.dense_screen_pathways < 1 or decomposition != 'calibrated'
             or args.dense_calibration_strata is None or args.dense_calibration_score != 'multiscale')):
        raise ValueError('Pathway screening needs a positive budget and stratified multiscale calibrated Dense')
    if (args.dense_calibration_patches is not None
            and (decomposition != 'calibrated' or args.dense_calibration_patches < 1)):
        raise ValueError('--dense-calibration-patches requires calibrated Dense and a positive patch count')
    if args.freeze_modality != 'none' and not args.disable_auxiliary:
        raise ValueError('Input-zero modality controls require --disable-auxiliary')
    if args.three_branch or adaptive:
        return _configure_three_branch(args)
    if any(value is not None for value in (args.three_branch_alignment, args.three_branch_warmup,
                                           args.three_branch_path_views, args.three_branch_interaction)):
        raise ValueError('Three-branch options require --three-branch or --adaptive-three-branch')
    config_class = PathwayConfig if args.legacy_architecture else DensePathwayConfig
    cfg = config_class(epochs=args.epochs, patience=args.epochs+1, lr=args.lr,
                       weight_decay=args.weight_decay, seed=args.seed,
                       rna_scale_policy=args.rna_scale_policy)
    overrides = _parse_auxiliary_overrides(args.auxiliary_weight,
                                           allow_dense=not args.legacy_architecture)
    if args.disable_auxiliary and overrides:
        raise ValueError('--disable-auxiliary and --auxiliary-weight contradict each other')
    if args.disable_auxiliary:
        from cancer_pathway_stream import LOSS_NAMES
        cfg = config_class(**{**asdict(cfg), **{name: 0. for name in LOSS_NAMES},
                              **({name: 0. for name in DENSE_LOSS_NAMES} if not args.legacy_architecture else {}),
                              'common_mode': 'off'})
        if args.common_mode not in (None, 'off'):
            raise ValueError('Auxiliary-disabled control cannot enable --common-mode')
    else:
        cfg = config_class(**{**asdict(cfg), **overrides})
    if args.common_mode is not None:
        cfg = config_class(**{**asdict(cfg), 'common_mode': args.common_mode})
    explicit_change = bool(overrides) or args.common_mode is not None
    full_auxiliary = (not args.legacy_architecture and not args.disable_auxiliary
                      and not explicit_change and not args.shuffle_train_labels and args.freeze_modality == 'none')
    is_full = full_auxiliary and decomposition == 'fixed' and args.dense_calibration_strata is None
    if full_auxiliary:
        require_full_auxiliary(cfg)
    elif not args.disable_auxiliary:
        weights = {**effective_weights(cfg),
                   **(dense_weights(cfg) if not args.legacy_architecture else {})}
        explicitly_disabled = {name for name, value in overrides.items() if value == 0}
        if args.common_mode == 'off':
            explicitly_disabled.add('global_common')
        implicit = [name for name, value in weights.items() if value <= 0 and name not in explicitly_disabled]
        if implicit:
            raise ValueError(f'Auxiliary terms disabled without an explicit request: {implicit}')
    minimum = validate_config(cfg, 'feature_noise', args.patient_batch_size, args.patch_chunk_size)
    tail_minimum = minimum if args.batch_tail_minimum is None else args.batch_tail_minimum
    if type(tail_minimum) is not int or not minimum <= tail_minimum <= args.patient_batch_size:
        raise ValueError('batch-tail-minimum must lie between the active rank bound and patient-batch-size')
    role = ('input_zero_control' if args.freeze_modality != 'none' else
            'shuffled_target_null' if args.shuffle_train_labels else
            'auxiliary_disabled_ablation' if args.disable_auxiliary else
            'full_reference' if is_full else 'explicit_auxiliary_ablation_or_tuning' if explicit_change else
            'legacy_reference')
    controls = {'input_control_version': INPUT_CONTROL_VERSION,
                'frozen_modality': args.freeze_modality, 'shuffled_train_labels': bool(args.shuffle_train_labels),
                'auxiliary_weight_overrides': overrides, 'common_mode': cfg.common_mode,
                'is_full_reference': is_full, 'role': role,
                'disabled_by_common_mode': ['global_common'] if cfg.common_mode == 'off' else [],
                'note': ('Input-zero controls retain the multimodal architecture. Shuffled targets are a null diagnostic; '
                         'validation selection and finite-sample variability can yield non-chance scores without proving leakage.')}
    if decomposition != 'fixed':
        controls['dense_decomposition'] = decomposition
        if full_auxiliary:
            controls['role'] = f'dense_{decomposition}_decomposition'
    if args.dense_calibration_strata is not None and full_auxiliary:
        controls['role'] = f'dense_{decomposition}_stratified_protocol'
    return cfg, controls, minimum, tail_minimum


def load_survival_reference(path):
    """Read the double-precision follow-up times and event indicators.

    The reference pipeline fits the survival bins, the censoring distribution
    and the metric time grid on the clinical values at double precision.  The
    model input stays a float32 tensor; only the reference quantities use the
    unrounded values.
    """
    rows = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            identity = row['patient_id'].strip()
            time_value, event = float(row['time']), float(row['event'])
            if (not identity or identity in rows or not np.isfinite(time_value) or time_value < 0
                    or event not in (0., 1.) or row.get('split', 'train').strip() not in ('train', 'val')):
                raise ValueError('Survival reference requires unique valid train/val labels')
            rows[identity] = (time_value, event)
    if not rows:
        raise ValueError('The survival reference file is empty')
    return rows


def _logits(model, bags, rna, chunk_size, view_source='feature_noise', include_views=False,
            rna_views=None, cfg=None, rna_mask=None, *, return_pairing=False):
    if isinstance(model, ThreeBranchDenseSurvival):
        return model(bags, rna, chunk_size)
    from cancer_pathway_stream import pathway_stream_forward
    output = pathway_stream_forward(model, bags, rna, chunk_size, view_source,
                                    include_views=include_views, include_patch=False,
                                    rna_views=rna_views, feature_noise=cfg.feature_noise if cfg else 0.,
                                    view_seed=0)
    if return_pairing:
        return output['log_rates'], output['pairing_support']
    return output['log_rates']


def main():
    args = make_parser().parse_args()
    started = time.perf_counter()
    destination = Path(args.out)
    if destination.exists():
        raise FileExistsError(destination)
    if args.num_patches < 1 or args.n_bins < 2:
        raise ValueError('A positive patch budget and at least two survival bins are required')
    if not 0 <= args.alpha_surv <= 1:
        raise ValueError('alpha_surv must lie in [0, 1]')
    cfg, controls, minimum, tail_minimum = _configure(args)
    args.adaptive_three_branch = args.adaptive_three_branch or args.dense_transformer
    three_branch = args.three_branch or args.adaptive_three_branch
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('The requested CUDA device is unavailable in this environment')

    cache_source = 'cached_uni' if controls.get('three_branch_path_views') == 'image_d4' else 'single_view'
    cohort = load_stream_manifest(args.manifest, path_views=cache_source, include_test=False)
    if (args.dense_transformer or (args.dense_routed_synergy and cache_source == 'cached_uni')) and not all(
            bag.distinct_d4_views for bag in cohort['train']['bags']):
        raise ValueError('Dense Transformer training requires UNI caches extracted with --distinct-views')
    cohort_routing = controls.get('dense_transformer_allocation') == 'cohort'
    if cohort_routing and not all(bag.distinct_d4_views for bag in cohort['val']['bags']):
        raise ValueError('Cohort routing requires distinct image A/B caches for validation')
    cohort_hash = stream_cohort_fingerprint(cohort, path_views=cache_source)
    manifest_sha256 = sha256_file(args.manifest)

    # The bins and the censoring reference use the double-precision clinical
    # values, exactly like the reference pipeline.
    reference = load_survival_reference(args.survival_reference)
    if set(reference) != {identity for split in ('train', 'val') for identity in cohort[split]['ids']}:
        raise ValueError('Survival reference IDs must exactly match train/val manifest')
    for split in ('train', 'val'):
        for index, identity in enumerate(cohort[split]['ids']):
            if identity not in reference:
                raise ValueError(f'{identity} has no survival reference row')
            t, e = reference[identity]
            if e != float(cohort[split]['event'][index]) or not np.isclose(
                    t, float(cohort[split]['time'][index]), rtol=2e-7, atol=2e-6):
                raise ValueError('Survival reference labels differ from manifest')

    calibration = donor_inputs = pairing_strata = routing_calibration = routing_blocks = routing_report = None
    cohort_fraction = controls.get('dense_cohort_calibration_fraction')
    if args.dense_routed_synergy:
        from dense_routed_runner import reserve_routed_reference
        cohort['train'], donor_inputs = reserve_routed_reference(cohort['train'], controls['donors'],
                                                                  minimum, args.seed)
    elif cohort_fraction is not None:
        development_train = cohort['train']
        n = len(development_train['ids'])
        reserved = round(n * cohort_fraction)
        if reserved < 6 or n - reserved < minimum:
            raise ValueError('Cohort routing needs at least six calibration patients and a valid encoder-fit split')
        order = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed)).tolist()
        cal_indices, fit_indices = sorted(order[:reserved]), sorted(order[reserved:])
        def subset(indices):
            return {key: values[indices] if torch.is_tensor(values) else [values[i] for i in indices]
                    for key, values in development_train.items()}
        routing_calibration = _budget(subset(cal_indices), args.num_patches, 'eval', args.seed)
        cohort['train'] = subset(fit_indices)
        if args.dense_calibration_strata is not None:
            strata = read_pairing_strata(args.dense_calibration_strata)
            if not set(routing_calibration['ids']) <= strata.keys():
                raise ValueError('Every cohort calibration patient requires a stratum when blocks are provided')
            routing_blocks = [strata[identity] for identity in routing_calibration['ids']]
        routing_report = {'encoder_fit_patients': len(fit_indices), 'reserved_patients': reserved,
                          'reserved_ids_sha256': hashlib.sha256(json.dumps(routing_calibration['ids'],
                                                                          ensure_ascii=False).encode()).hexdigest(),
                          'blocks_supplied': routing_blocks is not None}
    elif args.dense_calibration_strata is not None:
        pairing_strata = read_pairing_strata(args.dense_calibration_strata)
        required_donors = (PAIRING_REFERENCE_SIZE if args.dense_calibration_donors is None
                           else args.dense_calibration_donors)
        development_train = cohort['train']
        fit_indices, donor_indices, calibration = split_pairing_reference(
            development_train['ids'], cohort['val']['ids'], pairing_strata, seed=args.seed,
            donors_per_stratum=required_donors)
        if len(fit_indices) < minimum:
            raise ValueError('The model-fit split after reserving donors cannot support the active batch rank')
        calibration['development_slide_sha256'] = sorted({
            slide['file_sha256'] for split in ('train', 'val')
            for slides in cohort[split]['view_provenance'] for slide in slides
        })
        calibration['training_reference_policy'] = 'model_fit_stratified_leave_self_out'
        donor_ids = [development_train['ids'][i] for i in donor_indices]
        donor_inputs = (development_train['rna'][donor_indices], donor_ids)
        cohort['train'] = {key: values[fit_indices] if torch.is_tensor(values)
                           else [values[i] for i in fit_indices]
                           for key, values in development_train.items()}
    train_time = np.array([reference[i][0] for i in cohort['train']['ids']])
    train_event = np.array([reference[i][1] for i in cohort['train']['ids']])
    val_time = np.array([reference[i][0] for i in cohort['val']['ids']])
    val_event = np.array([reference[i][1] for i in cohort['val']['ids']])

    # The bins are fitted on the training rows only.
    edges = dct_bin_edges(train_time, train_event, args.n_bins)
    labels = {split: torch.from_numpy(discretize_labels(values, edges))
              for split, values in (('train', train_time), ('val', val_time))}
    censorship = {split: 1-values for split, values in (('train', train_event),
                                                        ('val', val_event))}

    # The null control permutes training labels only. Validation selection and
    # finite-sample variation can yield a non-chance C-index under this null.
    if args.shuffle_train_labels:
        generator = np.random.default_rng(args.seed)
        permutation = generator.permutation(len(train_time))
        train_time = train_time[permutation]
        train_event = train_event[permutation]
        labels['train'] = torch.from_numpy(discretize_labels(train_time, edges))
        censorship['train'] = 1-train_event

    gene_count = len(Path(args.genes).read_text(encoding='utf-8-sig').splitlines())
    pathway_mapping = read_pathway_mapping(args.genes, args.pathways, gene_count, min_genes=1)
    if args.dense_screen_pathways is not None:
        if args.dense_screen_pathways > len(pathway_mapping['pathways']):
            raise ValueError('The screening budget exceeds the mapped pathway count')
        if not donor_ids:
            raise ValueError('No training stratum supports a complete pairing reference for screening')

    # The reference patch budget: training draws a random subset, evaluation
    # takes evenly spaced rows.
    train = _budget(cohort['train'], args.num_patches, 'train', args.seed)
    validation = _budget(cohort['val'], args.num_patches, 'eval', args.seed)

    scaler = fit_rna_scaler(train['rna'], cfg.rna_scale_policy, cfg.rna_min_std)
    normalized = transform_rna(train['rna'], scaler)
    validation_normalized = transform_rna(validation['rna'], scaler)
    input_contract = {'controls': controls, 'num_patches': args.num_patches,
                      'patch_chunk_size': args.patch_chunk_size, 'loss_version': DISCRETE_NLL_VERSION}
    train['bags'], normalized, replay = apply_checkpoint_controls(input_contract, train['bags'], normalized)
    validation['bags'], validation_normalized, _ = apply_checkpoint_controls(
        input_contract, validation['bags'], validation_normalized)
    if pairing_strata is not None:
        _attach_pairing_strata(train['bags'], pairing_strata)
        _attach_pairing_strata(validation['bags'], pairing_strata)

    if args.dense_routed_synergy:
        from dense_routed_runner import train_routed
        fixed_train = _budget(cohort['train'], args.num_patches, 'eval', args.seed)
        return train_routed(
            args, controls, tail_minimum, train, fixed_train, validation, normalized, validation_normalized,
            labels, censorship, donor_inputs, scaler, pathway_mapping, edges,
            (train_time, train_event, val_time, val_event),
            {**input_contract, 'manifest_sha256': manifest_sha256, 'cohort_input_sha256': cohort_hash,
             'survival_reference_sha256': sha256_file(args.survival_reference)})

    dimension = train['bags'][0].feature_dim
    model_kwargs = dict(path_dim=dimension, rna_dim=train['rna'].shape[1],
                        pathway_indices=[item['indices'] for item in pathway_mapping['pathways']],
                        hidden=cfg.hidden, common=cfg.common, local_dim=cfg.local_dim,
                        local_common=cfg.local_common, bins=args.n_bins,
                        interaction_strength=cfg.interaction_strength,
                        match_temperature=cfg.match_temperature)
    torch.manual_seed(args.seed)
    model_class = PathwayLocalSurvival if args.legacy_architecture else DensePathwaySurvival
    if three_branch:
        model_class = AdaptiveThreeBranchDenseSurvival if args.adaptive_three_branch else ThreeBranchDenseSurvival
        model_kwargs['interaction_mode'] = controls['three_branch_interaction']
    if args.dense_transformer:
        model_class = DenseTransformerSurvival
        allocation = controls['dense_transformer_allocation']
        model_kwargs.update(adaptive_partition=allocation != 'fixed',
                            pairing_threshold=controls['dense_transformer_pairing_threshold'],
                            coordinate_allocation='threshold' if allocation == 'fixed' else allocation)
    decomposition = controls.get('dense_decomposition', 'fixed')
    uses_donor_calibration = decomposition == 'calibrated' and routing_calibration is None
    if decomposition != 'fixed' and not args.adaptive_three_branch:
        model_kwargs['decomposition'] = decomposition
    if routing_calibration is not None:
        # Constructor state for the unused legacy donor bank.
        model_kwargs['pairing_reference_size'] = 1
    if uses_donor_calibration:
        if calibration is not None:
            raw_donors, donor_ids = donor_inputs
            donor_rna = transform_rna(raw_donors, scaler)
            if args.freeze_modality == 'rna':
                donor_rna = torch.zeros_like(donor_rna)
            donor_strata = [pairing_strata[i] for i in donor_ids]
            model_kwargs.update(pairing_stratified=True, pairing_required_donors=required_donors)
        else:
            donor_generator = torch.Generator().manual_seed(args.seed)
            donors = torch.randperm(len(normalized), generator=donor_generator)[:PAIRING_REFERENCE_SIZE]
            donor_rna, donor_ids = normalized[donors], [train['ids'][i] for i in donors.tolist()]
            donor_strata = None
        model_kwargs['pairing_reference_size'] = len(donor_ids)
        if args.dense_calibration_score is not None:
            model_kwargs['pairing_scorer'] = args.dense_calibration_score
        if args.dense_calibration_patches is not None:
            model_kwargs['pairing_probe_patches'] = args.dense_calibration_patches
    model = model_class(**model_kwargs).to(device)
    if uses_donor_calibration:
        model.pairing_reference.set_training_rows(donor_rna, donor_ids, donor_strata)
        if calibration is not None:
            fit_refs = fit_reference_pool(train['ids'], donor_ids, pairing_strata, seed=args.seed,
                                          donors_per_stratum=required_donors)
            fit_ids = [train['ids'][i] for i in fit_refs]
            model.pairing_reference.set_fit_rows(normalized[fit_refs], fit_ids,
                                                 [pairing_strata[i] for i in fit_ids])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    def survival_loss(logits, batch):
        return discrete_nll(logits, batch['label'].to(device),
                            batch['censorship'].to(device), alpha=args.alpha_surv)

    order_generator = torch.Generator().manual_seed(args.seed)
    sampling_hash = hashlib.sha256()
    history = []
    best, best_cindex, best_epoch = None, -np.inf, 0
    projection = None
    additive_refit = None
    readout, frozen_stats = None, None
    for epoch in range(1, args.epochs+1):
        epoch_start = time.perf_counter()
        model.train()
        stage = None
        if three_branch:
            warmup = controls['three_branch_warmup']
            if controls['three_branch_interaction'] == 'direct':
                stage = 'direct'
            else:
                stage = 'representation' if epoch <= warmup else 'interaction'
            configure_three_branch_stage(model, stage)
            if stage == 'interaction' and epoch == warmup + 1:
                # Every second-stage training input uses the exact same rows as the
                # frozen train-fold projection and the same sampling rule as evaluation.
                fixed_train = _budget(cohort['train'], args.num_patches, 'eval', args.seed)
                train['bags'], _, _ = apply_checkpoint_controls(input_contract, fixed_train['bags'], normalized)
                if pairing_strata is not None:
                    _attach_pairing_strata(train['bags'], pairing_strata)
                if cohort_routing:
                    calibration_bags, calibration_rna, _ = apply_checkpoint_controls(
                        input_contract, routing_calibration['bags'],
                        transform_rna(routing_calibration['rna'], scaler))
                    routing_report.update(model.calibrate_cohort(
                        calibration_bags, calibration_rna,
                        args.patch_chunk_size, args.patient_batch_size, seed=args.seed, rna_noise=cfg.rna_noise,
                        rna_mask=scaler['rna_mask'], blocks=routing_blocks))
                fixed_views = collect_three_branch_reference(
                    model, train['bags'], normalized, args.patch_chunk_size, args.patient_batch_size,
                    use_fit_pairing_reference=args.adaptive_three_branch and uses_donor_calibration)
                additive_refit = refit_three_branch_additive(
                    model, fixed_views, labels['train'], censorship['train'], args.alpha_surv)
                if model.uses_projection:
                    projection = fit_three_branch_projection(
                        model, train['bags'], normalized, labels['train'], args.patch_chunk_size,
                        args.patient_batch_size, censorship=torch.from_numpy(censorship['train']),
                        alpha=args.alpha_surv, reference_views=fixed_views)
                    if 'score_direction' in projection:
                        direction = projection['score_direction']
                        pathway = pathway_mapping['pathways'][direction['selected_pathway']]
                        direction['selected_pathway_name'] = pathway['name']
                        direction['selected_pathway_id'] = pathway['id']
                        eligible = direction['active'] and any(item['estimable'] for item in projection['bins'])
                        direction['selection_status'] = 'eligible_for_readout' if eligible else 'candidate_only'
                if controls['three_branch_interaction'] == 'off':
                    with torch.no_grad():
                        inputs = {name: value.to(device) for name, value in fixed_views.items()}
                        nll = float(discrete_nll(model.additive_logits(inputs), labels['train'],
                                                 censorship['train'], args.alpha_surv))
                    frozen_stats = {'stage': stage, 'patients': len(train['ids']), 'train_nll': nll,
                                    'total_loss': nll, 'terms': {}, 'common_skipped': False,
                                    'optimizer_steps': 0, 'closure_evaluations': 0,
                                    'interaction_contribution_abs_mean': 0.}
                else:
                    readout = FrozenHazardReadout(model, fixed_views, labels['train'],
                                                  censorship['train'], args.alpha_surv)
        # The reference redraws the training patch subset at every epoch.
        for bag in train['bags']:
            if stage != 'interaction':
                bag.resample(args.seed*1000+epoch)
            budget_bag = getattr(bag, '_budget', bag)
            sampling_hash.update(json.dumps([bag.patient_id, getattr(budget_bag, '_rows', None)],
                                             separators=(',', ':')).encode('utf-8'))
        if stage == 'interaction':
            batches = [torch.arange(len(train['ids']))]
        else:
            order = torch.randperm(len(train['ids']), generator=order_generator)
            batches = patient_batches(order, args.patient_batch_size, tail_minimum)
        for indices in batches:
            sampling_hash.update(json.dumps([train['ids'][i] for i in indices.tolist()],
                                             separators=(',', ':')).encode('utf-8'))
        total, patients, skipped, auxiliary_batches = 0.0, 0, 0, []
        optimizer_steps = 0
        term_sums = {}
        term_counts = {}
        diagnostic_sums = {}
        for indices in batches:
            if stage == 'interaction':
                stats = frozen_stats if readout is None else readout.step()
                optimizer_steps = stats['optimizer_steps']
            else:
                optimizer.zero_grad(set_to_none=True)
                # numpy returns a scalar instead of a one element array when a
                # single index is used, and torch.from_numpy rejects a scalar.
                # A single patient tail batch therefore needs an explicit
                # reshape.  The batch partition itself is unchanged, so the
                # sampling order and the number of optimizer steps stay the
                # same as in the validated reference run.
                censorship_batch = np.asarray(censorship['train'])[indices.numpy()]
                batch = {'bags': [train['bags'][i] for i in indices.tolist()],
                         'rna': normalized[indices].to(device),
                         'time': train['time'][indices].to(device), 'event': train['event'][indices].to(device),
                         'rna_mask': scaler['rna_mask'], 'label': labels['train'][indices],
                         'censorship': torch.from_numpy(censorship_batch).float()}
                if args.dense_transformer:
                    loss, stats = dense_transformer_objective(
                        model, batch, cfg, args.patch_chunk_size, args.seed*1000+epoch, epoch,
                        survival_loss=survival_loss, alignment_weight=controls['three_branch_alignment'],
                        dense_weight=controls['dense_token_ssl_weight'])
                elif args.adaptive_three_branch:
                    loss, stats = adaptive_three_branch_objective(
                        model, batch, cfg, args.patch_chunk_size, args.seed*1000+epoch,
                        survival_loss=survival_loss, alignment_weight=controls['three_branch_alignment'])
                elif args.three_branch:
                    loss, stats = three_branch_objective(
                        model, batch, cfg, args.patch_chunk_size, args.seed*1000+epoch,
                        survival_loss=survival_loss, alignment_weight=controls['three_branch_alignment'],
                        stage=stage)
                elif args.legacy_architecture:
                    loss, stats = pathway_objective(model, batch, None, cfg, args.patch_chunk_size,
                                                    'feature_noise', args.seed*1000+epoch,
                                                    survival_loss=survival_loss)
                else:
                    loss, stats = dense_pathway_objective(model, batch, cfg, args.patch_chunk_size,
                                                          args.seed*1000+epoch, epoch, survival_loss=survival_loss)
                    if controls['is_full_reference'] and stats['common_skipped']:
                        raise FloatingPointError('Full common auxiliary degenerated; refuse silent loss disabling')
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise FloatingPointError('Nonfinite parity parameter gradient')
                optimizer.step()
                optimizer_steps += 1
            if not args.legacy_architecture:
                auxiliary_batches.append(stats)
            total += float(stats['train_nll'])*len(indices)
            patients += len(indices)
            skipped += int(bool(stats['common_skipped']))
            for name, value in stats['terms'].items():
                if value is None:
                    continue
                term_sums[name] = term_sums.get(name, 0.0) + float(value)
                term_counts[name] = term_counts.get(name, 0) + 1
            for name, diagnostic in stats.get('pathway_diagnostics', {}).items():
                if not isinstance(diagnostic, dict):
                    continue
                for key, value in diagnostic.items():
                    if not isinstance(value, (int, float)) or isinstance(value, bool):
                        continue
                    bucket = diagnostic_sums.setdefault(name, {})
                    bucket[key] = bucket.get(key, 0.0) + float(value)
        if stage != 'interaction' and optimizer_steps:
            scheduler.step()
        if uses_donor_calibration:
            model.pairing_reference.refresh(model.pathways, model.local_rna_projector)
        validation_metrics = _evaluate(model, validation, validation_normalized, labels['val'],
                                       censorship['val'], edges, args.patch_chunk_size,
                                       args.n_bins, train_time, train_event, val_time,
                                       val_event, args.alpha_surv)
        record = {'epoch': epoch, 'train_nll': total/max(1, patients),
                  'patient_batches': [len(indices) for indices in batches],
                  'optimizer_steps': optimizer_steps,
                  'training_sampling_sha256': sampling_hash.hexdigest(),
                  'auxiliary_batches': auxiliary_batches,
                  'common_skipped_batches': skipped,
                  'seconds': time.perf_counter()-epoch_start, **validation_metrics}
        if three_branch:
            record['training_stage'] = stage
            record['eligible_for_best_checkpoint'] = stage != 'representation'
            if stage == 'interaction':
                record['closure_evaluations'] = stats['closure_evaluations']
                record['interaction_contribution_abs_mean'] = stats['interaction_contribution_abs_mean']
        if args.adaptive_three_branch and stage == 'representation':
            record['hsic_skipped_batches'] = sum(batch['hsic_skipped'] for batch in auxiliary_batches)
        if term_sums:
            record['auxiliary_terms'] = {
                name: {'mean': term_sums[name]/term_counts[name], 'batches': term_counts[name]}
                for name in sorted(term_sums)}
        if diagnostic_sums:
            record['pathway_diagnostics'] = {
                name: {key: value/max(1, term_counts.get(name, 1)) for key, value in sorted(bucket.items())}
                for name, bucket in sorted(diagnostic_sums.items())}
        record['matching_normalized_entropy_mean'] = _finite_or_none(
            stats.get('matching_normalized_entropy_mean'))
        record['interaction_abs_mean'] = _finite_or_none(stats.get('interaction_abs_mean'))
        history.append(record)
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)
        if (stage != 'representation' and validation_metrics['c_index'] is not None
                and validation_metrics['c_index'] > best_cindex):
            best_cindex = validation_metrics['c_index']
            best_epoch = epoch
            best = {key: value.detach().clone() for key, value in model.state_dict().items()}
    if best is None:
        raise RuntimeError('No validation C-index could be computed for any eligible epoch')
    last_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    last_survival = discrete_survival(_predict(model, validation, validation_normalized,
                                               args.patch_chunk_size)).numpy()
    screened = None
    if args.dense_screen_pathways is not None:
        fit_evidence = _budget(cohort['train'], args.num_patches, 'eval', seed=0)
        fit_evidence['bags'], fit_rna, _ = apply_checkpoint_controls(
            input_contract, fit_evidence['bags'], transform_rna(fit_evidence['rna'], scaler))
        _attach_pairing_strata(fit_evidence['bags'], pairing_strata)
        screened = _fit_screened_checkpoint(
            model, fit_evidence['bags'], fit_rna, labels['train'], torch.from_numpy(censorship['train']),
            args.patch_chunk_size, args.dense_screen_pathways, args.seed)
        screened.update(model_fit_ids_sha256=calibration['model_fit_ids_sha256'], source_epoch=args.epochs)
    model.load_state_dict(best, strict=True)
    final = _evaluate(model, validation, validation_normalized, labels['val'],
                      censorship['val'], edges, args.patch_chunk_size, args.n_bins,
                      train_time, train_event, val_time, val_event, args.alpha_surv)

    destination.mkdir(parents=True, exist_ok=False)
    architecture = model_class.__name__
    checkpoint = {'architecture': architecture, 'model_state': model.state_dict(),
                **input_contract,
                'survival_reference_sha256': sha256_file(args.survival_reference),
                'model_kwargs': model_kwargs, 'pathway_mapping': pathway_mapping,
                'rna_mean': scaler['rna_mean'], 'rna_scale': scaler['rna_scale'],
                'rna_mask': scaler['rna_mask'], 'rna_train_std': scaler['rna_train_std'],
                'rna_preprocessing': scaler['rna_preprocessing'],
                'bin_edges': [_json_float(x) for x in edges], 'config': asdict(cfg),
                'manifest_sha256': manifest_sha256, 'cohort_input_sha256': cohort_hash,
                'epoch': best_epoch, 'selection': 'best'}
    if calibration is not None:
        checkpoint.update(dense_calibration_protocol=calibration, endpoint=args.endpoint,
                          time_unit=args.time_unit, alpha_surv=args.alpha_surv,
                          training_sampling_sha256=sampling_hash.hexdigest())
    if three_branch:
        checkpoint['three_branch_projection'] = projection
        checkpoint['three_branch_additive_refit'] = additive_refit
        checkpoint['training_stage'] = stage
    torch.save(checkpoint, destination/'checkpoint.pt')  # Historical alias remains the selected checkpoint.
    torch.save(checkpoint, destination/'checkpoint_best.pt')
    last_checkpoint = {**checkpoint, 'model_state': last_state, 'epoch': args.epochs, 'selection': 'last'}
    torch.save(last_checkpoint, destination/'checkpoint_last.pt')
    if screened is not None:
        torch.save({**last_checkpoint, 'dense_screened_calibration': screened},
                   destination/'checkpoint_screened_last.pt')
    with (destination/'val_predictions.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['patient_id', 'risk', 'bin_label']+[f'survival_bin_{k}'
                                                             for k in range(args.n_bins)])
        if args.adaptive_three_branch:
            logits, partition = _predict_adaptive_three(
                model, validation['bags'], validation_normalized, args.patch_chunk_size)
            _write_validation_partition(destination/'val_partition.csv', validation['ids'],
                                        pathway_mapping['pathways'], partition)
        else:
            logits = _predict(model, validation, validation_normalized, args.patch_chunk_size)
        survival = discrete_survival(logits).numpy()
        writer.writerows([identity, float(risk), int(label)]+[float(x) for x in row]
                         for identity, risk, label, row in zip(validation['ids'],
                                                              dct_risk(survival),
                                                              labels['val'].numpy(), survival))
    (destination/'val_predictions_best.csv').write_bytes((destination/'val_predictions.csv').read_bytes())
    with (destination/'val_predictions_last.csv').open('x', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['patient_id', 'risk', 'bin_label']+[f'survival_bin_{k}' for k in range(args.n_bins)])
        writer.writerows([identity, float(risk), int(label), *map(float, row)]
                         for identity, risk, label, row in zip(validation['ids'], dct_risk(last_survival),
                                                              labels['val'].numpy(), last_survival))
    report = {
        'status': 'research_only',
        'controls': controls,
        'input_replay': replay,
        'loss_version': DISCRETE_NLL_VERSION,
        'training_sampling_sha256': sampling_hash.hexdigest(),
        'optimizer_steps': sum(row['optimizer_steps'] for row in history),
        'protocol': parity_report_protocol(edges, args.num_patches, args.endpoint,
                                            args.split_name, args.n_bins),
        'architecture': architecture,
        'conventions_changed_against_the_main_pipeline': [
            'discrete-time likelihood over train-only quantile bins instead of the continuous likelihood',
            'a fixed patch budget with the reference sampling rule instead of the complete bag',
            'checkpoint selection by the validation C-index peak instead of the validation NLL minimum',
            'the reference risk and metric conventions',
        ],
        'endpoint': args.endpoint, 'time_unit': args.time_unit,
        'manifest_sha256': manifest_sha256, 'cohort_input_sha256': cohort_hash,
        'survival_reference_sha256': sha256_file(args.survival_reference),
        'pathway_mapping': pathway_mapping, 'rna_preprocessing': scaler['rna_preprocessing'],
        'model_kwargs': model_kwargs, 'config': asdict(cfg),
        'effective_loss_weights': ({'survival': 1., 'representation_alignment': controls['three_branch_alignment']}
                                   if three_branch else
                                   {**effective_weights(cfg), **(dense_weights(cfg, cfg.dense_warmup_epochs)
                                                                if not args.legacy_architecture else {})}),
        'minimum_patient_batch': minimum,
        'batch_tail_minimum': tail_minimum,
        'patient_batch_size': args.patient_batch_size, 'patch_chunk_size': args.patch_chunk_size,
        'alpha_surv': args.alpha_surv, 'n_bins': args.n_bins, 'num_patches': args.num_patches,
        'bin_edges': [_json_float(x) for x in edges],
        'patients': {'train': len(train['ids']), 'val': len(validation['ids'])},
        'events': {'train': int(train_event.sum()), 'val': int(val_event.sum())},
        'patches_available': {'train': int(sum(b._source.n_patches for b in train['bags'])),
                               'val': int(sum(b._source.n_patches for b in validation['bags']))},
        'patches_padded': {'train': int(sum(b.padding for b in train['bags'])),
                           'val': int(sum(b.padding for b in validation['bags']))},
        'best_epoch': best_epoch, 'best_validation_c_index': best_cindex,
        'last_epoch': args.epochs, 'last_validation': {key: history[-1][key] for key in final},
        'selected_checkpoint_validation': final,
        'final_validation_semantics': 'Historical alias of selected best checkpoint, not last epoch',
        'final_validation': final, 'history': history,
        'runtime': {'python': platform.python_version(), 'torch': torch.__version__,
                    'device': args.device, 'wall_seconds': time.perf_counter()-started},
    }
    if decomposition != 'fixed':
        report['dense_decomposition'] = model.adaptation_metadata()
    if args.adaptive_three_branch:
        counts = partition['common_dimensions']
        uses_pairing = getattr(model, 'uses_donor_pairing', True)
        report['adaptive_partition'] = {
            'validation_artifact': 'val_partition.csv',
            'checkpoint_epoch': best_epoch,
            'counts_by_dimension': torch.bincount(counts.flatten(), minlength=model.local_dim).tolist(),
            'mean_common_fraction': counts.double().mean().item() / model.local_dim,
            'unsupported_patient_count': int((partition['pairing_reference_count'] == 0).sum()) if uses_pairing else None,
        }
        if args.dense_transformer and uses_pairing:
            supported = (partition['pairing_reference_count'] > 0)[:, None]
            opened = partition['pairing_gate'] > 0
            report['adaptive_partition'].update(
                pathway_entries=counts.numel(),
                with_reference_gate_closed=int((supported & ~opened).sum()),
                positive_gate=int(opened.sum()),
                positive_gate_no_common=int((opened & (counts == 0)).sum()),
                common_with_zero_gate=int((~opened & (counts > 0)).sum()))
        if cohort_routing:
            changed = partition['common_mask'] ^ (torch.arange(model.local_dim) < model.fixed_common_dim)
            report['adaptive_partition'].update(
                validation_coordinate_change_fraction=changed.float().mean().item(),
                validation_pathway_change_fraction=changed.any(dim=-1).float().mean().item())
    if routing_report is not None:
        report['dense_cohort_calibration'] = routing_report
    if calibration is not None:
        report['dense_calibration_protocol'] = calibration
    if screened is not None:
        report['dense_screened'] = {'checkpoint': 'checkpoint_screened_last.pt',
                                    'source_epoch': args.epochs,
                                    'pathway_indices': screened['selected'].tolist(),
                                    'score_permutation_pathway_indices': screened['permuted_selected'].tolist(),
                                    'readout_outcome_split': 'model_fit',
                                    'outcome_likelihood_alpha': 0.}
    if three_branch:
        report['three_branch_projection'] = projection
        report['three_branch_additive_refit'] = additive_refit
        report['training_views'] = {
            'cache_source': cache_source, 'pathology': controls['three_branch_path_views'],
            'rna': 'independent Gaussian noise on active genes in the two views',
        }
        if stage == 'direct':
            report['optimizer_steps_scope'] = 'joint AdamW updates across all training epochs'
            report['interaction_training'] = {'optimizer': 'joint AdamW',
                                              'batch_size': args.patient_batch_size,
                                              'training_rows': 'patch subset resampled each epoch'}
            report['best_selection_rule'] = 'highest validation C-index among all training epochs; earliest tie'
            report['training_views'].update(
                views_enabled_during_training=controls['three_branch_alignment'] > 0.,
                validation='reference-only with evenly spaced real patch rows')
        else:
            report['optimizer_steps_scope'] = 'per-epoch optimizer steps; stage-transition additive refit iterations reported separately'
            report['interaction_training'] = {
                'optimizer': 'none' if readout is None else 'full-fold float64 L-BFGS, strong Wolfe line search',
                'ridge': None if readout is None else readout.ridge,
                'batch_size': len(train['ids']), 'training_rows': 'fixed evaluation patch budget',
                'optimizer_steps': 'count of epochs in which readout weights changed',
            }
            report['best_selection_rule'] = 'highest validation C-index among interaction-stage epochs; earliest tie'
            report['training_views'].update(
                views_enabled_in_stage_one=(controls['three_branch_alignment'] > 0.
                                            or controls.get('dense_token_ssl_weight', 0.) > 0.),
                stage_two_and_validation=('reference and distinct A/B on the same evenly spaced rows'
                                          if cohort_routing else 'reference-only with evenly spaced real patch rows'))
            if args.dense_transformer:
                report['training_views']['distinct_d4_training_cache_verified'] = True
        report['protocol']['selection'] = report['best_selection_rule']
    with (destination/'report.json').open('w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
    print(f'Parity output written to {destination}; best_epoch={best_epoch}')


def _fit_screened_checkpoint(model, bags, normalized_rna, labels, censorship, chunk_size, count, seed):
    model.eval()
    reference = model.pairing_reference
    reference.train(True)
    names = ('candidate_scores', 'reference_count', 'consensus', 'baseline_logits')
    captured = {name: [] for name in names}
    try:
        with torch.no_grad():
            for row, bag in enumerate(bags):
                output = pathway_stream_forward(
                    model, [bag], normalized_rna[row:row+1], chunk_size,
                    checkpoint_chunks=False, include_pairing_details=True)
                support = output['pairing_support']
                for name in names:
                    captured[name].append(support[name].cpu())
    finally:
        reference.eval()
    scores, reference_count, consensus, baseline = (torch.cat(captured[name]) for name in names)
    strata = [bag.pairing_stratum for bag in bags]
    return fit_screened_readouts(
        scores, reference_count.gt(0), consensus, baseline, labels, censorship, strata, count, seed)


def _predict(model, cohort, normalized_rna, chunk_size, *, return_pairing=False,
             screened_calibration=None, screened_arm='joint'):
    model.eval()
    logits = []
    pairing = {'pairing_reference_count': [], 'pairing_active_pathways': [], 'pairing_mean_gate': []}
    with torch.no_grad():
        for index, bag in enumerate(cohort['bags']):
            rna = normalized_rna[index:index+1]
            if screened_calibration is None:
                output = _logits(model, [bag], rna, chunk_size, return_pairing=return_pairing)
            else:
                details = pathway_stream_forward(model, [bag], rna, chunk_size, checkpoint_chunks=False,
                                                 include_pairing_details=True)['pairing_support']
                paired_logits, gate = screened_logits(
                    details['candidate_scores'], details['reference_count'].gt(0), details['consensus'],
                    details['baseline_logits'], [getattr(bag, 'pairing_stratum', None)],
                    screened_calibration, screened_arm)
                output = (paired_logits, {**details, 'gate': gate}) if return_pairing else paired_logits
            if return_pairing:
                output, support = output
                gate = support['gate']
                pairing['pairing_reference_count'].append(support['reference_count'].cpu())
                pairing['pairing_active_pathways'].append((gate > 0).sum(-1).cpu())
                pairing['pairing_mean_gate'].append(gate.mean(-1).cpu())
            logits.append(output.detach().cpu())
    logits = torch.cat(logits)
    return (logits, {name: torch.cat(rows) for name, rows in pairing.items()}) if return_pairing else logits


def _mismatch_rows(bags, order):
    rows = torch.as_tensor(order, device='cpu')
    expected = torch.arange(len(bags))
    if (rows.shape != expected.shape or rows.dtype == torch.bool or rows.is_floating_point()
            or rows.is_complex() or not torch.equal(rows.long().sort().values, expected)
            or (rows == expected).any() or len({b.patient_id for b in bags}) != len(bags)):
        raise ValueError('Interaction mismatch requires a permutation of distinct patient rows with no fixed points')
    return rows.long()


@torch.no_grad()
def _interaction_mismatch(model, bags, rna, chunk_size, order):
    """Score matched additive branches with only the interaction paired to a different RNA row."""
    rows = _mismatch_rows(bags, order)
    model.eval()
    logits = []
    for index, other in enumerate(rows.tolist()):
        view, = model.extract_view([bags[index]], rna[index:index+1], chunk_size, include_fused=False)
        predicted = model.additive_logits(view)
        if model.interaction_mode != 'off' and bool(model.interaction_active):
            mixed, = model.extract_view([bags[index]], rna[other:other+1], chunk_size, include_fused=False)
            correction = (model.adjusted_joint_logits(mixed) if model.uses_projection
                          else model.raw_joint_logits(mixed))
            predicted = predicted + model.interaction_strength * correction
        logits.append(predicted.cpu())
    return torch.cat(logits)


@torch.no_grad()
def _predict_adaptive_three(model, bags, rna, chunk_size, *, order=None, additive_only=False):
    model.eval()
    views = [model.extract_view([bag], rna[i:i+1], chunk_size, include_fused=False)[0]
             for i, bag in enumerate(bags)]
    order = range(len(bags)) if order is None else _mismatch_rows(bags, order).tolist()
    additive = torch.cat([model.additive_logits(view).cpu() for view in views])
    correction = torch.zeros_like(additive)
    if not additive_only and model.interaction_mode != 'off' and bool(model.interaction_active):
        correction = model.interaction_strength * torch.cat([
            model.adjusted_joint_logits({**view, 'synergy_rna': views[i]['synergy_rna']}).cpu()
            for view, i in zip(views, order)
        ])
    mask = torch.cat([view['common_mask'].cpu() for view in views])
    common_count = mask.sum(-1)
    return additive + correction, {
        'additive_logits': additive, 'interaction_logits': correction,
        'common_mask': mask, 'common_dimensions': common_count,
        'private_dimensions': model.local_dim - common_count,
        'pairing_gate': torch.cat([v['pairing_gate'].cpu() for v in views]),
        'pairing_reference_count': torch.cat([v['pairing_reference_count'].cpu() for v in views]),
    }


def _write_validation_partition(path, identities, pathways, partition):
    mask = partition['common_mask'].tolist()
    count = partition['common_dimensions'].tolist()
    private = partition['private_dimensions'].tolist()
    gates = partition['pairing_gate'].tolist()
    donors = partition['pairing_reference_count'].tolist()
    with path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['patient_id', 'pathway_id', 'pathway_name', 'common_dimensions',
                         'private_dimensions', 'common_mask', 'pairing_gate', 'reference_count'])
        for i, identity in enumerate(identities):
            for j, pathway in enumerate(pathways):
                writer.writerow([identity, pathway['id'], pathway['name'], count[i][j], private[i][j],
                                 ''.join('1' if value else '0' for value in mask[i][j]), gates[i][j], donors[i]])


def predict_parity_checkpoint(checkpoint, cohort, device='cpu', *, interaction_rna_order=None,
                              pairing_strata=None, screened_arm='joint', additive_only=False):
    """Predict hazards and survival from an unbudgeted cohort using saved preprocessing.

    checkpoint is the dictionary returned by torch.load(..., map_location='cpu',
    weights_only=True). The RNA columns must be in the saved ordered-gene schema.
    The cohort supplies bags and a raw RNA matrix, without outcomes. In the
    three-branch model an optional derangement chooses which RNA row feeds
    each patient's interaction branch for a pairing diagnostic. Adaptive
    three-branch snapshots also return their masks, dimension counts, and
    separate logits. additive_only suppresses their interaction correction.
    A stratified Dense snapshot uses the supplied patient-to-stratum mapping;
    missing or unsupported strata use the residual-only local decomposition.
    Stratified inference also returns reference counts and gate summaries.
    Screened Dense snapshots default to their joint readout; screened_arm can
    select a matched readout from the same snapshot for an ablation.
    """
    architectures = {cls.__name__: cls for cls in
                     (PathwayLocalSurvival, DensePathwaySurvival, ThreeBranchDenseSurvival,
                      AdaptiveThreeBranchDenseSurvival, DenseTransformerSurvival)}
    name = checkpoint.get('architecture')
    if name == 'RoutedDenseSurvival':
        from dense_routed_runner import replay_routed
        if screened_arm != 'joint' or pairing_strata is not None:
            raise ValueError('The routed synergy checkpoint uses its saved training-fold donor bank')
        if not cohort['bags'] or len(cohort['bags']) != len(cohort['rna']):
            raise ValueError('Prediction requires one raw RNA row for every patient bag')
        budgeted = _budget(cohort, checkpoint['num_patches'], 'eval', seed=0)
        normalized = transform_rna(cohort['rna'], checkpoint)
        bags, normalized, _ = apply_checkpoint_controls(checkpoint, budgeted['bags'], normalized)
        order = None if interaction_rna_order is None else _mismatch_rows(bags, interaction_rna_order)
        return replay_routed(checkpoint, bags, normalized, device, order=order, additive_only=additive_only)
    if name not in architectures:
        raise ValueError(f'Unknown parity checkpoint architecture: {name!r}')
    adaptive = issubclass(architectures[name], AdaptiveThreeBranchDenseSurvival)
    if interaction_rna_order is not None and not (adaptive or name == 'ThreeBranchDenseSurvival'):
        raise ValueError('Interaction mismatch requires a three-branch checkpoint')
    if additive_only and not adaptive:
        raise ValueError('additive_only requires an adaptive three-branch checkpoint')
    if not cohort['bags'] or len(cohort['bags']) != len(cohort['rna']):
        raise ValueError('Prediction requires one raw RNA row for every patient bag')
    model = architectures[name](**checkpoint['model_kwargs']).to(device)
    model.load_state_dict(checkpoint['model_state'], strict=True)
    budgeted = _budget(cohort, checkpoint['num_patches'], 'eval', seed=0)
    normalized = transform_rna(cohort['rna'], checkpoint)
    budgeted['bags'], normalized, _ = apply_checkpoint_controls(checkpoint, budgeted['bags'], normalized)
    if pairing_strata is not None:
        _attach_pairing_strata(budgeted['bags'], pairing_strata)
    chunk_size = checkpoint['patch_chunk_size']
    pairing = {}
    reference = getattr(model, 'pairing_reference', None)
    screened_calibration = checkpoint.get('dense_screened_calibration')
    if screened_calibration is not None:
        protocol = checkpoint.get('dense_calibration_protocol', {})
        if (reference is None or not reference.stratified or checkpoint.get('selection') != 'last'
                or screened_calibration['source_epoch'] != checkpoint.get('epoch')
                or screened_calibration['model_fit_ids_sha256'] != protocol.get('model_fit_ids_sha256')):
            raise ValueError('A screened snapshot must match the last-epoch stratified Dense backbone and fit split')
    if screened_calibration is None and screened_arm != 'joint':
        raise ValueError('A screened readout can only be selected on a screened checkpoint')
    if adaptive:
        logits, pairing = _predict_adaptive_three(model, budgeted['bags'], normalized, chunk_size,
                                                 order=interaction_rna_order, additive_only=additive_only)
    elif interaction_rna_order is None:
        if reference is not None and reference.stratified:
            logits, pairing = _predict(model, budgeted, normalized, chunk_size, return_pairing=True,
                                       screened_calibration=screened_calibration, screened_arm=screened_arm)
        else:
            logits = _predict(model, budgeted, normalized, chunk_size)
    else:
        logits = _interaction_mismatch(model, budgeted['bags'], normalized, chunk_size, interaction_rna_order)
    survival = discrete_survival(logits)
    return {'logits': logits, 'hazards': torch.sigmoid(logits), 'survival': survival,
            'risk': dct_risk(survival.numpy()), **pairing}


def _evaluate(model, cohort, normalized_rna, labels, censorship, edges, chunk_size, n_bins,
              train_time, train_event, val_time, val_event, alpha=.5):
    """Validation metrics with the censoring reference fitted on the training rows."""
    model.eval()
    logits = _predict(model, cohort, normalized_rna, chunk_size)
    survival = discrete_survival(logits).numpy()
    metrics = parity_metrics(train_time, train_event, val_time, val_event, survival, edges)
    from cancer_parity_audit import audit_parity_metrics
    metrics['finite_edge_audit'] = audit_parity_metrics(train_time, train_event, val_time, val_event, survival, edges)
    metrics['validation_nll'] = float(discrete_nll(
        logits, torch.from_numpy(np.asarray(labels)), torch.from_numpy(np.asarray(censorship)),
        alpha=alpha).item())
    return metrics


if __name__ == '__main__':
    main()
