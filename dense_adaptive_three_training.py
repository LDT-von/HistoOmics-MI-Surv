"""MIIB-inspired two-view learning for the adaptive pathway partition."""

import math

import torch
from torch.nn import functional as F

from dense_three_training import _entropy_loss


_HSIC_MIN_PATIENTS = 3


def _alignment(left, right):
    return 1 - F.cosine_similarity(left, right, dim=-1, eps=1e-4).mean()


def _centered_rbf(features):
    distance = (features[:, None] - features[None, :]).square().sum(-1)
    bandwidth = distance.detach().mean().clamp_min(1e-6)
    kernel = torch.exp(-distance / bandwidth)
    row_mean = kernel.mean(-1, keepdim=True)
    return kernel - row_mean - row_mean.T + kernel.mean()


def _kernel_dependence(left, right):
    """Normalized biased HSIC with one row per patient."""
    if len(left) < _HSIC_MIN_PATIENTS:
        return (left.sum() + right.sum()) * 0
    a, b = _centered_rbf(left), _centered_rbf(right)
    scale = a.norm() * b.norm()
    return ((a * b).sum() / scale.clamp_min(1e-6)).clamp(0, 1)


def _common_pair_terms(path_view, rna_view):
    """Align common tokens and contrast paired patients with common support."""
    path = path_view['common_path_tokens']
    rna = rna_view['common_rna_tokens']
    supported = path_view['common_mask'].any(-1) & rna_view['common_mask'].any(-1)
    mass = supported.sum(-1, keepdim=True).clamp_min(1)
    # Each patient contributes once, regardless of how many of its pathways
    # have a common allocation.
    distances = 1 - F.cosine_similarity(path, rna, dim=-1, eps=1e-4)
    aligned = (distances * supported).sum(-1) / mass.squeeze(-1)
    paired = supported.any(-1)
    alignment = aligned.sum() / paired.sum().clamp_min(1)
    path = (path * supported[..., None]).sum(1) / mass
    rna = (rna * supported[..., None]).sum(1) / mass
    path, rna = path[paired], rna[paired]
    if len(path) < 2:
        return alignment, (path.sum() + rna.sum()) * 0
    similarity = (F.normalize(path, dim=-1, eps=1e-4)
                  @ F.normalize(rna, dim=-1, eps=1e-4).T) / .2
    correct = torch.arange(len(path), device=path.device)
    contrast = (F.cross_entropy(similarity, correct)
                + F.cross_entropy(similarity.T, correct)) / (2 * math.log(len(path)))
    return alignment, contrast


def adaptive_miib_losses(a, b):
    """Compute the three auxiliary terms on aligned augmentation views."""
    if len(a['joint']) < 2 or a['joint'].shape != b['joint'].shape:
        raise ValueError('Adaptive MIIB requires two aligned views of at least two patients')

    modalities = ('path', 'rna')
    modality_a = [torch.cat((a[f'common_{m}'], a[f'private_{m}']), dim=-1) for m in modalities]
    modality_b = [torch.cat((b[f'common_{m}'], b[f'private_{m}']), dim=-1) for m in modalities]
    repeatability = torch.stack([_alignment(left, right)
                                 for left, right in zip(modality_a, modality_b)]).mean()
    private_dependence = (_kernel_dependence(a['private_path'], b['private_rna'])
                          + _kernel_dependence(b['private_path'], a['private_rna'])) / 2
    modality_entropy = torch.stack([_entropy_loss(x) for x in modality_a + modality_b]).mean()
    ms = repeatability + .1 * private_dependence + .01 * modality_entropy

    ab_common, ab_contrast = _common_pair_terms(a, b)
    ba_common, ba_contrast = _common_pair_terms(b, a)
    common = (ab_common + ba_common) / 2
    contrast = (ab_contrast + ba_contrast) / 2
    fusion_alignment = _alignment(a['fused'], b['fused'])
    fusion_entropy = (_entropy_loss(a['fused']) + _entropy_loss(b['fused'])) / 2
    mf = common + fusion_alignment + .1 * contrast + .01 * fusion_entropy

    joint_alignment = (_alignment(a['joint'], b['fused']) + _alignment(b['joint'], a['fused'])) / 2
    marginal_dependence = torch.stack([
        _kernel_dependence(current['joint'], other[f'unimodal_{m}'])
        for current, other in ((a, b), (b, a)) for m in modalities
    ]).mean()
    joint_entropy = (_entropy_loss(a['joint']) + _entropy_loss(b['joint'])) / 2
    synergy = joint_alignment + .1 * marginal_dependence + .01 * joint_entropy

    terms = {
        'miib_ms': ms, 'miib_mf': mf, 'miib_synergy': synergy,
        'modality_view_alignment': repeatability, 'private_kernel_dependence': private_dependence,
        'common_cross_view_alignment': common, 'common_patient_contrast': contrast,
        'fusion_view_alignment': fusion_alignment, 'joint_to_fusion_alignment': joint_alignment,
        'joint_unimodal_kernel_dependence': marginal_dependence,
        'modality_entropy_surrogate': modality_entropy, 'fusion_entropy_surrogate': fusion_entropy,
        'joint_entropy_surrogate': joint_entropy,
    }
    return ms + mf + synergy, terms


def adaptive_three_branch_objective(model, batch, cfg, chunk_size, view_seed, *,
                                    survival_loss, alignment_weight, views=None):
    """Fit the routed common/private risk and optionally train its two-view branches."""
    if not math.isfinite(alignment_weight) or alignment_weight < 0:
        raise ValueError('Adaptive MIIB weight must be finite and nonnegative')
    if views is None:
        views = model.extract_view(
            batch['bags'], batch['rna'], chunk_size, view_seed=view_seed if alignment_weight else None,
            feature_noise=cfg.feature_noise, rna_noise=cfg.rna_noise, rna_mask=batch.get('rna_mask'),
            include_fused='augmented' if alignment_weight else False,
        )
    reference = views[0]
    logits = model.logits(reference)
    nll = survival_loss(logits, batch)
    loss = nll
    terms = {}
    if alignment_weight:
        auxiliary, components = adaptive_miib_losses(views[1], views[2])
        loss = nll + alignment_weight * auxiliary
        terms = {name: value.detach().item() for name, value in components.items()}
        terms['adaptive_miib'] = auxiliary.detach().item()
    if loss.ndim != 0 or not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite or nonscalar adaptive three-branch objective')
    with torch.no_grad():
        allocated = reference['common_count'].float()
        stats = {
            'stage': 'representation', 'patients': len(logits), 'train_nll': nll.detach().item(),
            'terms': terms, 'total_loss': loss.detach().item(), 'common_skipped': False,
            'hsic_skipped': alignment_weight > 0 and len(views[1]['joint']) < _HSIC_MIN_PATIENTS,
            'common_dimensions_mean': allocated.mean().item(),
            'common_dimensions_max': allocated.max().item(),
            'common_inactive_fraction': (allocated == 0).float().mean().item(),
            'interaction_contribution_abs_mean': (logits - model.additive_logits(reference)).abs().mean().item(),
        }
    return loss, stats
