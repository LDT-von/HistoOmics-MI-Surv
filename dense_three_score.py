"""Fit a rank-one pathway interaction from the training survival score."""
import math

import torch
from torch import nn

from cancer_parity import discrete_nll


def _training_score(basis, offset, labels, censorship, alpha):
    """Adjoint of the existing within-risk-set residualization, pooled across bins."""
    if (offset.ndim != 2 or min(offset.shape) < 1 or not offset.is_floating_point() or
            basis.ndim != 2 or len(basis) != len(offset) or not basis.is_floating_point() or
            not torch.isfinite(basis).all()):
        raise ValueError('Expected aligned additive basis and hazard-offset matrices')
    n, bins = offset.shape
    with torch.inference_mode(False), torch.enable_grad():
        logits = offset.detach().to(device='cpu', dtype=torch.float64).clone().requires_grad_()
        loss = discrete_nll(logits, labels, censorship, alpha, reduction='sum')
        score = -torch.autograd.grad(loss, logits)[0]
    labels = torch.as_tensor(labels, device='cpu').reshape(-1)
    censorship = torch.as_tensor(censorship, device='cpu').reshape(-1).double()
    weights = 1 - alpha * censorship
    design = torch.cat((torch.ones(n, 1, dtype=torch.float64), basis.detach().cpu().double()), dim=1)
    adjusted = torch.zeros_like(score)
    diagnostics = []
    for k in range(bins):
        valid = (labels >= k) & (weights > 0)
        count = int(valid.sum())
        rank = 0
        if count:
            root_w = weights[valid].sqrt()
            u, singular, _ = torch.linalg.svd(root_w[:, None] * design[valid], full_matrices=False)
            rank = int((singular > singular[0] * 1e-6).sum())
            if count > rank:
                # For P = W^(-1/2) U U' W^(1/2), apply (I - P)' to the
                # likelihood score. Using (I - P) here would misweight censoring.
                u = u[:, :rank]
                standardized = score[valid, k] / root_w
                adjusted[valid, k] = root_w * (standardized - u @ (u.T @ standardized))
        diagnostics.append({'positive_weight_patients': count, 'rank': rank})
    return adjusted.sum(dim=1), diagnostics


def _whiten(values):
    # Center the differences to preserve exactly constant columns under summation.
    differences = values - values[0]
    mean_difference = differences.mean(0)
    mean = values[0] + mean_difference
    centered = differences - mean_difference
    covariance = centered.T @ centered / len(centered)
    eig, vec = torch.linalg.eigh(covariance)
    ridge = (0.1 * covariance.diagonal().mean()).clamp_min(1e-12)
    transform = (vec * (eig.clamp_min(0) + ridge).rsqrt()) @ vec.T
    return centered @ transform, mean, transform


class SurvivalScoreInteraction(nn.Module):
    """An outcome-guided rank-one product of two MIIB pathway token streams.

    Fitting works on training patients in float64. Inference uses only the two
    selected token vectors, their fitted means, and the two frozen directions.
    """

    def __init__(self, pathways, hidden):
        super().__init__()
        if type(pathways) is not int or type(hidden) is not int or min(pathways, hidden) < 1:
            raise ValueError('Expected positive pathway count and hidden dimension')
        self.pathways, self.hidden = pathways, hidden
        self.register_buffer('active', torch.tensor(False))
        self.register_buffer('selected_pathway', torch.tensor(0, dtype=torch.long))
        for name in ('path_mean', 'rna_mean', 'path_direction', 'rna_direction'):
            self.register_buffer(name, torch.zeros(hidden, dtype=torch.float64))

    def _validate(self, path, rna):
        if (path.ndim != 3 or path.shape != rna.shape or path.shape[1:] != (self.pathways, self.hidden)
                or len(path) < 1 or not path.is_floating_point() or not rna.is_floating_point()
                or path.device != rna.device):
            raise ValueError('Expected paired floating-point patient-by-pathway-by-hidden tensors')

    def forward(self, path, rna):
        self._validate(path, rna)
        j = int(self.selected_pathway)
        p = path[:, j].double() - self.path_mean.to(path.device)
        g = rna[:, j].double() - self.rna_mean.to(rna.device)
        if not torch.isfinite(p).all() or not torch.isfinite(g).all():
            raise ValueError('Nonfinite selected pathway tokens')
        product = (p @ self.path_direction.to(path.device)) * (g @ self.rna_direction.to(rna.device))
        return torch.where(self.active.to(path.device), product, 0.).to(path.dtype)[:, None]

    @torch.no_grad()
    def fit(self, path, rna, basis, offset, labels, censorship, alpha, *, screen=True):
        self._validate(path, rna)
        if type(screen) is not bool or len(path) != len(offset):
            raise ValueError('Invalid screening flag or number of training patients')
        score, bins = _training_score(basis, offset, labels, censorship, alpha)
        info = self._fit_direction(path, rna, score, screen)
        return dict(info, source='survival_score', score_rms=score.square().mean().sqrt().item(),
                    risk_set_bins=bins)

    @torch.no_grad()
    def fit_covariance(self, path, rna):
        """Label-free rank-matched control using ordinary paired cross-covariance."""
        self._validate(path, rna)
        score = torch.ones(len(path), dtype=torch.float64)
        info = self._fit_direction(path, rna, score, screen=False)
        return dict(info, source='cross_covariance', score_rms=None, risk_set_bins=None)

    def _fit_direction(self, path, rna, score, screen):
        if not torch.isfinite(path).all() or not torch.isfinite(rna).all() or not torch.isfinite(score).all():
            raise ValueError('Nonfinite pathway tokens or patient scores')
        n = len(path)
        count = 31 if screen else 0
        seed = 1701
        generator = torch.Generator().manual_seed(seed)
        null_scores = [score[torch.randperm(n, generator=generator)] for _ in range(count)]
        null_max = torch.zeros(count, dtype=torch.float64)
        best_norm = -1.
        for j in range(self.pathways):
            x, mx, wx = _whiten(path[:, j].detach().cpu().double())
            y, my, wy = _whiten(rna[:, j].detach().cpu().double())
            moment = (x.T @ (score[:, None] * y)) / n
            left, singular, right_t = torch.linalg.svd(moment, full_matrices=False)
            value = singular[0].item()
            if value > best_norm:
                best_norm, best_index = value, j
                best_vectors = (mx, my, wx @ left[:, 0], wy @ right_t[0])
            for start in range(0, count, 4):
                shuffled = torch.stack(null_scores[start:start + 4])
                moments = x.T @ (shuffled[:, :, None] * y) / n
                norms = torch.linalg.svdvals(moments)[:, 0]
                block = null_max[start:start + len(shuffled)]
                block.copy_(torch.maximum(block, norms))
        if not math.isfinite(best_norm) or not torch.isfinite(null_max).all():
            raise FloatingPointError('Nonfinite pathway scores')
        fraction = (1 + int((null_max >= best_norm).sum())) / (1 + count) if screen else None
        active = best_norm > 1e-12 and (not screen or fraction <= .05)
        # Commit only after every pathway and shuffled score has been evaluated.
        for target, value in zip((self.path_mean, self.rna_mean, self.path_direction, self.rna_direction),
                                 best_vectors):
            target.copy_(value)
        self.selected_pathway.fill_(best_index)
        self.active.fill_(active)
        return {'active': active, 'selected_pathway': best_index, 'observed_spectral_norm': best_norm,
                'screening_fraction': fraction, 'permutations': count, 'screening_seed': seed if screen else None,
                'largest_shuffled_norm': null_max.max().item() if screen else None,
                'training_patients': n, 'pathways': self.pathways, 'ridge_relative': .1,
                'ridge_floor': 1e-12, 'singular_relative_cutoff': 1e-6}
