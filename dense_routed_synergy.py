"""Residual joint teacher and student on frozen, pre-mask pathway representations."""

import math

import torch
from torch import nn

from dense_adaptive_three_training import _alignment, _kernel_dependence, _HSIC_MIN_PATIENTS
from dense_three_training import _entropy_loss
from dense_transformer import TokenTransformer


DEFAULT_SYNERGY_WEIGHTS = (.05, .005, .0005)


class RoutedSynergy(nn.Module):
    """Joint modality attention with a CLS readout and an additive hazard correction."""

    def __init__(self, hidden, bins, beta=.2):
        super().__init__()
        if hidden < 2 or hidden % 2 or bins < 1 or not math.isfinite(beta):
            raise ValueError('Expected even hidden width, positive bins and finite beta')
        self.attention = TokenTransformer(hidden, contextual=True)
        self.cls = nn.Parameter(torch.empty(1, 1, hidden))
        self.modality = nn.Parameter(torch.empty(2, hidden))
        nn.init.normal_(self.cls, std=.02)
        nn.init.normal_(self.modality, std=.02)
        self.readout = nn.Linear(hidden, bins)
        self.beta = float(beta)

    def initialize_from_fusion(self, fusion):
        """Use a fitted unimodal encoder as the teacher's initialization, without sharing storage."""
        self.attention.load_state_dict(fusion.state_dict())

    def forward(self, path, rna):
        if path.ndim != 3 or path.shape != rna.shape or path.shape[-1] != self.cls.shape[-1]:
            raise ValueError('Expected two matching [patients, pathways, hidden] token tensors')
        tokens = torch.cat((self.cls.expand(len(path), -1, -1),
                            path + self.modality[0], rna + self.modality[1]), dim=1)
        return self.attention(tokens)[:, 0]

    def logits(self, baseline, path, rna):
        if baseline.shape != (len(path), self.readout.out_features):
            raise ValueError('Expected a fixed [patients, bins] hazard offset')
        return baseline + self.beta * self.readout(self(path, rna))


def routed_head_objective(head, batch, *, survival_loss, stage, teacher=None,
                          weights=DEFAULT_SYNERGY_WEIGHTS):
    """Compute trainable head losses using the same frozen patient/augmentation rows for S and F."""
    if stage not in ('teacher', 'student'):
        raise ValueError('Unknown routed head training stage')
    if len(weights) != 3 or any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError('Expected three finite, nonnegative synergy weights')
    align_weight, hsic_weight, entropy_weight = weights
    path, rna = (batch[key].detach() for key in ('path', 'rna'))
    baseline = batch['baseline'].detach()
    if (path.ndim != 4 or path.shape != rna.shape or path.shape[1] not in (1, 3)
            or baseline.shape != (len(path), head.readout.out_features) or len(path) == 0):
        raise ValueError('Expected paired frozen [patients, views, pathways, hidden] tokens and offsets')
    use_views = stage == 'teacher' or any(weights)
    if use_views and path.shape[1] != 3:
        raise ValueError('This objective requires reference and both augmentation views')
    view_count = 3 if use_views else 1
    z = head(path[:, :view_count].flatten(0, 1),
             rna[:, :view_count].flatten(0, 1)).reshape(len(path), view_count, -1)
    if stage == 'teacher':
        logits = baseline[:, None] + head.beta * head.readout(z)
        nll = torch.stack([survival_loss(logits[:, v], batch) for v in range(3)]).mean()
        return nll, {'nll': nll}

    nll = survival_loss(baseline + head.beta * head.readout(z[:, 0]), batch)
    terms = {'nll': nll}
    loss = nll
    if align_weight:
        if teacher is None or teacher is head or teacher.training or any(p.requires_grad for p in teacher.parameters()):
            raise ValueError('Student alignment requires a separate, frozen teacher in eval mode')
        with torch.no_grad():
            f = teacher(path[:, 1:].flatten(0, 1), rna[:, 1:].flatten(0, 1)).reshape(len(z), 2, -1)
        terms['alignment'] = (_alignment(z[:, 1], f[:, 1]) + _alignment(z[:, 2], f[:, 0])) / 2
        loss = loss + align_weight * terms['alignment']
    if hsic_weight:
        terms['hsic'] = torch.stack([
            _kernel_dependence(z[:, v], anchor[:, other].flatten(1))
            for v, other in ((1, 2), (2, 1)) for anchor in (path, rna)
        ]).mean()
        loss = loss + hsic_weight * terms['hsic']
    if entropy_weight:
        terms['entropy'] = ((_entropy_loss(z[:, 1]) + _entropy_loss(z[:, 2])) / 2
                            if len(z) > 1 else z.sum() * 0)
        loss = loss + entropy_weight * terms['entropy']
    return loss, terms


def fit_routed_head(head, batches_for_epoch, *, epochs, lr, survival_loss, stage,
                    teacher=None, weights=DEFAULT_SYNERGY_WEIGHTS, weight_decay=.0005, after_epoch=None):
    """Fit one head. The caller supplies matched, 1-based epoch batches of frozen inputs."""
    if epochs < 1:
        raise ValueError('A routed training stage needs at least one epoch')
    device = head.cls.device
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    head.train()
    history = []
    for epoch in range(1, epochs + 1):
        totals = {}
        patients = batches = hsic_patients = entropy_patients = 0
        for cached in batches_for_epoch(epoch):
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in cached.items()}
            size = len(batch['baseline'])
            optimizer.zero_grad(set_to_none=True)
            loss, terms = routed_head_objective(head, batch, survival_loss=survival_loss,
                                                stage=stage, teacher=teacher, weights=weights)
            if loss.ndim or not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite or nonscalar routed head loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), math.inf, error_if_nonfinite=True)
            optimizer.step()
            for name, value in dict(terms, loss=loss).items():
                totals[name] = totals.get(name, 0.) + value.detach().item() * size
            if 'hsic' in terms and size >= _HSIC_MIN_PATIENTS:
                hsic_patients += size
            if 'entropy' in terms and size >= 2:
                entropy_patients += size
            patients += size
            batches += 1
        if patients == 0:
            raise ValueError('Empty routed head training cohort')
        history.append({'epoch': epoch, 'stage': stage, 'patients': patients, 'batches': batches,
                        'hsic_valid_patients': hsic_patients, 'entropy_valid_patients': entropy_patients,
                        **{key: total / patients for key, total in totals.items()}})
        if after_epoch is not None:
            after_epoch(epoch)
    optimizer.zero_grad(set_to_none=True)
    head.eval()
    if stage == 'teacher':
        head.requires_grad_(False)
    return history
