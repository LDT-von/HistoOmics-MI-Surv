"""Fit-only pathway screening and shared-feature readout on frozen Dense evidence."""

import torch
from torch import nn
from torch.nn import functional as F

from cancer_parity import discrete_nll
from dense_pairing import excess_gate


SCREENED_ARMS = ('joint', 'pathwaywise', 'full_pathwaywise', 'constant', 'permuted_outcome_joint')


def _check_evidence(scores, eligible, consensus, baseline, strata):
    if (scores.ndim != 3 or scores.shape[1] < 2 or consensus.ndim != 3 or baseline.ndim != 2
            or eligible.shape != (len(scores),) or eligible.dtype != torch.bool
            or consensus.shape[:2] != (len(scores), scores.shape[-1])
            or len(baseline) != len(strata) or len(baseline) != len(scores)):
        raise ValueError('Incompatible frozen Dense pairing evidence')
    if any(not values.isfinite().all() for values in (scores, consensus, baseline)):
        raise ValueError('Frozen Dense pairing evidence must be finite')


def _rows_by_stratum(strata, eligible):
    groups = {}
    for row, stratum in enumerate(strata):
        if isinstance(stratum, str) and stratum:
            groups.setdefault(stratum, []).append(row)
    for stratum, indices in groups.items():
        rows = torch.tensor(indices, device=eligible.device)
        rows = rows[eligible[rows]]
        if len(rows):
            yield stratum, rows


def _local_gate(scores, eligible):
    donors = eligible[:, None].expand(-1, scores.shape[1] - 1)
    return excess_gate(scores[:, 0], scores[:, 1:], donors)[0]


def _select(consensus, gate, patient_scores, count):
    features = (consensus * gate[..., None]).double()
    features = (features - features.mean(0)) / features.std(0, unbiased=False).clamp_min(1e-6)
    direction = torch.einsum('npc,nt->pct', features, patient_scores)
    scores = direction.flatten(1).norm(dim=1)
    # A tie, including a never-opened pathway, resolves in original pathway order.
    return scores.argsort(descending=True, stable=True)[:count]


def _joint_gate(scores, scale):
    # The location uses every candidate, the scale was learned on the fit cohort.
    center = scores.median(dim=1, keepdim=True).values
    standardized = (scores - center) / scale
    background = standardized[:, 1:].amax(dim=(1, 2))
    margin = ((standardized[:, 0] - background[:, None]) * scale - 1e-6).clamp_min(0)
    return margin / (margin + .05)


def _gate_for_arm(scores, eligible, strata, calibration, arm):
    if arm == 'full_pathwaywise':
        return _local_gate(scores, eligible)
    group_scales = calibration['scales']
    selected = calibration['permuted_selected' if arm == 'permuted_outcome_joint' else 'selected'].to(scores.device)
    gate = scores.new_zeros(len(scores), scores.shape[-1])
    if arm == 'pathwaywise':
        gate[:, selected] = _local_gate(scores[:, :, selected], eligible)
        return gate
    for stratum, rows in _rows_by_stratum(strata, eligible):
        if stratum not in group_scales:
            continue
        if arm == 'constant':
            values = calibration['constant'][stratum].to(scores)
        else:
            values = _joint_gate(scores[rows][:, :, selected], group_scales[stratum].to(scores)[selected])
        gate[rows[:, None], selected] = values
    return gate


def _common_features(consensus, gate):
    return (consensus * gate[..., None]).mean(dim=1).double()


def _fit_residual(features, baseline, labels, censorship, ridge):
    scale = features.std(0, unbiased=False).clamp_min(1e-6)
    inputs = features / scale
    coefficient = nn.Parameter(inputs.new_zeros((baseline.shape[1], features.shape[1])))
    opt = torch.optim.LBFGS([coefficient], max_iter=60, tolerance_grad=1e-9, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        logits = baseline + F.linear(inputs, coefficient)
        loss = discrete_nll(logits, labels, censorship, alpha=0.) + ridge * coefficient.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return {'coefficient': coefficient.detach().cpu(), 'scale': scale.cpu()}


def fit_screened_readouts(fit_scores, fit_eligible, consensus, baseline_logits, labels, censorship, strata,
                         count, seed=0, *, ridge=.003):
    """Return a portable calibration snapshot using only model-fit examples and their fit donors."""
    _check_evidence(fit_scores, fit_eligible, consensus, baseline_logits, strata)
    if (type(count) is not int or not 1 <= count <= fit_scores.shape[-1]
            or labels.shape != (len(fit_scores),) or censorship.shape != labels.shape
            or ridge <= 0):
        raise ValueError('Expected a positive pathway budget and ridge with one outcome per fit patient')
    fit_scores, consensus = fit_scores.detach(), consensus.detach()
    baseline = baseline_logits.detach().double()
    local = _local_gate(fit_scores, fit_eligible)
    groups = tuple(_rows_by_stratum(strata, fit_eligible))
    if not groups:
        raise ValueError('No fit strata have a complete same-stratum donor bank')
    with torch.enable_grad():
        logits = baseline.clone().requires_grad_(True)
        loss = -discrete_nll(logits, labels, censorship, alpha=0.)
        patient_scores, = torch.autograd.grad(loss, logits)
        selection = _select(consensus[fit_eligible], local[fit_eligible], patient_scores[fit_eligible], count)
        shuffled = patient_scores.clone()
        rng = torch.Generator(device='cpu').manual_seed(seed)
        for _, rows in groups:
            order = torch.randperm(len(rows), generator=rng).to(rows.device)
            shuffled[rows] = patient_scores[rows[order]]
        permuted_selection = _select(consensus[fit_eligible], local[fit_eligible], shuffled[fit_eligible], count)
        spread = fit_scores[:, 1:].std(dim=1, unbiased=False).clamp_min(1e-6)
        calibration = {
            'selected': selection.cpu(),
            'permuted_selected': permuted_selection.cpu(),
            'reference_size': fit_scores.shape[1] - 1,
            'pathway_count': fit_scores.shape[-1],
            'scales': {stratum: spread[rows].median(dim=0).values.cpu() for stratum, rows in groups},
        }
        fitted_gates = _gate_for_arm(fit_scores, fit_eligible, strata, calibration, 'joint')
        calibration['constant'] = {stratum: fitted_gates[rows][:, selection].mean(0).cpu()
                                   for stratum, rows in groups}
        calibration['weights'] = {
            arm: _fit_residual(_common_features(
                consensus, _gate_for_arm(fit_scores, fit_eligible, strata, calibration, arm)),
                baseline, labels, censorship, ridge)
            for arm in SCREENED_ARMS
        }
    return calibration


def screened_logits(scores, eligible, consensus, baseline_logits, strata, calibration, arm):
    """Predict from a frozen pairing snapshot with one of the capacity-matched readouts."""
    _check_evidence(scores, eligible, consensus, baseline_logits, strata)
    if (arm not in SCREENED_ARMS or scores.shape[1] != calibration['reference_size'] + 1
            or scores.shape[-1] != calibration['pathway_count']):
        raise ValueError('Calibration snapshot does not match the paired features or requested arm')
    gate = _gate_for_arm(scores, eligible, strata, calibration, arm)
    weights = calibration['weights'][arm]
    features = _common_features(consensus, gate)
    residual = F.linear(features / weights['scale'].to(features), weights['coefficient'].to(features))
    return baseline_logits + residual.to(baseline_logits), gate
