"""Two-view representation learning and train-only projection of hazard interactions."""
import copy
import math

import torch
from torch.nn import functional as F

from cancer_parity import discrete_nll


def _unit(x):
    return F.normalize(x, dim=-1, eps=1e-8)


def _distance(x, y):
    return (1 - (_unit(x) * _unit(y)).sum(-1)).mean()


def _entropy_loss(z):
    """MIIB's detached vMF score gradient, with a float64 solve instead of an inverse."""
    z = _unit(z)
    with torch.no_grad():
        keys = z.detach().double()
        cosine = (keys @ keys.T).clamp(-1, 1)
        distances = (1 - cosine).flatten()
        # Smallest of the largest floor(N^2/2) entries, as in MIIB.
        width = distances.kthvalue(distances.numel() - distances.numel() // 2 + 1).values.clamp_min(.1)
        gram = torch.exp((cosine - 1) / width)
        diagonal = .01 * torch.exp(-1 / width)
        rhs = gram.sum(1, keepdim=True) * keys / width
        gram.diagonal().add_(diagonal)
        score = -torch.linalg.solve(gram, rhs)
    return (score.to(z) * z).sum(-1).mean()


def _cross_correlation(x, y):
    # Columns are normalized across patients, never across patches.
    x = F.normalize(x - x.mean(0), dim=0, eps=1e-4)
    y = F.normalize(y - y.mean(0), dim=0, eps=1e-4)
    return (x.T @ y).square().mean()


def three_branch_alignment(a, b):
    """Symmetric cross-view objective on a batch of paired patients."""
    if len(a['joint']) < 2 or a['joint'].shape != b['joint'].shape:
        raise ValueError('Two aligned views of at least two patients are required')
    common = (_distance(a['common_path'], b['common_rna'])
              + _distance(b['common_path'], a['common_rna'])) / 2
    private = (_distance(a['private_path'], b['private_path'])
               + _distance(a['private_rna'], b['private_rna'])) / 2
    decorrelation = (_cross_correlation(a['private_path'], b['private_rna'])
                     + _cross_correlation(b['private_path'], a['private_rna'])) / 2
    fusion = [_distance(a['fused'], b['fused'])]
    joint = []
    separation = []
    uniformity = []
    for current, other in ((a, b), (b, a)):
        joint.append(_distance(current['joint'], other['fused']))
        for key in ('unimodal_path', 'unimodal_rna'):
            fusion.append(_distance(current[key], other['fused']))
            cosine = (_unit(current[key]) * _unit(current['joint'])).sum(-1)
            separation.append(F.relu(cosine - .1).mean())
        for key in ('fused', 'joint', 'unimodal_path', 'unimodal_rna',
                    'common_path', 'common_rna', 'private_path', 'private_rna'):
            uniformity.append(_entropy_loss(current[key]))
    terms = {'common_alignment': common, 'private_consistency': private,
             'private_cross_correlation': decorrelation,
             'fusion_alignment': torch.stack(fusion).mean(),
             'joint_alignment': torch.stack(joint).mean(),
             'joint_separation': torch.stack(separation).mean(),
             'entropy_surrogate': torch.stack(uniformity).mean()}
    loss = (common + private + decorrelation + terms['fusion_alignment']
            + terms['joint_alignment'] + terms['joint_separation']
            + .01 * terms['entropy_surrogate'])
    return loss, terms


def configure_three_branch_stage(model, stage):
    if (stage not in ('representation', 'interaction', 'direct')
            or (stage == 'direct') != (model.interaction_mode == 'direct')):
        raise ValueError('Training stage does not match the three-branch interaction mode')
    fit_representation = stage != 'interaction'
    fit_interaction = stage != 'representation'
    model.train(fit_representation)
    model.requires_grad_(fit_representation)
    model.joint_head.requires_grad_(fit_interaction and model.interaction_mode != 'off')
    model.interaction_active.fill_(fit_interaction)


def three_branch_objective(model, batch, cfg, chunk_size, view_seed, *,
                           survival_loss, alignment_weight, stage):
    if (stage not in ('representation', 'interaction', 'direct')
            or (stage == 'direct') != (model.interaction_mode == 'direct')
            or bool(model.interaction_active) != (stage != 'representation')):
        raise ValueError('Configure the requested three-branch training stage before the objective')
    if not math.isfinite(alignment_weight) or alignment_weight < 0:
        raise ValueError('Alignment weight must be finite and nonnegative')
    use_views = stage != 'interaction' and alignment_weight > 0
    if 'fixed_three_view' in batch:
        if stage != 'interaction':
            raise ValueError('Frozen reference features apply only to the interaction stage')
        views = (batch['fixed_three_view'],)
    else:
        views = model.extract_view(batch['bags'], batch['rna'], chunk_size,
                                   view_seed=view_seed if use_views else None,
                                   feature_noise=cfg.feature_noise, rna_noise=cfg.rna_noise,
                                   rna_mask=batch.get('rna_mask'),
                                   include_fused='augmented' if use_views else False)
    logits = model.logits(views[0])
    nll = survival_loss(logits, batch)
    loss = nll
    terms = {}
    if use_views:
        auxiliary, parts = three_branch_alignment(views[1], views[2])
        loss = nll + alignment_weight * auxiliary
        terms = {key: float(value.detach()) for key, value in parts.items()}
        terms['three_branch_alignment'] = float(auxiliary.detach())
    if loss.ndim != 0 or not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite or nonscalar three-branch objective')
    with torch.no_grad():
        magnitude = (logits - model.additive_logits(views[0])).abs().mean().item()
    return loss, {'patients': len(logits), 'stage': stage, 'train_nll': nll.detach().item(),
                  'terms': terms, 'common_skipped': False, 'total_loss': loss.detach().item(),
                  'interaction_contribution_abs_mean': magnitude}


@torch.no_grad()
def risk_set_projection(basis, joint, labels, bins, *, censorship=None, alpha=0.):
    """Fit E_train-weighted additive approximations of each frozen joint coordinate per bin."""
    if (type(bins) is not int or bins < 1 or basis.ndim != 2 or joint.ndim != 2
            or min(basis.shape) < 1 or min(joint.shape) < 1 or len(basis) != len(joint)
            or not basis.is_floating_point() or not joint.is_floating_point()
            or not torch.isfinite(basis).all() or not torch.isfinite(joint).all()):
        raise ValueError('Expected finite, aligned, nonempty patient feature matrices')
    labels = torch.as_tensor(labels, device='cpu')
    if (labels.shape not in ((len(basis),), (len(basis), 1)) or labels.is_complex()
            or not torch.isfinite(labels).all() or (labels != labels.long()).any()
            or (labels < 0).any() or (labels >= bins).any()):
        raise ValueError('A valid observed interval is required for each training patient')
    labels = labels.reshape(-1)
    if not math.isfinite(alpha) or not 0 <= alpha <= 1 or (censorship is None and alpha != 0):
        raise ValueError('Invalid censor weighting for projection')
    weights = torch.ones(len(labels), dtype=torch.float64)
    if censorship is not None:
        c = torch.as_tensor(censorship, device='cpu')
        if c.shape not in ((len(labels),), (len(labels), 1)) or ((c != 0) & (c != 1)).any():
            raise ValueError('One binary censoring indicator is required per patient')
        weights -= alpha * c.reshape(-1).double()

    design = torch.cat((torch.ones_like(weights[:, None]), basis.detach().cpu().double()), 1)
    targets = joint.detach().cpu().double()
    coef = torch.zeros(bins, design.size(1), targets.size(1), dtype=torch.float64)
    records = []
    # The encoders yield float32 features. Truncate singular directions below
    # their effective numerical precision instead of fitting unstable inverses.
    rtol = 1e-6
    for k in range(bins):
        selected = (labels >= k) & (weights > 0)
        root_weights = weights[selected, None].sqrt()
        x, y = design[selected] * root_weights, targets[selected] * root_weights
        rank, estimable, normal_error, residual_rms = 0, False, 0., 0.
        if len(x):
            u, s, vh = torch.linalg.svd(x, full_matrices=False)
            rank = int((s > rtol * s[0]).sum())
            coef[k] = vh[:rank].T @ ((u[:, :rank].T @ y) / s[:rank, None])
            residual = y - x @ coef[k]
            residual_rms = (residual.square().mean().sqrt()).item()
            normal_error = (x.T @ residual).abs().max().item()
            estimable = len(x) > rank and residual.norm() > rtol * y.norm()
            if not torch.isfinite(coef[k]).all() or not math.isfinite(normal_error):
                raise FloatingPointError('Nonfinite train risk-set projection')
        records.append({'bin': k, 'at_risk': int((labels >= k).sum()),
                        'positive_weight_patients': len(x), 'rank': rank,
                        'residual_degrees_of_freedom': len(x) - rank, 'estimable': bool(estimable),
                        'weighted_residual_rms': residual_rms, 'normal_equation_max_abs': normal_error})
    return coef, {'patients': len(labels), 'svd_relative_cutoff': rtol,
                  'alpha_surv': float(alpha), 'bins': records}


@torch.no_grad()
def collect_three_branch_reference(model, bags, rna, chunk_size, batch_size, *, use_fit_pairing_reference=False):
    """Cache only patient-level readouts of frozen reference inputs, on CPU."""
    if (not bags or len(bags) != len(rna) or type(batch_size) is not int or batch_size < 1
            or len({bag.patient_id for bag in bags}) != len(bags)):
        raise ValueError('Projection requires one reference bag per distinct training patient')
    if any(getattr(getattr(bag, '_budget', bag), 'mode', 'eval') != 'eval' for bag in bags):
        raise ValueError('Projection requires deterministic reference patch sampling')
    was_training = model.training
    model.eval()
    if use_fit_pairing_reference:
        # Use the model-fit bank for projection and head fitting. The reserved
        # reference bank belongs to validation and checkpoint inference.
        model.pairing_reference.train()
    parts = {key: [] for key in ('common_path', 'common_rna', 'private_path', 'private_rna',
                                 'basis', 'joint')}
    if model.score_interaction is not None:
        parts.update(synergy_path=[], synergy_rna=[])
    try:
        for start in range(0, len(bags), batch_size):
            end = start + batch_size
            view, = model.extract_view(bags[start:end], rna[start:end], chunk_size, include_fused=False)
            for key, values in parts.items():
                values.append(view[key].cpu())
    finally:
        model.train(was_training)
    return {key: torch.cat(values) for key, values in parts.items()}


@torch.no_grad()
def fit_three_branch_projection(model, bags, rna, labels, chunk_size, batch_size, *,
                                censorship=None, alpha=0., reference_views=None):
    """Commit all projection coefficients after fitting the entire training split."""
    if reference_views is None:
        reference_views = collect_three_branch_reference(model, bags, rna, chunk_size, batch_size)
    if reference_views['basis'].shape != (len(bags), model.basis_dim) or len(rna) != len(bags):
        raise ValueError('Cached reference features do not match training patients')
    direction_info = None
    candidate = reference_views['joint']
    if model.score_interaction is not None:
        # Publish the direction together with its projection. A failed refit
        # must leave the previously usable prediction path intact.
        trial = copy.deepcopy(model.score_interaction)
        path, rna_tokens = reference_views['synergy_path'], reference_views['synergy_rna']
        if model.interaction_mode == 'rank_one_cov':
            direction_info = trial.fit_covariance(path, rna_tokens)
        else:
            if censorship is None:
                raise ValueError('Fitting a survival-score direction requires training censoring indicators')
            device = model.common_head.weight.device
            additive = {name: reference_views[name].to(device) for name in
                        ('common_path', 'common_rna', 'private_path', 'private_rna')}
            offset = model.additive_logits(additive).detach().cpu()
            direction_info = trial.fit(
                path, rna_tokens, reference_views['basis'], offset, labels, censorship, alpha,
                screen=model.interaction_mode == 'score_projected')
        candidate = trial(path, rna_tokens)
    if candidate.shape != (len(bags), model.joint_dim):
        raise ValueError('Cached joint features do not match the interaction head')
    coef, info = risk_set_projection(reference_views['basis'], candidate, labels,
                                    model.joint_head.out_features, censorship=censorship, alpha=alpha)
    model.projection_coef.copy_(coef)
    model.estimable_bins.copy_(torch.tensor([b['estimable'] for b in info['bins']]))
    if direction_info is not None:
        model.score_interaction.load_state_dict(trial.state_dict())
        info['score_direction'] = direction_info
    return info


def refit_three_branch_additive(model, fixed_views, labels, censorship, alpha, ridge=.01):
    """Fit the same additive offset for every arm before testing an interaction increment."""
    common = (fixed_views['common_path'] + fixed_views['common_rna']) / 2
    x = torch.cat((common, fixed_views['private_path'], fixed_views['private_rna']), 1).detach().cpu().double()
    mean = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(1e-6)
    design = (x - mean) / scale
    labels = torch.as_tensor(labels, device='cpu')
    censorship = torch.as_tensor(censorship, device='cpu')
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError('Additive refit requires a finite positive ridge penalty')
    with torch.no_grad():
        original = torch.cat((model.common_head.weight, model.private_head.weight), 1).cpu().double()
        theta = torch.nn.Parameter(original * scale)
        bias = torch.nn.Parameter(model.common_head.bias.detach().cpu().double() + original @ mean)
    optimizer = torch.optim.LBFGS([theta, bias], max_iter=50, history_size=10,
                                  tolerance_grad=1e-9, line_search_fn='strong_wolfe')

    def loss():
        nll = discrete_nll(design @ theta.T + bias, labels, censorship, alpha)
        return nll + .5 * ridge * theta.square().sum(), nll

    def closure():
        optimizer.zero_grad(set_to_none=True)
        value = loss()[0]
        value.backward()
        if not torch.isfinite(value) or not all(torch.isfinite(p.grad).all() for p in (theta, bias)):
            raise FloatingPointError('Nonfinite additive refit')
        return value

    before = loss()[1].detach().item()
    optimizer.step(closure)
    with torch.no_grad():
        objective, after = loss()
        if not torch.isfinite(objective):
            raise FloatingPointError('Nonfinite fitted additive offset')
        weights = theta / scale
        width = model.common_head.in_features
        model.common_head.weight.copy_(weights[:, :width])
        model.common_head.bias.copy_(bias - weights @ mean)
        model.private_head.weight.copy_(weights[:, width:])
    state = optimizer.state[theta]
    return {'training_patients': len(x), 'ridge': ridge, 'iterations': state['n_iter'],
            'closure_evaluations': state['func_evals'], 'nll_before': before, 'nll_after': after.item(),
            'penalized_objective': objective.item()}


class FrozenHazardReadout:
    """Full-fold L-BFGS for a linear hazard correction with frozen additive offsets."""

    def __init__(self, model, fixed_views, labels, censorship, alpha, ridge=.01):
        if (model.interaction_mode == 'off' or not bool(model.interaction_active)
                or not math.isfinite(ridge) or ridge <= 0):
            raise ValueError('An active joint head and positive finite ridge penalty are required')
        self.model, self.alpha, self.ridge = model, alpha, ridge
        with torch.no_grad():
            device = model.joint_head.weight.device
            view = {key: value.to(device) for key, value in fixed_views.items()}
            self.offset = model.additive_logits(view).detach().cpu().double()
            features = model.joint_features_by_bin(view).detach().cpu().double()
            self.labels = torch.as_tensor(labels).detach().cpu().reshape(-1)
            self.censor = torch.as_tensor(censorship).detach().cpu().reshape(-1)
            discrete_nll(self.offset, self.labels, self.censor, alpha)
            at_risk = self.labels[:, None] >= torch.arange(model.bins)
            weights = at_risk * (1 - alpha * self.censor.double()[:, None])
            mean_square = ((weights[:, :, None] * features.square()).sum(0)
                           / weights.sum(0).clamp_min(torch.finfo(torch.float64).tiny)[:, None])
            self.scale = mean_square.sqrt().clamp_min(1e-6)
            self.design = model.interaction_strength * features / self.scale
            self.theta = torch.nn.Parameter(model.joint_head.weight.detach().cpu().double() * self.scale)
        self.optimizer = torch.optim.LBFGS([self.theta], lr=1., max_iter=1, history_size=10,
                                           line_search_fn='strong_wolfe', tolerance_grad=1e-9)

    def _loss(self):
        correction = (self.design * self.theta).sum(-1)
        nll = discrete_nll(self.offset + correction, self.labels, self.censor, self.alpha)
        ridge = .5 * self.ridge * self.theta.square().sum()
        return nll + ridge, nll, ridge, correction

    def step(self):
        evaluations = 0
        def closure():
            nonlocal evaluations
            self.optimizer.zero_grad(set_to_none=True)
            objective = self._loss()[0]
            objective.backward()
            if not torch.isfinite(objective) or not torch.isfinite(self.theta.grad).all():
                raise FloatingPointError('Nonfinite frozen hazard optimization')
            evaluations += 1
            return objective

        previous = self.theta.detach().clone()
        self.optimizer.step(closure)
        with torch.no_grad():
            objective, nll, ridge, correction = self._loss()
            if not torch.isfinite(objective):
                raise FloatingPointError('Nonfinite frozen hazard parameters')
            self.model.joint_head.weight.copy_(self.theta / self.scale)
            return {'stage': 'interaction', 'patients': len(self.labels), 'train_nll': nll.item(),
                    'total_loss': objective.item(), 'terms': {'readout_ridge_penalty': ridge.item()},
                    'interaction_contribution_abs_mean': correction.abs().mean().item(),
                    'optimizer_steps': int(not torch.equal(previous, self.theta)),
                    'closure_evaluations': evaluations, 'common_skipped': False}
