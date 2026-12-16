"""Full-query MIIB pretraining and a frozen four-CLS survival probe.

Implements the concat, single-block MIIB encoder and cosine-diversity objective
used by the local MIIB-full-query BLCA adapter (Wen et al., arXiv:2611.07718).

The attention is written out explicitly in float32 instead of calling
``nn.MultiheadAttention``.  The reason is determinism, not speed:
``nn.MultiheadAttention`` dispatches to Flash Attention on this GPU, whose
backward reduces dq/dk/dv along the sequence in parallel
(``flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel``).  The reduction order then
follows the thread schedule, so two runs of the same code, the same plan and
the same data produce attention gradients that differ in their last bits.  The
measured divergence was up to 7.6e-06 per step, which the training budget
amplified into a 0.11 difference in the validation concordance.  See
``MIIB_ATTENTION_NONDETERMINISM_20261201.md``.

Writing the attention out has a second benefit here.  The block reads only the
CLS row of the attention output, so the other query rows cannot influence the
result and carry no gradient.  Computing just the CLS row is therefore
mathematically identical to the dense form, and it turns an O(L^2) attention
into an O(L) one over 4096 pathology tokens plus 17 RNA tokens.

The float32 path is also what the objective asks for: the SSL loss already
runs its entropy estimate in float64.
"""
import json
import math
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


MIIB_MODEL = 'miib_full_query'
PROBE_EPOCHS = 15
PROGNOSIS_GUIDANCE_WEIGHT = 0.1
PROBE_FEATURES = ('fusion_cls', 'wsi_cls', 'rna_cls', 'synergy_cls')
MIIB_SETTINGS = dict(heads=8, view_noise=.20, entropy_weight=.01, diversity_margin=.10,
                     ssl_lr=3e-4, ssl_weight_decay=.01, probe_l2=.05,
                     ssl_epochs=20, selection='prespecified_last',
                     encoding='full UNI width; RNA packed in gene order with final-token zero padding',
                     prediction='four frozen CLS representations followed by a linear discrete-hazard probe',
                     attention='explicit float32 CLS-row attention; no Flash Attention dispatch',
                     attention_precision='float32',
                     attention_backend='explicit_matmul')


class ExplicitMultiheadAttention(nn.Module):
    """Multi-head attention written out in float32, reading only the CLS row.

    The parameter set and the initialization match
    ``nn.MultiheadAttention`` exactly, so a state dict of this module can be
    loaded into ``nn.MultiheadAttention`` and the other way round.  Only the
    forward computation differs: it evaluates the query rows that are asked
    for, in float32, with the standard ``1/sqrt(head_dim)`` scaling and the
    standard softmax over the key axis.

    ``query_length`` selects how many leading query rows are computed.  The
    MIIB block reads only the CLS row, which is row 0.
    """

    def __init__(self, width, heads, query_length=1):
        super().__init__()
        if width % heads:
            raise ValueError('The attention width must be divisible by the head count')
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.query_length = query_length
        self.in_proj_weight = nn.Parameter(torch.empty(3 * width, width))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * width))
        self.out_proj = nn.Linear(width, width)
        self._reset_parameters()

    def _reset_parameters(self):
        # The same order and the same distributions as
        # ``nn.MultiheadAttention._reset_parameters``.
        nn.init.xavier_uniform_(self.in_proj_weight)
        if self.in_proj_bias is not None:
            nn.init.constant_(self.in_proj_bias, 0.)
        nn.init.constant_(self.out_proj.bias, 0.)

    def forward(self, tokens):
        """Return the attention output for the leading query rows."""
        if tokens.dim() != 3:
            raise ValueError('The attention expects a [batch, tokens, width] tensor')
        batch, length, width = tokens.shape
        if width != self.width:
            raise ValueError('The attention width does not match the token width')
        rows = min(self.query_length, length)
        # The autocast wrapper is bypassed for this module on purpose: the
        # attention has to run in float32, and autocast would otherwise cast
        # the projections to bfloat16.
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            x = tokens.to(torch.float32)
            qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias)
            query, key, value = qkv.chunk(3, dim=-1)
            shape = (batch, length, self.heads, self.head_dim)
            query = query.view(shape)[:, :rows].transpose(1, 2)
            key = key.view(shape).transpose(1, 2)
            value = value.view(shape).transpose(1, 2)
            scores = torch.matmul(query, key.transpose(-2, -1)) * math.sqrt(1.0 / float(self.head_dim))
            weights = torch.softmax(scores, dim=-1)
            attended = torch.matmul(weights, value)
            attended = attended.transpose(1, 2).reshape(batch, rows, width)
            return F.linear(attended, self.out_proj.weight, self.out_proj.bias)


class FullQueryPool(nn.Module):
    """Single MIIB attention block. All tokens query attention, then only CLS is read."""

    def __init__(self, width, heads):
        super().__init__()
        self.cls = nn.Parameter(torch.randn(1, 1, width))
        self.attention = ExplicitMultiheadAttention(width, heads, query_length=1)
        self.before_attention = nn.LayerNorm(width)
        self.before_mlp = nn.LayerNorm(width)
        self.fc = nn.Linear(width, 4 * width)
        self.projection = nn.Linear(4 * width, width)
        self.output_norm = nn.LayerNorm(width)
        nn.init.normal_(self.attention.in_proj_weight, std=width ** -.5)
        for layer in (self.attention.out_proj, self.fc, self.projection):
            nn.init.normal_(layer.weight, std=(2 * width) ** -.5)

    def forward(self, tokens):
        tokens = torch.cat((self.cls.expand(len(tokens), -1, -1), tokens), dim=1)
        normalized = self.before_attention(tokens)
        attended = self.attention(normalized)
        cls = (tokens + attended)[:, 0]
        # The MLP is tokenwise. Discarded tokens cannot affect the CLS after attention.
        activation = self.fc(self.before_mlp(cls))
        return self.output_norm(cls + self.projection(activation * torch.sigmoid(1.702 * activation)))


class FullQueryMIIB(nn.Module):
    def __init__(self, width, rna_dim, heads):
        super().__init__()
        self.width = width
        self.rna_tokens = math.ceil(rna_dim / width)
        self.path_type = nn.Parameter(torch.zeros(1, 1, width))
        self.rna_type = nn.Parameter(torch.empty(1, self.rna_tokens, width))
        nn.init.normal_(self.rna_type, std=.02)
        self.fusion = FullQueryPool(width, heads)
        self.synergy = FullQueryPool(width, heads)
        self.project = nn.Sequential(nn.Linear(width, 2 * width), nn.BatchNorm1d(2 * width), nn.ReLU(),
                                     nn.Linear(2 * width, 2 * width), nn.BatchNorm1d(2 * width), nn.ReLU(),
                                     nn.Linear(2 * width, width))

    def rna_input(self, rna):
        packed = F.pad(rna, (0, self.rna_tokens * self.width - rna.shape[1]))
        return packed.reshape(len(rna), self.rna_tokens, self.width) + self.rna_type

    @staticmethod
    def path_readout(pool, path, rna=None):
        # A patient at a time lets full attention avoid a dense padding mask, and
        # checkpointing bounds activation memory without changing the patient batch.
        result = []
        for i, patches in enumerate(path):
            tokens = patches if rna is None else torch.cat((patches, rna[i:i+1]), dim=1)
            result.append(checkpoint(pool, tokens, use_reentrant=False) if torch.is_grad_enabled() else pool(tokens))
        return torch.cat(result)

    def ssl_view(self, path, rna, sigma, *, return_cls=False, mask=None, return_tokens=False):
        if return_tokens and not return_cls:
            raise ValueError('Token reuse requires the full SSL readout')
        # ``mask`` (optional, one boolean row per patient over that patient's real patches)
        # marks the rows this view perturbs. Complementary masks across the two views mean
        # each view keeps the other view's rows clean, so alignment cannot be solved by
        # simply smoothing away every row's detail.
        if mask is None:
            path = [p + sigma * torch.randn_like(p) + self.path_type for p in path]
        else:
            perturbed = []
            for p, keep in zip(path, mask):
                noise = sigma * torch.randn_like(p) * keep.to(device=p.device, dtype=p.dtype).unsqueeze(1)
                perturbed.append(p + noise + self.path_type)
            path = perturbed
        rna = self.rna_input(rna + sigma * torch.randn_like(rna))
        representations = (self.path_readout(self.fusion, path), self.fusion(rna),
                           self.path_readout(self.fusion, path, rna),
                           self.path_readout(self.synergy, path, rna))
        projected = tuple(F.normalize(self.project(z).float(), dim=1) for z in representations)
        if return_cls:
            wsi, omics, fusion, synergy = representations
            cls = torch.cat((fusion, wsi, omics, synergy), dim=1)
            # Reuse exactly the same corrupted tokens without a second draw.
            if return_tokens:
                return projected, cls, (path, rna)
            return projected, cls
        return projected

    def clean_synergy(self, path, rna):
        """Fourth frozen block from typed WSI and packed RNA tokens."""
        return self.path_readout(self.synergy, path, rna)

    def four_cls(self, path, rna):
        """Concatenate clean pre-projection CLS features in survival-head order."""
        path = [patches + self.path_type for patches in path]
        rna = self.rna_input(rna)
        return torch.cat((self.path_readout(self.fusion, path, rna),
                          self.path_readout(self.fusion, path),
                          self.fusion(rna),
                          self.clean_synergy(path, rna)), dim=1)


def entropy_gradient(features):
    """MIIB's detached vMF entropy estimate using a linear solve in float64."""
    with torch.no_grad():
        z = features.double()
        cosine = z @ z.T
        n = cosine.numel()
        # MIIB uses the smallest of the largest floor(n/2) pairwise distances.
        distances = (1 - cosine).flatten()
        tau = distances.topk(n // 2).values[-1].clamp_min(.1)
        gram = (cosine / tau).exp()
        rhs = gram.sum(1, keepdim=True) * z / tau
        gram.diagonal().add_(.01)
        score = torch.linalg.solve(gram, rhs)
    return (score.to(features) * features).sum(1).mean()


def miib_loss(views, settings, *, return_terms=False):
    """Full two-view MIIB loss, with the original cosine diversity hinge."""
    left, right = views
    alignment = sum((z * target[2]).sum(1).mean()
                    for view, target in ((left, right), (right, left)) for z in view[:3]) / 6
    synergy_alignment = ((left[3] * right[2]).sum(1).mean() + (right[3] * left[2]).sum(1).mean()) / 2
    entropy = sum(entropy_gradient(z) for view in views for z in view[:3]) / 6
    synergy_entropy = sum(entropy_gradient(view[3]) for view in views) / 2
    diversity = sum(((view[3] * z).sum(1) - settings['diversity_margin']).relu().mean()
                    for view in views for z in view[:2]) / 2
    loss = diversity - alignment - synergy_alignment - settings['entropy_weight'] * (entropy + synergy_entropy)
    if return_terms:
        return loss, dict(alignment=alignment.detach(), synergy_alignment=synergy_alignment.detach(),
                          diversity=diversity.detach(), entropy=entropy.detach(),
                          synergy_entropy=synergy_entropy.detach())
    return loss


def load_patches(bags, indices, chunk_size, device):
    result = []
    for i in indices.tolist():
        bag = bags[i]
        patches = torch.cat([bag.read_block(block, ('features_reference',))[0]
                             for block in bag.blocks(chunk_size)])
        actual = bag.num_patches - bag.padding
        if patches.shape != (bag.num_patches, bag.feature_dim) or actual < 1:
            raise ValueError('MIIB full-query requires a valid bag with at least one real patch')
        result.append(patches[:actual].to(device, dtype=torch.float32).unsqueeze(0))
    return result


@torch.no_grad()
def encode_probe_features(model, bags, rna, settings, device):
    features = []
    for i in range(len(bags)):
        patches = load_patches(bags, torch.tensor([i]), settings['patch_chunk_size'], device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            features.append(model.four_cls(patches, rna[i:i+1].to(device)).float().cpu())
    return torch.cat(features)


def guidance_gradient_check(model, ssl_loss, weighted_dss, epoch, step):
    parameters = (model.fusion.cls, model.synergy.cls)
    norms = {}
    for name, term in [('miib', ssl_loss), ('weighted_dss', weighted_dss)]:
        gradients = torch.autograd.grad(term, parameters, retain_graph=True)
        norms[name] = {branch: grad.detach().norm().item()
                       for branch, grad in zip(('fusion_cls', 'synergy_cls'), gradients)}
    ratios = {branch: norms['weighted_dss'][branch] / n if n > 0 else None
              for branch, n in norms['miib'].items()}
    return dict(epoch=epoch, optimizer_step=step, norms=norms, weighted_dss_over_miib=ratios)


def centered_unit_gram(x):
    """Batch-centred linear Gram matrix with unit Frobenius norm."""
    x = x.float() - x.float().mean(0, keepdim=True)
    kernel = x @ x.T
    return kernel / torch.linalg.vector_norm(kernel).clamp_min(1e-8)


def cls_geometry_loss(cls_views, patches, rna):
    """Match patient similarities before projection. Clean inputs supply no labels."""
    with torch.no_grad():
        # Each tensor contains one patient's real patches, with no padding.
        stats = [torch.std_mean(p[0].float(), dim=0, unbiased=False) for p in patches]
        std, mean = (torch.stack(z) for z in zip(*stats))
        wsi = centered_unit_gram(std) + centered_unit_gram(mean)
        wsi = wsi / torch.linalg.vector_norm(wsi).clamp_min(1e-8)
        omics = centered_unit_gram(rna.clamp(-5., 5.))
        joint = wsi + omics
        joint = joint / torch.linalg.vector_norm(joint).clamp_min(1e-8)
        # Product of the two modality kernels, centred again in patient space.
        product = wsi * omics
        product = product - product.mean(0, keepdim=True)
        product = product - product.mean(1, keepdim=True)
        product = product / torch.linalg.vector_norm(product).clamp_min(1e-8)
        targets = (joint, wsi, omics, product)
    return torch.stack([1. - (centered_unit_gram(z) * k).sum()
                        for view in cls_views for z, k in zip(view.chunk(4, dim=1), targets)]).mean()


def fit_miib(plan, train, val_bags, val_rna, schedules, device, likelihood, *, after_epoch=None,
             ssl_schedules=None, prognosis_guided=False, geometry_weight=0.):
    if not math.isfinite(geometry_weight) or geometry_weight < 0:
        raise ValueError('geometry_weight must be finite and nonnegative')
    settings, cfg = plan['settings'], plan['miib_settings']
    kwargs = dict(width=plan['inputs']['path_dim'], rna_dim=plan['inputs']['rna_dim'], heads=cfg['heads'])
    model = FullQueryMIIB(**kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['ssl_lr'], weight_decay=cfg['ssl_weight_decay'])
    auxiliary = None
    gradient_checks = []
    if prognosis_guided:
        # Linear's constructor draws random CPU weights even though we overwrite them.
        with torch.random.fork_rng(devices=[]):
            auxiliary = nn.Linear(4 * kwargs['width'], settings['n_bins'])
        nn.init.zeros_(auxiliary.weight)
        nn.init.zeros_(auxiliary.bias)
        auxiliary.to(device)
        optimizer.add_param_group({'params': auxiliary.parameters()})
    steps = 0
    ssl_history = []
    ssl_start = time.perf_counter()
    if ssl_schedules is None:
        ssl_schedules = schedules[:cfg['ssl_epochs']]
    for epoch, batches in enumerate(ssl_schedules, 1):
        total = 0.
        dss_total = 0.
        geometry_total = 0.
        for batch_index, ix in enumerate(batches):
            patches = load_patches(train['bags'], ix, settings['patch_chunk_size'], device)
            rna = train['rna'][ix].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                complementary = cfg.get('complementary_mask')
                masks = None
                if complementary:
                    # One random half of each patient's real patches per view, complements
                    # across views: view A perturbs set S, view B perturbs the rest.
                    generator = torch.Generator(device='cpu').manual_seed(epoch * 100003 + batch_index)
                    masks = []
                    for bag in (train['bags'][i] for i in ix.tolist()):
                        real = bag.num_patches - bag.padding
                        chosen = torch.rand(real, generator=generator) < complementary
                        masks.append((chosen, ~chosen))
                if auxiliary is None and not geometry_weight:
                    views = tuple(model.ssl_view(patches, rna, cfg['view_noise'],
                                                 mask=None if masks is None else [m[v] for m in masks])
                                  for v in range(2))
                else:
                    views, cls = zip(*(model.ssl_view(patches, rna, cfg['view_noise'], return_cls=True,
                                                       mask=None if masks is None else [m[v] for m in masks])
                                       for v in range(2)))
            ssl_loss = miib_loss(views, cfg)
            loss = ssl_loss
            if geometry_weight:
                geometry = cls_geometry_loss(cls, patches, rna)
                loss = loss + geometry_weight * geometry
                geometry_total += len(ix) * geometry.item()
            if auxiliary is not None:
                targets = {key: train[key][ix].to(device) for key in ('label', 'censorship')}
                dss = sum(likelihood(auxiliary(x.float()), targets) for x in cls) / len(cls)
                weighted_dss = PROGNOSIS_GUIDANCE_WEIGHT * dss
                loss = loss + weighted_dss
                if steps == 1 or (batch_index == 0 and epoch in (10, 20)):
                    gradient_checks.append(guidance_gradient_check(model, ssl_loss, weighted_dss, epoch, steps + 1))
                dss_total += len(ix) * dss.item()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite full-query MIIB objective')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            if auxiliary is not None:
                torch.nn.utils.clip_grad_norm_(auxiliary.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total += len(ix) * ssl_loss.item()
        row = dict(epoch=epoch, batches=len(batches), loss=total / len(train['rna']))
        if geometry_weight:
            row['geometry_loss'] = geometry_total / len(train['rna'])
            row['combined_loss'] = row['loss'] + geometry_weight * row['geometry_loss']
        if auxiliary is not None:
            row['auxiliary_dss_nll'] = dss_total / len(train['rna'])
            row['combined_loss'] = row.get('combined_loss', row['loss']) + PROGNOSIS_GUIDANCE_WEIGHT * row['auxiliary_dss_nll']
        ssl_history.append(row)
        print(json.dumps({'stage': 'miib_ssl', **row}), flush=True)

    del optimizer, auxiliary
    model.zero_grad(set_to_none=True)
    model.eval().requires_grad_(False)
    ssl_info = dict(epochs=len(ssl_history), optimizer_steps=sum(row['batches'] for row in ssl_history),
                    updated_parameter_tensors=len(list(model.parameters())),
                    updated_scalar_parameters=sum(p.numel() for p in model.parameters()),
                    wall_seconds=time.perf_counter() - ssl_start, history=ssl_history)
    if geometry_weight:
        ssl_info['geometry_weight'] = geometry_weight
    if prognosis_guided:
        ssl_info['prognosis_guidance'] = dict(weight=PROGNOSIS_GUIDANCE_WEIGHT, feature_order=PROBE_FEATURES,
                                             gradient_checks=gradient_checks, views='mean of two per-view DSS losses')
    logits, state, history, parameters, scalars = fit_frozen_probe(
        model, kwargs, plan, train, val_bags, val_rna, schedules, device, likelihood,
        after_epoch=after_epoch)
    return logits, state, history, ssl_info, parameters, scalars


def fit_frozen_probe(model, kwargs, plan, train, val_bags, val_rna, schedules, device, likelihood,
                     *, after_epoch=None):
    settings, cfg = plan['settings'], plan['miib_settings']
    features = encode_probe_features(model, train['bags'], train['rna'], settings, device).to(device)
    probe = nn.Linear(features.shape[1], settings['n_bins']).to(device)
    nn.init.zeros_(probe.weight)
    nn.init.zeros_(probe.bias)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=settings['lr'],
                                  weight_decay=settings['weight_decay'])
    validation_features = encode_probe_features(model, val_bags, val_rna, settings, device).to(device)

    def checkpoint_state():
        return dict(architecture='FullQueryMIIB', model_kwargs=kwargs, model_state=model.state_dict(),
                    probe_state=probe.state_dict(), probe_readout='four', probe_feature_order=PROBE_FEATURES)

    @torch.no_grad()
    def validation_logits():
        return probe(validation_features).cpu()

    history = []
    for epoch, batches in enumerate(schedules, 1):
        total = 0.
        for ix in batches:
            event = {key: train[key][ix].to(device) for key in ('label', 'censorship')}
            optimizer.zero_grad(set_to_none=True)
            nll = likelihood(probe(features[ix.to(device)]), event)
            loss = nll + cfg['probe_l2'] * probe.weight.square().sum()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite MIIB survival probe objective')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()
            total += len(ix) * nll.item()
        row = dict(epoch=epoch, batches=len(batches), nll=total / len(train['rna']))
        history.append(row)
        print(json.dumps({'stage': 'miib_probe', **row}), flush=True)
        if after_epoch is not None:
            logits = validation_logits()
            after_epoch(epoch, logits, checkpoint_state)

    if after_epoch is None:
        logits = validation_logits()
    parameters = [f'probe.{name}' for name, _ in probe.named_parameters()]
    return logits, checkpoint_state(), history, parameters, sum(p.numel() for p in probe.parameters())
