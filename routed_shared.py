"""Shared primitives for the routed (two-scale common/private) baseline.

These primitives were historically scattered across the Dense architecture
family. The routed baseline is a separate architecture and now owns them
here so that it does not depend on the Dense modules.

Nothing in this module reads survival labels or uses the Dense auxiliary
objective; it is pure representation machinery.
"""
import hashlib
import json

import torch
from torch import nn
from torch.nn import functional as F


PATH_ATTENTION_WINDOW = 64

# The routed baseline trains two scales: patient-level ("global") and
# token-level ("dense"). The global coefficients are the shared pathway
# configuration's; the token-level ones were introduced with the dense-token
# extension and are pinned here so the routed baseline no longer depends on
# the Dense configuration class.
_DENSE_SCALE_WEIGHTS = {
    'dense_path_within': .0005,
    'dense_rna_within': .0005,
    'dense_common': .001,
    'dense_unique': .001,
}


def _routed_loss_weights():
    """Global (patient-level) and dense (token-level) auxiliary coefficients."""
    from cancer_pathway_stream import PathwayConfig
    weights = {
        f'{scale}_{name}': getattr(PathwayConfig, f'{scale}_{name}')
        for scale in ('global',) for name in ('path_within', 'rna_within', 'common', 'unique')
    }
    weights.update(_DENSE_SCALE_WEIGHTS)
    return weights


ROUTED_LOSS_WEIGHTS = _routed_loss_weights()


def _patient_key(identity):
    digest = hashlib.sha256(identity.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], 'big') >> 1


def _unit(x):
    return F.normalize(x, dim=-1, eps=1e-8)


class TokenTransformer(nn.TransformerEncoderLayer):
    """A single transformer encoder layer over a token axis."""

    def __init__(self, hidden, contextual):
        super().__init__(hidden, nhead=2, dim_feedforward=2 * hidden, dropout=0.,
                         activation='gelu', batch_first=True, norm_first=True)
        self.contextual = contextual

    def forward(self, tokens):
        # The diagonal control retains all parameters and blocks token-to-token exchange.
        if not self.contextual:
            diagonal = ~torch.eye(tokens.shape[1], dtype=torch.bool, device=tokens.device)
            return super().forward(tokens, src_mask=diagonal)
        return super().forward(tokens)


def _even_rows(tokens, maximum):
    if len(tokens) <= maximum:
        return tokens
    indices = torch.linspace(0, len(tokens) - 1, maximum, device=tokens.device)
    return tokens.index_select(0, indices.long())


def rna_view(rna, bags, seed, name, strength, mask):
    """Isolate RNA's RNG from other views, patient order, and checkpoint replay."""
    perturbations = []
    for row, bag in zip(rna, bags):
        key = json.dumps([seed, 'rna', str(bag.patient_id), name], ensure_ascii=False).encode('utf-8')
        stream_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') % (2**63 - 1)
        generator = torch.Generator(device=row.device).manual_seed(stream_seed)
        perturbations.append(torch.randn(row.shape, device=row.device, dtype=row.dtype,
                                         generator=generator))
    noise = torch.stack(perturbations)
    if mask is not None:
        noise = noise * mask
    return rna + strength * noise


def encode_patch_windows(bag, chunk_size, augmented, path_dim, anchor, patch_encoder, transformer, *,
                         feature_noise_seed=None, feature_noise=.05):
    """Encode a patient bag into per-patch tokens under bounded attention windows."""
    cached_views = augmented and feature_noise_seed is None
    names = ('features_reference', 'features_a', 'features_b') if cached_views else ('features_reference',)
    if cached_views and (getattr(bag, 'view_source', None) != 'cached_uni'
                      or not getattr(bag, 'distinct_d4_views', False)):
        raise ValueError('Routed encoding requires same-row UNI image caches extracted with --distinct-views')
    real_rows = bag.n_patches - getattr(bag, 'padding', 0)
    if real_rows < 1:
        raise ValueError('Routed encoding requires at least one real patch per patient')
    chunks = []
    seen = 0
    for block in bag.blocks(chunk_size):
        length = block[2] - block[1]
        take = min(length, max(0, real_rows - seen))
        if take:
            rows = bag.read_block(block, names)
            if len(rows) != len(names) or any(x.shape != (length, path_dim) for x in rows):
                raise ValueError('Patch block does not match the declared views and feature dimension')
            rows = tuple(x[:take] for x in rows)
            if feature_noise_seed is not None:
                from cancer_pathway_stream import feature_noise_pair
                rows += feature_noise_pair(rows[0], bag.patient_id, block, feature_noise_seed, feature_noise)
            chunks.append(torch.stack(rows, dim=0).to(anchor))
        seen += length
    if seen != bag.n_patches or sum(x.shape[1] for x in chunks) != real_rows:
        raise ValueError('Patch chunks do not cover the declared patient bag')
    # Attention windows are independent of the H5 I/O chunk size. Padding never enters attention.
    embedded = patch_encoder(torch.cat(chunks, dim=1))
    return torch.cat([transformer(window)
                      for window in embedded.split(PATH_ATTENTION_WINDOW, dim=1)], dim=1)


class AdaptiveDimensionPartition(nn.Module):
    """Assign each paired coordinate to either the common or the private branch."""

    def __init__(self, local_dim):
        super().__init__()
        if type(local_dim) is not int or local_dim < 2:
            raise ValueError('Adaptive partitioning requires at least two coordinates')
        self.dimension_bias = nn.Parameter(torch.zeros(local_dim))

    def weights(self, path, rna, gate, *, allocation='threshold', fixed_common=0):
        if (path.ndim != 3 or path.shape != rna.shape or path.shape[-1] != len(self.dimension_bias)
                or gate.shape != path.shape[:2]):
            raise ValueError('Expected aligned patient-by-pathway-by-coordinate tensors and pairing gates')
        # Signed agreement is invariant to a common rescaling away from zero.
        work_dtype = torch.promote_types(path.dtype, torch.float32)
        p, r = path.to(work_dtype), rna.to(work_dtype)
        agreement = 2 * p * r / (p.square() + r.square()).clamp_min(1e-6)
        score = 2 * agreement + self.dimension_bias
        supported = (gate > 0)[..., None]
        if allocation == 'threshold':
            # Retain the original operation order and straight-through gradient.
            score = torch.logit(gate.to(work_dtype), eps=1e-5)[..., None] + 2 * agreement + self.dimension_bias
            weakest = score.detach().argmin(dim=-1, keepdim=True)
            eligible = torch.ones_like(score, dtype=torch.bool).scatter_(-1, weakest, False) & supported
            common = (score > 0) & eligible
            probability = torch.where(eligible, score.sigmoid(), 0.)
        else:
            common, probability = self._rank_allocation(score, gate, supported, allocation, fixed_common)
        common_weight = (common.to(probability) + (probability - probability.detach())).to(path)
        return common_weight, common

    def forward(self, path, rna, gate, *, allocation='threshold', fixed_common=0):
        common_weight, common = self.weights(path, rna, gate, allocation=allocation, fixed_common=fixed_common)
        private_weight = 1 - common_weight
        return common_weight * path, common_weight * rna, private_weight * path, private_weight * rna, common

    def _rank_allocation(self, score, gate, supported, allocation, fixed_common):
        width = score.shape[-1]
        if allocation == 'rank':
            # Positive pairing evidence opens at least one coordinate.
            budget = (1 + (gate * (width - 1)).floor().long()).clamp(max=width - 1)
        elif allocation == 'anchored':
            # Nonwinning pairs fall back to the candidate common slice. A max
            # comparison measures patient specificity, so losses/ties needn't imply zero shared signal.
            prior = torch.arange(width, device=score.device) < fixed_common
            score = score + 2. * prior
            budget = (fixed_common + (gate >= .75).long() - (gate < .25).long()).clamp(1, width - 1)
        else:
            raise ValueError(f'Unknown coordinate allocation {allocation!r}')
        order = score.detach().argsort(dim=-1, descending=True, stable=True)
        common = (order.argsort(dim=-1) < budget[..., None]) & supported
        sorted_scores = score.detach().gather(-1, order)
        boundary = (sorted_scores.gather(-1, budget[..., None] - 1)
                    + sorted_scores.gather(-1, budget[..., None])) / 2
        probability = torch.where(supported, (score - boundary).sigmoid(), 0.)
        if allocation == 'anchored':
            common = torch.where(supported, common, prior)
        return common, probability


# Pairing primitives used for the donor-excess gate.
PAIRING_PATCH_BUDGET = 128
PAIRING_SCORE_BLOCK_ELEMENTS = 1 << 20


def cross_view_search(left, right, queries, temperature, *, scorer='single_scale'):
    """Pool cosines in each view using the other view's soft patch selection."""
    queries = F.normalize(queries, dim=-1).transpose(-1, -2)
    similarities_a = F.normalize(left, dim=-1) @ queries
    similarities_b = F.normalize(right, dim=-1) @ queries

    def at_scale(scale):
        from_a = ((similarities_a / scale).softmax(-2) * similarities_b).sum(-2)
        from_b = ((similarities_b / scale).softmax(-2) * similarities_a).sum(-2)
        return (from_a + from_b) / 2

    if scorer == 'single_scale':
        return at_scale(temperature)
    raise ValueError(f'Unknown pairing scorer: {scorer!r}')


def pathway_pairing_scores(left, right, observed, donors, temperature, *, scorer, block_elements=None):
    """Score all candidates on all probe rows, optionally in independent pathway blocks."""
    candidates = torch.cat((observed[None], donors))
    if block_elements is None and scorer == 'single_scale':
        scores = cross_view_search(left, right, candidates.flatten(0, 1), temperature)
        return scores.reshape(candidates.shape[:2])
    queries = candidates.transpose(0, 1)
    if block_elements is None:
        return cross_view_search(left, right, queries, temperature, scorer=scorer).transpose(0, 1)
    pathways_per_block = max(1, block_elements // (len(left) * len(candidates)))
    blocks = [cross_view_search(left, right, block, temperature, scorer=scorer)
              for block in queries.split(pathways_per_block)]
    return torch.cat(blocks).transpose(0, 1)


def excess_gate(observed, reference, valid):
    """Gate on strict excess over the strongest rematched reference query."""
    if reference.shape[-2] == 0:
        return torch.zeros_like(observed), observed
    background = reference.masked_fill(~valid[..., None], -torch.inf).amax(dim=-2)
    # With zero eligible donors there is no evidence of excess.
    background = torch.where(valid.any(-1)[..., None], background, observed)
    margin = (observed - background - 1e-6).clamp_min(0)
    return margin / (margin + .05), background


def _alignment(left, right):
    return 1 - F.cosine_similarity(left, right, dim=-1, eps=1e-4).mean()


def _centered_rbf(features):
    distance = (features[:, None] - features[None, :]).square().sum(-1)
    bandwidth = distance.detach().mean().clamp_min(1e-6)
    kernel = torch.exp(-distance / bandwidth)
    row_mean = kernel.mean(-1, keepdim=True)
    return kernel - row_mean - row_mean.T + kernel.mean()


_HSIC_MIN_PATIENTS = 3


def _kernel_dependence(left, right):
    """Normalized biased HSIC with one row per patient."""
    if len(left) < _HSIC_MIN_PATIENTS:
        return (left.sum() + right.sum()) * 0
    a, b = _centered_rbf(left), _centered_rbf(right)
    scale = a.norm() * b.norm()
    return ((a * b).sum() / scale.clamp_min(1e-6)).clamp(0, 1)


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
