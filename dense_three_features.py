"""Pathway-indexed, three-branch extension of the Dense survival encoder.

The additive basis is assembled from separately encoded pathology and RNA.
Both modalities first meet inside the joint branch and the auxiliary teacher.
"""
import hashlib
import json
import math
from functools import partial

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from cancer_pathway import GenePathwayTokenizer
from cancer_pathway_stream import feature_noise_pair
from dense_three_score import SurvivalScoreInteraction


RANK_ONE_MODES = ('score_projected', 'score_unscreened', 'rank_one_cov')


class ThreeBranchDenseSurvival(nn.Module):
    """Reference, A and B share parameters and region/pathway indices."""

    def __init__(self, path_dim, rna_dim, pathway_indices, hidden=16, common=8,
                 local_dim=8, local_common=4, bins=1, interaction_strength=.2,
                 match_temperature=.2, interaction_mode='projected'):
        super().__init__()
        dimensions = (path_dim, rna_dim, hidden, common, local_dim, local_common, bins)
        if any(type(d) is not int or d < 1 for d in dimensions):
            raise ValueError('Positive integer encoder and output dimensions required')
        if common >= hidden or local_common >= local_dim:
            raise ValueError('Both common and modality-specific coordinates are required')
        if interaction_mode not in ('off', 'direct', 'raw', 'projected', *RANK_ONE_MODES):
            raise ValueError(f'Unknown three-branch interaction mode: {interaction_mode!r}')
        if not math.isfinite(interaction_strength) or interaction_strength < 0:
            raise ValueError('interaction_strength must be finite and nonnegative')
        if not math.isfinite(match_temperature) or match_temperature <= 0:
            raise ValueError('match_temperature must be finite and positive')
        self.path_dim, self.hidden, self.local_dim = path_dim, hidden, local_dim
        self.bins, self.basis_dim = bins, 2 * local_dim
        self.joint_dim = 1 if interaction_mode in RANK_ONE_MODES else hidden
        self.interaction_strength = float(interaction_strength)
        self.match_temperature = float(match_temperature)
        self.interaction_mode = interaction_mode
        self.patch_encoder = nn.Sequential(nn.Linear(path_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.pathways = GenePathwayTokenizer(rna_dim, pathway_indices, hidden)
        self.pathway_queries = nn.Parameter(torch.randn(self.pathways.count, hidden) * .02)
        interaction_width = self._initialize_branches(common, local_common)
        self.joint_head = nn.Linear(self.joint_dim, bins, bias=False)
        nn.init.zeros_(self.joint_head.weight)
        self.score_interaction = (SurvivalScoreInteraction(self.pathways.count, interaction_width)
                                  if interaction_mode in RANK_ONE_MODES else None)
        self.register_buffer('projection_coef', torch.zeros(bins, 1 + self.basis_dim, self.joint_dim,
                                                           dtype=torch.float64))
        self.register_buffer('estimable_bins', torch.zeros(bins, dtype=torch.bool))
        self.register_buffer('interaction_active', torch.tensor(False))

    def _initialize_branches(self, common, local_common):
        hidden, bins = self.hidden, self.bins
        self.path_common = nn.Sequential(nn.Linear(hidden, common), nn.GELU(), nn.Linear(common, local_common))
        self.rna_common = nn.Sequential(nn.Linear(hidden, common), nn.GELU(), nn.Linear(common, local_common))
        private_dim = self.local_dim - local_common
        self.path_private = nn.Linear(hidden, private_dim)
        self.rna_private = nn.Linear(hidden, private_dim)
        self.path_joint = nn.Linear(hidden, hidden, bias=False)
        self.rna_joint = nn.Linear(hidden, hidden, bias=False)
        self.fusion_cls = nn.Parameter(torch.randn(1, 1, hidden) * .02)
        self.fusion_modality = nn.Parameter(torch.randn(2, hidden) * .02)
        self.fusion_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=1, dim_feedforward=2 * hidden, dropout=0.,
            activation='gelu', batch_first=True, norm_first=True)
        self.fusion_norm = nn.LayerNorm(hidden)
        self.common_head = nn.Linear(local_common, bins)
        self.private_head = nn.Linear(2 * private_dim, bins, bias=False)
        return hidden

    @property
    def uses_projection(self):
        return self.interaction_mode in ('projected', *RANK_ONE_MODES)

    def _chunk(self, queries, bag, block, count, view_seed, feature_noise, source):
        names = ('features_reference',)
        cached_views = view_seed is not None and source == 'cached_uni'
        if cached_views:
            names += ('features_a', 'features_b')
        rows = bag.read_block(block, names)
        expected = (block[2] - block[1], self.path_dim)
        if len(rows) != len(names) or any(x.shape != expected for x in rows):
            raise ValueError('Pathology feature block shape differs from the bag contract')
        # Remove protocol padding before projection, normalization and attention.
        embedded = [self.patch_encoder(x[:count].to(queries)) for x in rows]
        if view_seed is not None and not cached_views:
            real_block = (block[0], block[1], block[1] + count)
            embedded.extend(feature_noise_pair(embedded[0], bag.patient_id, real_block,
                                               view_seed, feature_noise))
        h = torch.stack(embedded)  # [views, real patches, hidden]
        scores = (h @ queries.T) / (math.sqrt(self.hidden) * self.match_temperature)
        return scores.logsumexp(dim=1), scores.softmax(dim=1).transpose(1, 2) @ h

    def _patient_regions(self, bag, chunk_size, view_seed, feature_noise):
        source = getattr(bag, 'view_source', 'single_view')
        if source not in ('single_view', 'cached_uni'):
            raise ValueError('Three-branch model requires a single_view or cached_uni bag')
        padding = getattr(bag, 'padding', 0)
        if type(padding) is not int or not 0 <= padding < bag.n_patches:
            raise ValueError('A pathology bag must have at least one valid patch')
        real_rows = bag.n_patches - padding
        normalizer, regions, seen = None, None, 0
        for block in bag.blocks(chunk_size):
            length = block[2] - block[1]
            if length < 1 or seen + length > bag.n_patches:
                raise ValueError('Invalid pathology chunk coverage')
            count = min(length, max(0, real_rows - seen))
            if count:
                encode = partial(self._chunk, bag=bag, block=block, count=count,
                                 view_seed=view_seed, feature_noise=feature_noise, source=source)
                if torch.is_grad_enabled() and self.pathway_queries.requires_grad:
                    local_z, local_regions = checkpoint(encode, self.pathway_queries, use_reentrant=False,
                                                        preserve_rng_state=False)
                else:
                    local_z, local_regions = encode(self.pathway_queries)
                if normalizer is None:
                    normalizer, regions = local_z, local_regions
                else:
                    merged_z = torch.logaddexp(normalizer, local_z)
                    regions = ((normalizer - merged_z).exp().unsqueeze(-1) * regions
                               + (local_z - merged_z).exp().unsqueeze(-1) * local_regions)
                    normalizer = merged_z
            seen += length
        if regions is None or seen != bag.n_patches:
            raise ValueError('Pathology chunks must cover the full bag')
        return regions

    @staticmethod
    def _rna_view(rna, bags, seed, name, strength, mask):
        # Isolate RNA's RNG from other views, patient order, and checkpoint replay.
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

    def _branches(self, path, rna, include_fused):
        common_path = self.path_common(path).mean(1)
        common_rna = self.rna_common(rna).mean(1)
        private_path = self.path_private(path).mean(1)
        private_rna = self.rna_private(rna).mean(1)
        p = self.path_joint(path).tanh()
        g = self.rna_joint(rna).tanh()
        view = {'common_path': common_path, 'common_rna': common_rna,
                'private_path': private_path, 'private_rna': private_rna,
                'basis': torch.cat((common_path, common_rna, private_path, private_rna), dim=-1),
                'unimodal_path': p.mean(1), 'unimodal_rna': g.mean(1), 'joint': (p * g).mean(1)}
        if self.score_interaction is not None:
            view['synergy_path'], view['synergy_rna'] = p, g
        if include_fused:
            tokens = torch.cat((self.fusion_cls.expand(len(path), -1, -1),
                                path + self.fusion_modality[0], rna + self.fusion_modality[1]), dim=1)
            view['fused'] = self.fusion_norm(self.fusion_layer(tokens)[:, 0])
        return view

    def extract_view(self, bags, rna, chunk_size, *, view_seed=None, rna_noise=.05,
                     feature_noise=.05, rna_mask=None, include_fused=True):
        """Return (reference,) at inference or (reference, augmentation A, B).

        Input RNA must already use the training-set transform. Cached UNI views
        are paired, aligned rows from the supplied cache. In single-view mode
        the perturbations are Gaussian noise in encoded patch-feature space.
        Set include_fused='augmented' for the training objective, which uses
        the ordinary fusion Transformer only on views A and B. False omits it
        everywhere, while True also exposes its reference embedding for audits.
        """
        regions, rna_inputs = self._encode_view_inputs(
            bags, rna, chunk_size, view_seed, rna_noise, feature_noise, rna_mask, include_fused)
        return tuple(self._branches(path, self.pathways(genes),
                                    include_fused is True or (include_fused == 'augmented' and index > 0))
                     for index, (path, genes) in enumerate(zip(regions, rna_inputs)))

    def _encode_view_inputs(self, bags, rna, chunk_size, view_seed, rna_noise, feature_noise,
                            rna_mask, include_fused):
        if (type(chunk_size) is not int or chunk_size < 1 or not bags or rna.ndim != 2
                or rna.shape != (len(bags), self.pathways.rna_dim) or not rna.is_floating_point()):
            raise ValueError('Expected a positive chunk size, one bag and one ordered RNA vector per patient')
        if view_seed is not None and type(view_seed) is not int:
            raise ValueError('view_seed must be an integer or None')
        if type(include_fused) is not bool and include_fused != 'augmented':
            raise ValueError("include_fused must be True, False or 'augmented'")
        if any(not math.isfinite(s) or s < 0 for s in (rna_noise, feature_noise)):
            raise ValueError('Augmentation strengths must be finite and nonnegative')
        rna = rna.to(self.pathway_queries)
        if rna_mask is not None:
            if rna_mask.shape != rna.shape[1:] or rna_mask.dtype != torch.bool:
                raise ValueError('RNA mask must be a boolean vector matching the gene dimension')
            rna_mask = rna_mask.to(rna.device)
        rna_inputs = [rna]
        if view_seed is not None:
            rna_inputs.extend(self._rna_view(rna, bags, view_seed, name, rna_noise, rna_mask)
                              for name in ('A', 'B'))
        regions = torch.stack([self._patient_regions(bag, chunk_size, view_seed, feature_noise)
                               for bag in bags], dim=1)
        return regions, rna_inputs

    def additive_logits(self, view):
        common = (view['common_path'] + view['common_rna']) / 2
        private = torch.cat((view['private_path'], view['private_rna']), dim=-1)
        return self.common_head(common) + self.private_head(private)

    def raw_joint_logits(self, view):
        return self.joint_head(view['joint'])

    def candidate_joint(self, view):
        if self.score_interaction is None:
            return view['joint']
        return self.score_interaction(view['synergy_path'], view['synergy_rna'])

    def _residual_features(self, view):
        basis = view['basis'].to(self.projection_coef.dtype)
        design = torch.cat((torch.ones_like(basis[:, :1]), basis), dim=-1)
        fitted = torch.einsum('bq,kqh->bkh', design, self.projection_coef)
        residual = self.candidate_joint(view)[:, None, :].to(fitted.dtype) - fitted
        return torch.where(self.estimable_bins[None, :, None], residual, 0.)

    def joint_features_by_bin(self, view):
        """Frozen unscaled feature design used for each time-bin readout."""
        if self.uses_projection:
            return self._residual_features(view)
        raw = view['joint'][:, None, :].expand(-1, self.bins, -1)
        return torch.zeros_like(raw) if self.interaction_mode == 'off' else raw

    def adjusted_joint_logits(self, view):
        # The per-bin, bias-free linear readout preserves the residual's
        # orthogonality to retained training design directions at any head weights.
        residual = self._residual_features(view)
        logits = (residual * self.joint_head.weight.to(residual.dtype)).sum(dim=-1)
        return logits.to(view['joint'].dtype)

    def logits(self, view):
        additive = self.additive_logits(view)
        if self.interaction_mode == 'off' or not self.interaction_active.item():
            return additive
        joint = self.adjusted_joint_logits(view) if self.uses_projection else self.raw_joint_logits(view)
        return additive + self.interaction_strength * joint

    def forward(self, bags, rna, chunk_size=4096):
        reference, = self.extract_view(bags, rna, chunk_size, include_fused=False)
        return self.logits(reference)
