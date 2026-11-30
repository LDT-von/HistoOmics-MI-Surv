"""Dual-Transformer Dense extension with distinct image views and calibrated routing."""

import math

import torch
from torch import nn

from cancer_dense_model import DENSE_LOSS_NAMES, DensePathwayConfig
from cancer_dense_tokens import dense_token_objective
from cancer_pathway import GenePathwayTokenizer
from dense_adaptive_three_features import AdaptiveThreeBranchDenseSurvival
from dense_adaptive_three_training import adaptive_three_branch_objective
from dense_cohort_routing import CohortRouting


PATH_ATTENTION_WINDOW = 64
DENSE_PAIRING_THRESHOLDS = ('strongest', 'upper_median')
DENSE_COORDINATE_ALLOCATIONS = ('threshold', 'rank', 'anchored', 'cohort')


class TokenTransformer(nn.TransformerEncoderLayer):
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


class PathwayTransformerTokenizer(GenePathwayTokenizer):
    def __init__(self, rna_dim, pathway_indices, hidden, contextual):
        super().__init__(rna_dim, pathway_indices, hidden)
        self.transformer = TokenTransformer(hidden, contextual)

    def forward(self, rna):
        return self.transformer(super().forward(rna))


def _even_rows(tokens, maximum):
    if len(tokens) <= maximum:
        return tokens
    indices = torch.linspace(0, len(tokens) - 1, maximum, device=tokens.device)
    return tokens.index_select(0, indices.long())


def encode_patch_windows(bag, chunk_size, augmented, path_dim, anchor, patch_encoder, transformer, *,
                         feature_noise_seed=None, feature_noise=.05):
    cached_views = augmented and feature_noise_seed is None
    names = ('features_reference', 'features_a', 'features_b') if cached_views else ('features_reference',)
    if cached_views and (getattr(bag, 'view_source', None) != 'cached_uni'
                      or not getattr(bag, 'distinct_d4_views', False)):
        raise ValueError('Dense Transformer requires same-row UNI image caches extracted with --distinct-views')
    real_rows = bag.n_patches - getattr(bag, 'padding', 0)
    if real_rows < 1:
        raise ValueError('Dense Transformer requires at least one real patch per patient')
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


class DenseTransformerSurvival(AdaptiveThreeBranchDenseSurvival):
    """Shares projected tokens across dense SSL, adaptive routing and hazard readouts."""

    def __init__(self, path_dim, rna_dim, pathway_indices, *, contextual=True,
                 adaptive_partition=True, pairing_threshold='strongest',
                 coordinate_allocation='threshold', **kwargs):
        super().__init__(path_dim, rna_dim, pathway_indices, **kwargs)
        self.path_attention = TokenTransformer(self.hidden, contextual)
        self.pathways = PathwayTransformerTokenizer(rna_dim, pathway_indices, self.hidden, contextual)
        self.fixed_common_dim = kwargs.get('local_common', 4)
        self.adaptive_partition = adaptive_partition
        self.pairing_threshold = pairing_threshold
        self.coordinate_allocation = coordinate_allocation
        if pairing_threshold not in DENSE_PAIRING_THRESHOLDS or coordinate_allocation not in DENSE_COORDINATE_ALLOCATIONS:
            raise ValueError('Unknown Dense Transformer routing policy')
        if pairing_threshold != 'strongest' and self.pairing_scorer == 'multiscale_joint':
            raise ValueError('Joint pathway calibration requires the strongest donor threshold')
        if not 0 < self.fixed_common_dim < self.local_dim:
            raise ValueError('Dense SSL needs nonempty candidate common and private coordinates')
        self.cohort_routing = (CohortRouting(self.pathways.count, self.local_dim, rna_dim, self.fixed_common_dim)
                               if coordinate_allocation == 'cohort' and adaptive_partition else None)

    @property
    def uses_donor_pairing(self):
        return self.adaptive_partition and self.cohort_routing is None

    def _allocate(self, path, rna, gate):
        if self.uses_donor_pairing:
            return self.partition(path, rna, gate, allocation=self.coordinate_allocation,
                                  fixed_common=self.fixed_common_dim)
        mask = torch.arange(self.local_dim, device=path.device) < self.fixed_common_dim
        mask = mask.expand_as(path)
        return path * mask, rna * mask, path * ~mask, rna * ~mask, mask

    def _gate_from_scores(self, scores, joint):
        if self.pairing_threshold == 'strongest':
            return super()._gate_from_scores(scores, joint)
        donors = scores[1:]
        upper_median = donors.kthvalue(len(donors)//2 + 1, dim=0).values
        margin = (scores[0] - upper_median - 1e-6).clamp_min(0.)
        return margin / (margin + .05)

    def _encode_patches(self, bag, chunk_size, augmented):
        return encode_patch_windows(bag, chunk_size, augmented, self.path_dim, self.pathway_queries,
                                    self.patch_encoder, self.path_attention)

    def _encode_rna(self, bags, rna, view_seed, rna_noise, rna_mask):
        if not bags or rna.shape != (len(bags), self.pathways.rna_dim):
            raise ValueError('Dense Transformer requires one ordered RNA row per patient')
        rna = rna.to(self.pathway_queries)
        inputs = [rna]
        if view_seed is not None:
            if rna_mask is not None:
                rna_mask = rna_mask.to(device=rna.device)
            inputs.extend(self._rna_view(rna, bags, view_seed, name, rna_noise, rna_mask)
                          for name in ('A', 'B'))
        return self.local_rna_projector(self.pathways(torch.cat(inputs))).reshape(
            len(inputs), len(bags), self.pathways.count, self.local_dim)

    def _project_views(self, bags, rna, chunk_size, view_seed, rna_noise, rna_mask, dense_auxiliary):
        rna_views = self._encode_rna(bags, rna, view_seed, rna_noise, rna_mask)
        region_views, probes, dense_terms, diagnostics = [], [], [], []
        if dense_auxiliary and (view_seed is None or self.pathways.count < 2):
            raise ValueError('Dense SSL requires two augmented views and at least two RNA pathways')
        for patient, bag in enumerate(bags):
            path = self._encode_patches(bag, chunk_size, view_seed is not None)
            scale = math.sqrt(self.hidden) * self.match_temperature
            scores = (path @ self.pathway_queries.T) / scale
            region_views.append(self.local_path_projector(scores.softmax(dim=1).transpose(1, 2) @ path))
            if self.uses_donor_pairing:
                probes.append(self.local_path_projector(_even_rows(path[0].detach(), self.pairing_probe_patches)))
            if dense_auxiliary and path.shape[1] >= 2:
                p = tuple(self.local_path_projector(_even_rows(view, DensePathwayConfig.dense_max_tokens))
                          for view in path[1:])
                g = tuple(rna_views[1:, patient])
                loss, info = dense_token_objective(p, g, p, g, self.fixed_common_dim, aligned_within=True)
                dense_terms.append(loss)
                diagnostics.append(info['valid'])
        return torch.stack(region_views, dim=1), rna_views, probes, dense_terms, diagnostics

    @torch.no_grad()
    def calibrate_cohort(self, bags, rna, chunk_size, batch_size, *, seed, rna_noise,
                         rna_mask=None, blocks=None, **kwargs):
        encoder_modules = (self.patch_encoder, self.path_attention, self.pathways,
                           self.local_path_projector, self.local_rna_projector)
        if (self.cohort_routing is None or self.training or self.pathway_queries.requires_grad
                or any(p.requires_grad for module in encoder_modules for p in module.parameters())
                or len(bags) != len(rna) or len({bag.patient_id for bag in bags}) != len(bags)
                or len(bags) < 6 or batch_size < 1):
            raise ValueError('Cohort calibration requires frozen encoders and distinct calibration patients')
        paths, genes = [], []
        for start in range(0, len(bags), batch_size):
            end = start + batch_size
            path, gene, *_ = self._project_views(bags[start:end], rna[start:end], chunk_size, seed,
                                                 rna_noise, rna_mask, False)
            paths.append(path[1:].cpu())
            genes.append(gene[1:].cpu())
        return self.cohort_routing.fit(torch.cat(paths, 1), torch.cat(genes, 1), seed=seed,
                                       noise=rna_noise, rna_mask=rna_mask, blocks=blocks, **kwargs)

    def encode_views(self, bags, rna, chunk_size, *, view_seed=None, rna_noise=.05,
                     rna_mask=None, include_fused=True, dense_auxiliary=False):
        augmented_output = view_seed is not None
        if dense_auxiliary and not augmented_output:
            raise ValueError('Dense SSL requires explicitly requested augmented views')
        routing = self.cohort_routing
        calibrated = routing is not None and bool(routing.ready)
        if routing is not None and self.interaction_active.item() and not calibrated:
            raise RuntimeError('Calibrate the cohort mask before fitting the survival readout')
        if calibrated:
            view_seed, rna_noise, rna_mask = int(routing.view_seed), float(routing.noise), routing.rna_mask
        path_views, rna_views, probes, dense_terms, diagnostics = self._project_views(
            bags, rna, chunk_size, view_seed, rna_noise, rna_mask, dense_auxiliary)
        mask = routing(path_views[1:], rna_views[1:]) if calibrated else None
        if self.uses_donor_pairing:
            gate, count = self._pairing_support(bags, rna_views[0], probes)
        else:
            gate = rna_views.new_zeros((len(bags), self.pathways.count))
            count = torch.zeros(len(bags), device=gate.device, dtype=torch.long)
        if not augmented_output:
            path_views, rna_views = path_views[:1], rna_views[:1]
        views = tuple(self._routed_branches(path, genes, gate, count,
                                           include_fused is True or (include_fused == 'augmented' and i > 0),
                                           mask=mask)
                      for i, (path, genes) in enumerate(zip(path_views, rna_views)))
        terms = {name: torch.stack([item[name] for item in dense_terms]).mean()
                 for name in DENSE_LOSS_NAMES} if dense_terms else {}
        return views, terms, {'patients_with_terms': len(dense_terms), 'all_terms_valid': sum(diagnostics),
                              'patients_total': len(bags)}

    def extract_view(self, bags, rna, chunk_size, *, view_seed=None, rna_noise=.05,
                     feature_noise=.05, rna_mask=None, include_fused=True):
        views, _, _ = self.encode_views(bags, rna, chunk_size, view_seed=view_seed, rna_noise=rna_noise,
                                        rna_mask=rna_mask, include_fused=include_fused)
        return views

    def adaptation_metadata(self):
        rule = super().adaptation_metadata()
        if not self.adaptive_partition:
            rule['common_dimension_rule'] = 'fixed candidate slice'
        elif self.coordinate_allocation == 'rank':
            rule['common_dimension_rule'] = 'rank by signed agreement plus learned bias; gate controls budget'
        elif self.coordinate_allocation == 'anchored':
            rule['common_dimension_rule'] = 'fixed fallback; positive gate adjusts prior-weighted agreement ranks and budget'
        elif self.cohort_routing is not None:
            rule.update(common_dimension_rule='Holm-qualified patient-axis cohort concordance and local A/B thresholds',
                        minimum_private_dimensions=0, inference_views='reference and distinct A/B',
                        cohort_calibrated=bool(self.cohort_routing.ready))
        return {**rule, 'architecture': type(self).__name__,
                'patch_attention_window': PATH_ATTENTION_WINDOW, 'rna_attention': 'all pathway tokens',
                'adaptive_partition': self.adaptive_partition,
                'pairing_threshold': self.pairing_threshold,
                'coordinate_allocation': self.coordinate_allocation,
                'fixed_candidate_common_width_for_dense_ssl': self.fixed_common_dim,
                'pairing_probe': 'same contextual reference patches for paired and donor RNA'}


def dense_transformer_objective(model, batch, cfg, chunk_size, view_seed, epoch, *,
                                survival_loss, alignment_weight, dense_weight=1.):
    """Optimize both self-supervised objectives with shared encoders in stage one."""
    if not math.isfinite(dense_weight) or dense_weight < 0:
        raise ValueError('Dense auxiliary multiplier must be finite and nonnegative')
    views, dense, support = model.encode_views(
        batch['bags'], batch['rna'], chunk_size,
        view_seed=view_seed if alignment_weight or dense_weight else None,
        rna_noise=cfg.rna_noise, rna_mask=batch.get('rna_mask'),
        include_fused='augmented' if alignment_weight else False, dense_auxiliary=dense_weight > 0)
    loss, stats = adaptive_three_branch_objective(
        model, batch, cfg, chunk_size, view_seed, survival_loss=survival_loss,
        alignment_weight=alignment_weight, views=views)
    for name, term in dense.items():
        warmup = min(1., epoch / DensePathwayConfig.dense_warmup_epochs)
        scale = warmup if name in ('dense_common', 'dense_unique') else 1.
        loss = loss + dense_weight * scale * getattr(DensePathwayConfig, name) * term
        stats['terms'][name] = term.detach().item()
    stats['dense_view_support'] = support
    stats['total_loss'] = loss.detach().item()
    return loss, stats
