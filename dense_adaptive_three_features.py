"""Calibrated, patient-by-pathway hard allocation and a survival score interaction."""

import torch
from torch import nn

from cancer_dense_model import valid_dense_rows
from cancer_pathway_stream import feature_noise_pair
from dense_pairing import (PAIRING_CALIBRATORS, PAIRING_PATCH_BUDGET, PAIRING_SCORE_BLOCK_ELEMENTS,
                           PairingReference, excess_gate, joint_pathway_gate, pathway_pairing_scores)
from dense_three_features import ThreeBranchDenseSurvival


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


class AdaptiveThreeBranchDenseSurvival(ThreeBranchDenseSurvival):
    """Use calibrated Dense pairing to route coordinates before a third hazard head."""

    def __init__(self, *args, pairing_reference_size=0, pairing_stratified=False,
                 pairing_required_donors=1, pairing_scorer='single_scale',
                 pairing_probe_patches=PAIRING_PATCH_BUDGET, interaction_mode='score_unscreened',
                 **kwargs):
        if interaction_mode not in ('off', 'score_unscreened', 'score_projected'):
            raise ValueError('Adaptive three-branch requires off or a survival-score interaction')
        if pairing_scorer not in PAIRING_CALIBRATORS:
            raise ValueError('Invalid pairing scorer')
        if pairing_scorer == 'multiscale_joint' and not pairing_stratified:
            raise ValueError('Joint pathway calibration requires a stratified pairing reference')
        if type(pairing_probe_patches) is not int or pairing_probe_patches < 1:
            raise ValueError('Calibrated pairing requires a positive patch probe budget')
        super().__init__(*args, interaction_mode=interaction_mode, **kwargs)
        self.pairing_scorer = pairing_scorer
        self.pairing_probe_patches = pairing_probe_patches
        self.pairing_reference = PairingReference(
            pairing_reference_size, self.pathways.count, self.local_dim,
            stratified=pairing_stratified, required_donors=pairing_required_donors)

    def _initialize_branches(self, common, local_common):
        # The inherited fixed widths have no role in the adaptive allocation.
        width = self.local_dim
        self.basis_dim = 4 * width
        self.local_path_projector = nn.Linear(self.hidden, width)
        self.local_rna_projector = nn.Linear(self.hidden, width)
        self.partition = AdaptiveDimensionPartition(width)
        self.common_head = nn.Linear(width, self.bins)
        self.private_head = nn.Linear(2 * width, self.bins, bias=False)
        self.fusion = nn.Sequential(nn.Linear(4 * width, width), nn.GELU(), nn.Linear(width, width))
        return width

    @torch.no_grad()
    def _pairing_support(self, bags, rna, patch_probes=None):
        """Apply the same aligned-patch search to real and mismatched RNA queries."""
        queries, eligible = self.pairing_reference.scoring_pool(
            self.pathways, self.local_rna_projector, [bag.patient_id for bag in bags],
            [getattr(bag, 'pairing_stratum', None) for bag in bags])
        joint = self.pairing_scorer == 'multiscale_joint'
        scorer = 'multiscale' if joint else self.pairing_scorer
        gates = []
        for index, (observed, bag, available) in enumerate(zip(rna, bags, eligible)):
            donors = queries[available]
            if not len(donors):
                gates.append(observed.new_zeros(observed.shape[0]))
                continue
            if patch_probes is None:
                rows, _ = valid_dense_rows(bag, self.pairing_probe_patches, minimum=1)
                encoded = self.patch_encoder(rows.to(rna))
                left, right = feature_noise_pair(encoded, bag.patient_id,
                                                 ('<pairing-probe>', 0, len(encoded)), 0, .05)
                left, right = self.local_path_projector(left), self.local_path_projector(right)
            else:
                # Compare every query on the same reference patch representations.
                left = right = patch_probes[index]
            scores = pathway_pairing_scores(left, right, observed, donors, self.match_temperature,
                                            scorer=scorer, block_elements=PAIRING_SCORE_BLOCK_ELEMENTS)
            gates.append(self._gate_from_scores(scores, joint))
        return torch.stack(gates), eligible.sum(-1)

    def _gate_from_scores(self, scores, joint):
        return (joint_pathway_gate(scores) if joint else
                excess_gate(scores[0], scores[1:], scores.new_ones(len(scores)-1, dtype=torch.bool)))[0]

    def _allocate(self, path, rna, gate):
        return self.partition(path, rna, gate)

    def _routed_branches(self, path, rna, gate, reference_count, include_fused, mask=None):
        if mask is None:
            cp, cr, up, ur, mask = self._allocate(path, rna, gate)
        else:
            cp, cr, up, ur = path * mask, rna * mask, path * ~mask, rna * ~mask
        common_path, common_rna, private_path, private_rna = (x.mean(1) for x in (cp, cr, up, ur))
        basis = torch.cat((common_path, common_rna, private_path, private_rna), dim=-1)
        view = {'common_path': common_path, 'common_rna': common_rna,
                'private_path': private_path, 'private_rna': private_rna,
                'common_path_tokens': cp, 'common_rna_tokens': cr,
                'private_path_tokens': up, 'private_rna_tokens': ur,
                'basis': basis, 'common_mask': mask, 'common_count': mask.sum(-1),
                'pairing_gate': gate, 'pairing_reference_count': reference_count,
                'unimodal_path': path.mean(1), 'unimodal_rna': rna.mean(1),
                'joint': (path * rna).mean(1), 'synergy_path': path, 'synergy_rna': rna}
        if include_fused:
            view['fused'] = self.fusion(basis)
        return view

    def extract_view(self, bags, rna, chunk_size, *, view_seed=None, rna_noise=.05,
                     feature_noise=.05, rna_mask=None, include_fused=True):
        regions, rna_inputs = self._encode_view_inputs(
            bags, rna, chunk_size, view_seed, rna_noise, feature_noise, rna_mask, include_fused)
        path_views = self.local_path_projector(regions)
        rna_views = tuple(self.local_rna_projector(self.pathways(genes)) for genes in rna_inputs)
        gate, count = self._pairing_support(bags, rna_views[0])
        # Hold the detached rematching evidence fixed across both augmentations.
        # Each augmentation can still assign a different set of coordinates.
        return tuple(self._routed_branches(path, genes, gate, count,
                                          include_fused is True or (include_fused == 'augmented' and i > 0))
                     for i, (path, genes) in enumerate(zip(path_views, rna_views)))

    def adaptation_metadata(self):
        reference = self.pairing_reference
        return {
            'label': 'calibrated-adaptive-three-branch-dense',
            'decomposition': 'hard complementary coordinates per patient and pathway',
            'projected_dimensions': self.local_dim,
            'common_dimension_rule': 'logit(calibrated_gate) + 2 * signed_coordinate_agreement + learned_bias > 0',
            'minimum_private_dimensions': 1,
            'pairing_scorer': self.pairing_scorer,
            'patch_probe_budget': self.pairing_probe_patches,
            'reference_size': len(reference.queries),
            'reference_stratified': reference.stratified,
            'required_donors': reference.required_donors,
            'interaction_mode': self.interaction_mode,
            'interaction_reference': 'common/private hazard readout with a joint input-dependent partition',
            'synergy_estimator': False,
        }
