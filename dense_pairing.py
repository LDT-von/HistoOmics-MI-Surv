"""Search-matched pairing evidence for the Dense pathology–RNA decomposition."""

import hashlib

import torch
from torch import nn
from torch.nn import functional as F


PAIRING_REFERENCE_SIZE = 16
PAIRING_PATCH_BUDGET = 128
PAIRING_MODES = ('fixed', 'calibrated', 'constant')
PAIRING_SCORERS = ('single_scale', 'multiscale')
PAIRING_CALIBRATORS = (*PAIRING_SCORERS, 'multiscale_joint')
PAIRING_SCORE_BLOCK_ELEMENTS = 1 << 20


def _patient_key(identity):
    digest = hashlib.sha256(identity.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], 'big') >> 1


def cross_view_search(left, right, queries, temperature, *, scorer='single_scale'):
    """Pool cosines in each view using the other view's soft patch selection.

    `left` and `right` index the same real patch rows. `queries` has one
    pathway token per column, including the eligible reference patients' queries.
    Multiscale scoring uses only this candidate set, symmetrically in the query index.
    """
    queries = F.normalize(queries, dim=-1).transpose(-1, -2)
    similarities_a = F.normalize(left, dim=-1) @ queries
    similarities_b = F.normalize(right, dim=-1) @ queries
    def at_scale(scale):
        from_a = ((similarities_a / scale).softmax(-2) * similarities_b).sum(-2)
        from_b = ((similarities_b / scale).softmax(-2) * similarities_a).sum(-2)
        return (from_a + from_b) / 2

    if scorer == 'single_scale':
        return at_scale(temperature)
    if scorer != 'multiscale':
        raise ValueError(f'Unknown pairing scorer: {scorer!r}')
    scores = torch.stack([at_scale(temperature * factor) for factor in (.25, 1., 4.)], dim=-2)
    mean = scores.mean(dim=-1, keepdim=True)
    spread = scores.std(dim=-1, unbiased=False, keepdim=True).clamp_min(1e-6)
    best = ((scores - mean) / spread).amax(dim=-2)
    # Keep gate margins in the score units of the original middle temperature.
    return mean[..., 1, :] + spread[..., 1, :] * best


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


def joint_pathway_gate(scores):
    """Gate each pathway against the strongest pathway of any eligible donor.

    Scores have shape [..., candidates, pathways], beginning with the observed
    candidate. Candidate normalization is symmetric within each pathway.
    """
    observed = scores[..., 0, :]
    donors = scores[..., 1:, :]
    if not donors.shape[-2] or scores.shape[-1] == 1:
        valid = torch.ones(donors.shape[:-1], dtype=torch.bool, device=scores.device)
        return excess_gate(observed, donors, valid)

    work = scores.to(torch.promote_types(scores.dtype, torch.float32))
    center = work.mean(dim=-2, keepdim=True)
    scale = work.std(dim=-2, unbiased=False).clamp_min(1e-6)
    normalized = (work - center) / scale.unsqueeze(-2)
    strongest = normalized[..., 1:, :].amax(dim=(-2, -1), keepdim=False)
    excess = (normalized[..., 0, :] - strongest[..., None]) * scale
    margin = (excess - 1e-6).clamp_min(0)
    return (margin / (margin + .05)).to(scores), (observed - excess).to(scores)


def decompose_pair(path, rna, gate, common_dim):
    """Common plus cross-modal residual and untouched private coordinates."""
    p, g = path[..., :common_dim], rna[..., :common_dim]
    common = gate[..., None] * ((p + g) / 2)
    path_residual = torch.cat((p - common, path[..., common_dim:]), dim=-1)
    rna_residual = torch.cat((g - common, rna[..., common_dim:]), dim=-1)
    return common, path_residual, rna_residual


class PairingReference(nn.Module):
    """Training RNA queries with same-patient exclusion and a saved inference snapshot."""

    def __init__(self, size, pathways, common_dim, *, stratified=False, required_donors=1):
        super().__init__()
        if type(size) is not int or size < 0 or (not stratified and not 1 <= size <= PAIRING_REFERENCE_SIZE):
            raise ValueError('Invalid pairing reference size')
        if type(required_donors) is not int or not 1 <= required_donors <= PAIRING_REFERENCE_SIZE:
            raise ValueError('Invalid required donor count')
        self.stratified = stratified
        self.required_donors = required_donors
        self.register_buffer('queries', torch.zeros(size, pathways, common_dim))
        self.register_buffer('keys', torch.full((size,), -1, dtype=torch.long))
        if stratified:
            self.register_buffer('stratum_keys', torch.full((size,), -1, dtype=torch.long))
            self.register_buffer('fit_rna', None, persistent=False)
            self.register_buffer('fit_keys', None, persistent=False)
            self.register_buffer('fit_stratum_keys', None, persistent=False)
        self.register_buffer('ready', torch.tensor(False))
        self.register_buffer('donor_rna', None, persistent=False)

    def _keys_for_rows(self, rna, identities, strata, group_size):
        if rna.ndim != 2 or len(identities) != len(rna):
            raise ValueError('One training RNA row per pairing reference patient required')
        keys = self.keys.new_tensor([_patient_key(identity) for identity in identities])
        if len(keys.unique()) != len(keys):
            raise ValueError('Pairing reference patients must be distinct')
        strata_keys = None
        if self.stratified:
            if strata is None or len(strata) != len(rna) or any(not isinstance(s, str) or not s.strip() for s in strata):
                raise ValueError('One nonempty stratum per pairing reference patient required')
            strata_keys = self.keys.new_tensor([_patient_key(stratum) for stratum in strata])
            _, counts = strata_keys.unique(return_counts=True)
            if (counts != group_size).any():
                raise ValueError('Every represented stratum must have the declared donor count')
        return keys, strata_keys

    def set_training_rows(self, rna, identities, strata=None):
        """Attach reference rows used for saved snapshots and unstratified training."""
        keys, strata_keys = self._keys_for_rows(rna, identities, strata, self.required_donors)
        if len(keys) != len(self.queries):
            raise ValueError('Reference rows must match the snapshot size')
        if self.stratified:
            self.stratum_keys.copy_(strata_keys)
        self.donor_rna = rna.detach().to(self.queries).clone()
        self.keys.copy_(keys)
        self.ready.fill_(False)

    def set_fit_rows(self, rna, identities, strata):
        """Attach the model-fit reference used only during stratified training."""
        if not self.stratified:
            raise ValueError('A separate model-fit reference requires stratified calibration')
        keys, strata_keys = self._keys_for_rows(rna, identities, strata, self.required_donors + 1)
        if torch.isin(keys, self.keys).any() or not torch.equal(strata_keys.unique(), self.stratum_keys.unique()):
            raise ValueError('Fit and reserved references must be disjoint and cover the same strata')
        self.fit_rna = rna.detach().to(self.queries).clone()
        self.fit_keys = keys
        self.fit_stratum_keys = strata_keys

    def _project(self, rna, tokenizer, projector):
        if not len(rna):
            return self.queries.new_empty((0, *self.queries.shape[1:]))
        return projector(tokenizer(rna))[..., :self.queries.shape[-1]]

    @torch.no_grad()
    def refresh(self, tokenizer, projector):
        if self.donor_rna is None:
            raise ValueError('Attach training-fold RNA rows before refreshing the pairing reference')
        self.queries.copy_(self._project(self.donor_rna, tokenizer, projector))
        self.ready.fill_(True)

    def _eligible(self, identities, strata, donor_keys, donor_strata):
        anchor_keys = self.keys.new_tensor([_patient_key(identity) for identity in identities])
        eligible = anchor_keys[:, None] != donor_keys
        if self.stratified:
            if strata is None:
                strata = [None] * len(identities)
            if len(strata) != len(identities):
                raise ValueError('Expected one query stratum per patient')
            strata_keys = self.keys.new_tensor([_patient_key(s) if isinstance(s, str) and s else -1 for s in strata])
            eligible &= strata_keys[:, None] == donor_strata
            eligible &= eligible.sum(-1, keepdim=True) >= self.required_donors
            eligible &= eligible.cumsum(-1) <= self.required_donors
        return eligible

    def eligible(self, identities, strata=None):
        if not bool(self.ready):
            raise ValueError('The pairing reference has no fitted query snapshot')
        return self._eligible(identities, strata, self.keys, getattr(self, 'stratum_keys', None))

    @torch.no_grad()
    def scoring_pool(self, tokenizer, projector, identities, strata):
        if self.training and self.stratified:
            if self.fit_rna is None:
                raise ValueError('Attach the model-fit reference before stratified training')
            queries = self._project(self.fit_rna, tokenizer, projector)
            return queries, self._eligible(identities, strata, self.fit_keys, self.fit_stratum_keys)
        if self.training:
            self.refresh(tokenizer, projector)
        return self.queries, self.eligible(identities, strata)
