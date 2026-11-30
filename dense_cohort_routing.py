"""Frozen, patient-axis calibration of a two-view Dense coordinate mask."""

import math

import torch
from torch import nn


COHORT_PERMUTATIONS = 2047
COHORT_ALPHA = .05


def _holm(p):
    ordered, indices = p.flatten().sort()
    remaining = torch.arange(len(ordered), 0, -1, dtype=ordered.dtype)
    return torch.empty_like(ordered).scatter_(0, indices, (ordered * remaining).cummax(0).values.clamp(max=1)).reshape_as(p)


class CohortRouting(nn.Module):
    def __init__(self, pathways, width, rna_dim, fixed_common):
        super().__init__()
        self.fixed_common = fixed_common
        self.register_buffer('eligible', torch.zeros(pathways, width, dtype=torch.bool))
        for name in ('score', 'p_adjusted', 'lower', 'upper'):
            self.register_buffer(name, torch.zeros(pathways, width))
        self.register_buffer('mean', torch.zeros(2, 2, pathways, width))
        self.register_buffer('scale', torch.ones(2, 2, pathways, width))
        self.register_buffer('rna_mask', torch.ones(rna_dim, dtype=torch.bool))
        self.register_buffer('view_seed', torch.tensor(0, dtype=torch.long))
        self.register_buffer('noise', torch.tensor(.05, dtype=torch.float64))
        self.register_buffer('ready', torch.tensor(False))

    @torch.no_grad()
    def fit(self, path, rna, *, seed, noise, rna_mask, blocks=None, permutations=None):
        # Input layout is [A/B, patients, pathways, coordinates].
        if (path.shape != rna.shape or path.ndim != 4 or path.shape[0] != 2
                or path.shape[2:] != self.score.shape or path.shape[1] < 6
                or not torch.isfinite(path).all() or not torch.isfinite(rna).all()):
            raise ValueError('Cohort routing needs finite aligned A/B tensors from at least six calibration patients')
        if bool(self.ready):
            raise ValueError('Cohort routing has already been calibrated')
        minimum = math.ceil(self.score.numel() / COHORT_ALPHA) - 1
        if permutations is None:
            permutations = max(COHORT_PERMUTATIONS, minimum)
        if type(permutations) is not int or permutations < minimum:
            raise ValueError('Permutation count cannot resolve the first Holm cutoff')
        path, rna = path.detach().cpu().double(), rna.detach().cpu().double()
        n = path.shape[1]
        blocks = ['all'] * n if blocks is None else list(blocks)
        if len(blocks) != n:
            raise ValueError('One exchangeability block is required for each calibration patient')
        rng = torch.Generator().manual_seed(seed)
        halves = torch.randperm(n, generator=rng).tensor_split(2)
        strata, normalized, stable = [], [], torch.ones_like(self.eligible, device='cpu')
        for rows in halves:
            groups = {}
            for position, row in enumerate(rows.tolist()):
                groups.setdefault(blocks[row], []).append(position)
            group_indices = [torch.tensor(group) for group in groups.values()]
            strata.append(group_indices)
            # Remove block means so stable differences between centers cannot trigger the gate.
            p, r = path[:, rows].clone(), rna[:, rows].clone()
            for indices in group_indices:
                p[:, indices] -= p[:, indices].mean(1, keepdim=True)
                r[:, indices] -= r[:, indices].mean(1, keepdim=True)
            pn, rn = p.norm(dim=1), r.norm(dim=1)
            stable &= ((pn > 1e-8) & (rn > 1e-8)).all(0)
            normalized.append((p / pn.clamp_min(1e-8)[:, None], r / rn.clamp_min(1e-8)[:, None]))

        def concordance(p, r):
            # The patient axis is -3 in both the observed and batched permuted tensors.
            return torch.minimum((p[0] * r[1]).sum(-3), (p[1] * r[0]).sum(-3))

        observed = torch.stack([concordance(p, r) for p, r in normalized]).amin(0)
        exceedances = torch.zeros_like(observed, dtype=torch.long)
        for start in range(0, permutations, 64):
            count = min(64, permutations - start)
            null = []
            for (p, r), groups in zip(normalized, strata):
                indices = torch.arange(p.shape[1]).expand(count, -1).clone()
                for group in groups:
                    order = torch.rand(count, len(group), generator=rng).argsort(dim=1)
                    indices[:, group] = group[order]
                null.append(concordance(p[:, None], r[:, indices]))
            exceedances += (torch.minimum(*null) >= observed - 1e-12).sum(0)
        adjusted = _holm((1 + exceedances.double()) / (permutations + 1))

        means, scales = [], []
        for values in (path, rna):
            means.append(values.mean(dim=1))
            scales.append(values.std(dim=1, unbiased=False).clamp_min(1e-8))
        pz = (path - means[0][:, None]) / scales[0][:, None]
        rz = (rna - means[1][:, None]) / scales[1][:, None]
        source, donor = [], []
        for rows, groups in zip(halves, strata):
            for group in groups:
                members = rows[group]
                a, b = torch.where(~torch.eye(len(members), dtype=torch.bool))
                source.extend(members[a].tolist())
                donor.extend(members[b].tolist())
        upper, lower = torch.ones_like(observed), -torch.ones_like(observed)
        eligible = stable & (observed > 0) & (adjusted <= COHORT_ALPHA)
        if not source:
            eligible.zero_()
        else:
            source, donor = torch.tensor(source), torch.tensor(donor)
            # Only qualified coordinates need local cutoffs. Use same-block nonself pairs.
            for j, d in eligible.nonzero().tolist():
                a = pz[0, source, j, d] * rz[1, donor, j, d]
                b = pz[1, source, j, d] * rz[0, donor, j, d]
                upper[j, d] = torch.quantile(torch.minimum(a, b), .95).clamp_min(1e-8)
                lower[j, d] = torch.quantile(torch.maximum(a, b), .05).clamp_max(-1e-8)
        self.mean.copy_(torch.stack(means))
        self.scale.copy_(torch.stack(scales))
        self.score.copy_(observed)
        self.p_adjusted.copy_(adjusted)
        self.eligible.copy_(eligible)
        self.upper.copy_(upper)
        self.lower.copy_(lower)
        if rna_mask is not None:
            self.rna_mask.copy_(rna_mask)
        self.view_seed.fill_(seed)
        self.noise.fill_(noise)
        self.ready.fill_(True)
        return {'patients': n, 'group_sizes': [len(rows) for rows in halves], 'permutations': permutations,
                'alpha_holm': COHORT_ALPHA, 'qualified_coordinates': int(eligible.sum()),
                'tested_coordinates': int(eligible.numel()), 'within_block_wrong_pairs': len(source)}

    def forward(self, path, rna):
        if not bool(self.ready):
            raise RuntimeError('Cohort routing must be calibrated before use')
        p = (path - self.mean[0, :, None]) / self.scale[0, :, None]
        r = (rna - self.mean[1, :, None]) / self.scale[1, :, None]
        a, b = p[0] * r[1], p[1] * r[0]
        add = self.eligible & (torch.minimum(a, b) >= self.upper)
        remove = self.eligible & (torch.maximum(a, b) <= self.lower)
        fixed = torch.arange(path.shape[-1], device=path.device) < self.fixed_common
        return (fixed | add) & ~remove
