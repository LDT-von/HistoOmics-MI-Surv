"""Generated-data fixtures for the routed (two-scale common/private) study.

CPU only. Every value here is synthetic: no patient data, no CUDA and no
external checkpoint is read.  The fixtures were historically defined in the
Dense-family scripts, which have been removed from the repository; the routed
baseline keeps using the same generators so that its recorded studies stay
reproducible.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from sksurv.metrics import concordance_index_censored

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cancer_parity import discrete_nll, discrete_survival, dct_risk
from uni_views.core import view_codes


SCENARIOS = ('xor', 'shared_plus_xor', 'continuous_redundancy', 'null')
SEEDS = (241, 251, 263)
TRAIN, TEST, DONORS, PATCHES = 96, 192, 8, 12
BATCH, CHUNK = 16, 16
GENE_GROUPS = [[0, 1], [0, 2], [1, 3], [4, 5]]
DIMENSION, HIDDEN, BINS, TOKENS = 2, 8, 3, 3


def generate(scenario, n, seed):
    """Generate paired token-level pathology/RNA tensors and censored outcomes."""
    generator = torch.Generator().manual_seed(seed)
    raw = torch.randint(0, 2, (n, 3), generator=generator)
    p, g, shared = (2 * raw[:, j].float() - 1 for j in range(3))
    if scenario == 'redundancy':
        g = p.clone()
    elif scenario == 'correlated_xor':
        g = torch.where(torch.rand(n, generator=generator) < .85, p, -p)
    elif scenario == 'continuous_redundancy':
        p = torch.randn(n, generator=generator)
        g = p.clone()
    if scenario in ('xor', 'correlated_xor'):
        effect = p * g
    elif scenario == 'redundancy':
        effect = p
    elif scenario == 'path_only':
        effect = p
    elif scenario == 'rna_only':
        effect = g
    elif scenario == 'shared_plus_xor':
        effect = .7 * shared + 1.0 * p * g
    elif scenario == 'continuous_redundancy':
        # Each modality alone has exactly the whole generator signal Z^2 - 1.
        effect = (.8 * (p.square()-1)).clamp(-1., 3.)
    elif scenario == 'null':
        effect = torch.zeros(n)
    else:
        raise ValueError(scenario)
    if scenario == 'shared_plus_xor':
        pn, gn = shared, shared
    else:
        pn = torch.randn(n, generator=generator)
        gn = torch.randn(n, generator=generator)
    path = torch.stack((p, pn), dim=1)[:, None, :].expand(-1, TOKENS, -1).clone()
    rna = torch.stack((g, gn), dim=1)[:, None, :].expand(-1, TOKENS, -1).clone()
    path += .05 * torch.randn(path.shape, generator=generator)
    rna += .05 * torch.randn(rna.shape, generator=generator)
    if scenario == 'continuous_redundancy':
        path[:, :, 0] = p[:, None]
        rna[:, :, 0] = p[:, None]

    oracle_logits = torch.tensor([-1.25, -1.10, -.95])[None, :] + effect[:, None]
    hazards = oracle_logits.sigmoid()
    hits = torch.rand((n, BINS), generator=generator) < hazards
    event_time = torch.full((n,), BINS, dtype=torch.long)
    for t in range(BINS):
        event_time = torch.where((event_time == BINS) & hits[:, t], t, event_time)
    # Censoring happens after a full bin; 2 also gives administrative censoring
    # at the study end when no event was observed in any bin.
    cut = torch.rand(n, generator=generator)
    censor_time = torch.where(cut < .15, 0, torch.where(cut < .30, 1, 2))
    event_observed = event_time <= censor_time
    label = torch.where(event_observed, event_time, censor_time).long()
    censorship = (~event_observed).float()
    return {'path': path, 'rna': rna, 'label': label, 'censorship': censorship,
            'oracle_logits': oracle_logits, 'effect': effect}


class ImageBag:
    """A synthetic patch bag with the cached UNI view contract."""

    view_source = 'cached_uni'
    distinct_d4_views = True
    padding = 0

    def __init__(self, identity, image_rows, seed):
        self.patient_id = identity
        views = {'features_reference': image_rows, 'features_a': [], 'features_b': []}
        for index, image in enumerate(image_rows):
            a, b = view_codes(seed, identity, index, distinct_views=True)
            for code, name in zip((a, b), ('features_a', 'features_b')):
                reflected = image.flip((-1,)) if code >= 4 else image
                views[name].append(reflected.rot90(code % 4, dims=(-2, -1)))
            if a == b or torch.equal(views['features_a'][-1], views['features_b'][-1]):
                raise AssertionError('Expected distinct transformations of this asymmetric synthetic patch')
        # A deterministic image encoder keeps global color and a spatial grid.
        self.features = {}
        for name, images in views.items():
            images = images if isinstance(images, torch.Tensor) else torch.stack(images)
            self.features[name] = torch.cat((images.mean(dim=(-1, -2)), images.flatten(1)), dim=-1)
        self.n_patches, self.feature_dim = self.features['features_reference'].shape

    def blocks(self, size):
        for start in range(0, self.n_patches, size):
            yield self.patient_id, start, min(start + size, self.n_patches)

    def read_block(self, block, names):
        return tuple(self.features[name][block[1]:block[2]] for name in names)


def cohort(scenario, size, seed, split):
    """Build one synthetic cohort with bags, RNA and censored outcomes."""
    rows = generate(scenario, size, seed)
    generator = torch.Generator().manual_seed(seed + 100_000)
    images = .35 * torch.randn(size, PATCHES, 3, 4, 4, generator=generator)
    images -= images.mean(dim=(-1, -2), keepdim=True)
    morphology = rows['path'].mean(1)
    images[:, :, :2] += morphology[:, None, :, None, None]
    rna = torch.randn(size, 6, generator=generator)
    rna[:, :2] = rows['rna'].mean(1)
    bags = [ImageBag(f'{split}:{i}', image_rows, seed) for i, image_rows in enumerate(images)]
    return {**rows, 'bags': bags, 'rna': rna}


def nll(logits, data):
    return discrete_nll(logits, data['label'], data['censorship'], alpha=0.)


def metrics(logits, data):
    survival = discrete_survival(logits)
    c_index = concordance_index_censored((data['censorship'] == 0).numpy(),
                                         data['label'].numpy(), dct_risk(survival.numpy()))[0]
    return {'nll': float(nll(logits, data)), 'c_index': float(c_index)}
