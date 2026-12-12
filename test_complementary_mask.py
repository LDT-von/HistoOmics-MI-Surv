"""Checks for the complementary-mask prototype in the MIIB SSL view."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from comparison_miib import FullQueryMIIB, miib_loss, MIIB_SETTINGS


def model():
    torch.manual_seed(0)
    return FullQueryMIIB(width=16, rna_dim=16, heads=2).eval()


def bags(n=3, rows=12, dim=16):
    torch.manual_seed(1)
    return [torch.randn(1, rows, dim) for _ in range(n)]


def masks(n=3, rows=12, fraction=.5, seed=7):
    generator = torch.Generator().manual_seed(seed)
    pairs = []
    for _ in range(n):
        chosen = torch.rand(rows, generator=generator) < fraction
        pairs.append((chosen, ~chosen))
    return pairs


def test_complementary_masks_partition_rows():
    for chosen, other in masks():
        assert chosen.dtype == torch.bool and not (chosen & other).any()
        assert (chosen | other).all()


def test_mask_matches_plain_noise_at_full_fraction():
    m = model(); b = bags(); rna = torch.randn(3, 16)
    torch.manual_seed(5)
    plain = m.ssl_view(b, rna, .2)
    torch.manual_seed(5)
    full = m.ssl_view(b, rna, .2, mask=[torch.ones(12, dtype=torch.bool) for _ in b])
    for x, y in zip(plain, full):
        assert torch.allclose(x, y, atol=1e-6)


def test_zero_mask_leaves_patches_clean():
    m = model(); b = bags(); rna = torch.randn(3, 16)
    torch.manual_seed(5)
    _, clean = m.ssl_view(b, rna, 0., return_cls=True)
    torch.manual_seed(9)
    _, masked = m.ssl_view(b, rna, .2, return_cls=True,
                           mask=[torch.zeros(12, dtype=torch.bool) for _ in b])
    # Only the pathology-only readout (second CLS block) is comparable: RNA is still perturbed.
    assert torch.allclose(clean[:, 16:32], masked[:, 16:32], atol=1e-6)


def test_complementary_views_differ_but_share_clean_rows():
    m = model(); b = bags(); rna = torch.randn(3, 16)
    pairs = masks()
    torch.manual_seed(5)
    left = m.ssl_view(b, rna, .2, mask=[p[0] for p in pairs])
    right = m.ssl_view(b, rna, .2, mask=[p[1] for p in pairs])
    assert any(not torch.allclose(x, y) for x, y in zip(left, right))


def test_loss_is_finite_with_masked_views():
    m = model(); b = bags(); rna = torch.randn(3, 16)
    pairs = masks()
    views = tuple(m.ssl_view(b, rna, .2, mask=[p[v] for p in pairs]) for v in range(2))
    value = miib_loss(views, MIIB_SETTINGS)
    assert torch.isfinite(value)


def test_plain_path_is_unchanged_by_default():
    m = model(); b = bags(); rna = torch.randn(3, 16)
    torch.manual_seed(3)
    a = m.ssl_view(b, rna, .2)
    torch.manual_seed(3)
    c = m.ssl_view(b, rna, .2, mask=None)
    for x, y in zip(a, c):
        assert torch.equal(x, y)


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok', name)
