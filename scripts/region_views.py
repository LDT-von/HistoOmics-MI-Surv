"""Training-only substitution of the second clean MIIB view. The original model is unchanged at inference."""

from contextlib import contextmanager
from unittest.mock import patch

import torch

import comparison_miib as miib
from scripts.local_dss_cache import BatchedMIIB


def view_ids(k):
    """First and alternate training views, then two disjoint audit views if available."""
    if not isinstance(k, int) or k < 1:
        raise ValueError("Expected a positive integer number of bags")
    h = k // 2
    return (0, h, 1, h + 1) if k >= 4 else (0, h, None, None)


class RegionBatch(list):
    """Iterating this list always exposes the clean primary bags used for geometry."""

    def __init__(self, main, alternate):
        super().__init__(main)
        if (
            not main
            or len(main) != len(alternate)
            or any(x.shape != y.shape for x, y in zip(main, alternate))
        ):
            raise ValueError("Expected paired equal-size pathology inputs")
        self.alternate = alternate
        self.calls = 0

    def next_view(self):
        if self.calls >= 2:
            raise RuntimeError("Only two SSL views are defined")
        self.calls += 1
        return self if self.calls == 1 else self.alternate


class RegionMIIB(BatchedMIIB):
    def ssl_view(self, path, rna, sigma, *, return_cls=False, mask=None, return_tokens=False):
        if not isinstance(path, RegionBatch):
            raise ValueError("Training requires a primary and a secondary region")
        return super().ssl_view(path.next_view(), rna, sigma, return_cls=return_cls, mask=mask,
                                return_tokens=return_tokens)


@contextmanager
def region_training(primary, alternate):
    """Temporary single-process adapter around the shared MIIB training loop.

    The original load_patches function is also used inside no-grad linear probing.
    Only SSL batches of the exact training list can receive a second view.
    """
    if not primary or len(primary) != len(alternate):
        raise ValueError("Expected equally many clean and alternate training bags")
    load = miib.load_patches
    geometry = miib.cls_geometry_loss
    audit = dict(ssl_batches=0, paired_patients=0, geometry_batches=0)

    def paired(bags, indices, chunk_size, device):
        x = load(bags, indices, chunk_size, device)
        if bags is not primary or not torch.is_grad_enabled():
            return x
        y = load(alternate, indices, chunk_size, device)
        audit["ssl_batches"] += 1
        audit["paired_patients"] += len(indices)
        return RegionBatch(x, y)

    def checked_geometry(cls_views, patches, rna):
        if not isinstance(patches, RegionBatch) or patches.calls != 2:
            raise RuntimeError("Both regions must be used before the geometry loss")
        audit["geometry_batches"] += 1
        return geometry(cls_views, patches, rna)

    with (
        patch.object(miib, "FullQueryMIIB", RegionMIIB),
        patch.object(miib, "load_patches", paired),
        patch.object(miib, "cls_geometry_loss", checked_geometry),
    ):
        yield audit
