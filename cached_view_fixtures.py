"""Shared helpers for the cached-UNI CLI tests.

The synthetic slide fixture, the deterministic feature encoder and the CSV
reader live here so that the routed and legacy cached-view tests share one
definition instead of importing from a test module.
"""
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from test_uni_views import FakeSlide


class SyntheticSlide(FakeSlide):
    """A synthetic slide whose pixels vary per patient."""

    def __init__(self, path):
        super().__init__(path)
        self.patient_number = int(Path(path).stem[1:])

    def read_region(self, xy, level, size):
        pixels = np.array(super().read_region(xy, level, size))
        offsets = self.patient_number * np.array([19, 31, 41])
        pixels[:, :, :3] = (pixels[:, :, :3] + offsets) % 256
        return Image.fromarray(pixels)


def encode_fixture(images):
    # Keep samples from all three color channels and both image axes.
    return np.ascontiguousarray(images.reshape(len(images), -1)[:, ::147])


def read_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))
