"""Synthetic contracts for outcome-blind site grouping and split serialization."""

import pytest
import torch

from scripts.local_dss_cache import SOURCE_MANIFEST, indices
from scripts.site_geometry_queue import site_orders, write_site_splits


@pytest.fixture
def cache():
    # Nonsequential dictionary insertion order tests patient index lookup.
    patients = {f"TCGA-{i % 33:02d}-{i:04d}": i for i in reversed(range(379))}
    return {"patients": patients, "source_hashes": {"manifest": SOURCE_MANIFEST}}


def assert_identical_orders(expected, actual):
    assert len(expected) == len(actual) == 5
    for (train, val), (other_train, other_val) in zip(expected, actual):
        torch.testing.assert_close(train, other_train, rtol=0, atol=0)
        torch.testing.assert_close(val, other_val, rtol=0, atol=0)


def test_grouping_uses_only_sites_and_partitions_every_patient(cache):
    orders = site_orders(cache)
    sites = {i: p.split("-")[1] for p, i in cache["patients"].items()}
    assert len(set(sites.values())) == 33
    all_val = []
    for train, val in orders:
        assert all(
            ix.device.type == "cpu" and ix.dtype == torch.long and ix.ndim == 1
            for ix in (train, val)
        )
        assert len(train) and len(val)
        assert sorted(train.tolist() + val.tolist()) == list(range(379))
        assert {sites[i] for i in train.tolist()}.isdisjoint(
            sites[i] for i in val.tolist()
        )
        all_val.extend(val.tolist())
    assert sorted(all_val) == list(range(379))

    time = torch.arange(379, dtype=torch.float32) + 1
    event = torch.arange(379) % 2
    assert_identical_orders(orders, site_orders(dict(cache, time=time, event=event)))
    assert_identical_orders(
        orders, site_orders(dict(cache, time=time.flip(0), event=1 - event))
    )


def test_splits_round_trip_in_exact_row_order_and_reject_overwrite(cache, tmp_path):
    directory = tmp_path / "folds"
    expected = site_orders(cache)
    assert not directory.exists()
    write_site_splits(cache, directory)
    assert_identical_orders(expected, indices(cache, directory))
    with pytest.raises((FileExistsError, ValueError)):
        write_site_splits(cache, directory)
    assert_identical_orders(expected, indices(cache, directory))


@pytest.mark.parametrize("invalid", ["OTHER-00-0000", "TCGA-X-0000", "TCGA-XYZ-0000"])
def test_rejects_malformed_site_id(cache, invalid):
    patients = cache["patients"]
    patients[invalid] = patients.pop("TCGA-00-0000")
    with pytest.raises(ValueError):
        site_orders(cache)
