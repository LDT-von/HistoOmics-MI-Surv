"""Compare cached paired attention with explicit token concatenation on synthetic CPU inputs."""

import pytest
import torch
from torch.nn import functional as F

from comparison_miib import FullQueryMIIB
from scripts.factorized_miib import pool_pairs, prepare_pool


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def example(heads=2):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(65)
        model = FullQueryMIIB(width=8, rna_dim=13, heads=heads).cpu().eval()
        model.path_type.normal_(std=0.2)
        path = torch.randn(5, 7, 8) + model.path_type
        rna = model.rna_input(torch.randn(5, 13))
    return model, path, rna


def compare(pool, state, path, rna, i, j, *, atol=1e-5):
    expected = pool(torch.cat((path[i], rna[j]), dim=1))
    result = pool_pairs(pool, state, i, j, bf16=False)
    assert result.shape == (len(i), path.size(-1))
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=atol)
    return result


@pytest.mark.parametrize("branch", ["fusion", "synergy"])
@pytest.mark.parametrize("heads", [2, 4])
@torch.no_grad()
def test_exact_pairs_reused_across_shuffled_queries(branch, heads):
    model, path, rna = example(heads)
    pool = getattr(model, branch)
    state = prepare_pool(pool, path, rna)
    # Repeated pairs, independent row/column order, and arbitrary query count.
    i = torch.tensor([4, 0, 4, 2, 3, 1, 0, 4])
    j = torch.tensor([1, 3, 0, 2, 1, 4, 3, 1])
    result = compare(pool, state, path, rna, i, j)
    torch.testing.assert_close(result[0], result[-1])
    # Every cross-patient combination, followed by a singleton query on the same cache.
    ids = torch.arange(len(path))
    compare(pool, state, path, rna, ids.repeat_interleave(len(ids)), ids.repeat(len(ids)))
    compare(pool, state, path, rna, i[:1], j[:1])


@pytest.mark.parametrize("branch", ["fusion", "synergy"])
@torch.no_grad()
def test_large_attention_scores_remain_finite(branch):
    model, path, rna = example()
    pool = getattr(model, branch)
    attention = pool.attention
    width = path.size(-1)
    # Scale queries after LayerNorm. Scaling raw inputs alone would be normalized away.
    attention.in_proj_weight[:width].mul_(256)
    tokens = torch.cat((pool.cls.expand(len(path), -1, -1), path, rna), dim=1)
    qkv = F.linear(pool.before_attention(tokens), attention.in_proj_weight, attention.in_proj_bias)
    q, k, _ = (a.reshape(len(path), len(tokens[0]), 2, 4).transpose(1, 2) for a in qkv.chunk(3, dim=-1))
    scores = (q[:, :, :1] @ k.transpose(-1, -2)) / 2
    assert scores.max() > 100 and scores.min() < -100
    i, j = torch.tensor([4, 3, 0, 2, 1, 1]), torch.tensor([4, 0, 3, 2, 1, 4])
    compare(pool, prepare_pool(pool, path, rna), path, rna, i, j, atol=1e-4)


@torch.no_grad()
def test_unselected_rows_cannot_change_fixed_pair():
    model, path, rna = example()
    pool = model.fusion
    ids = torch.tensor([2, 3, 4])
    original = compare(pool, prepare_pool(pool, path, rna), path, rna, ids, ids)
    changed_path, changed_rna = path.clone(), rna.clone()
    changed_path[3].neg_()
    changed_rna[4].neg_()
    changed = compare(
        pool,
        prepare_pool(pool, changed_path, changed_rna),
        changed_path,
        changed_rna,
        ids,
        ids,
    )
    torch.testing.assert_close(changed[0], original[0], rtol=0, atol=0)
    assert not torch.equal(changed[1], original[1])
    assert not torch.equal(changed[2], original[2])


@torch.no_grad()
def test_incompatible_patient_counts_or_widths_are_rejected():
    model, path, rna = example()
    # Unequal modality sequence lengths are expected. Patients and widths must agree.
    for p, r in (
        (path[:-1], rna),
        (path, rna[:-1]),
        (path[:, :, :-1], rna),
        (path, rna[:, :, :-1]),
    ):
        with pytest.raises(ValueError):
            prepare_pool(model.fusion, p, r)
