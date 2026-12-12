"""Synthetic CPU contracts for RNA-conditioned pathology routing in the Synergy branch."""

import math

import pytest
import torch

from scripts.local_dss_cache import BatchedMIIB
from scripts.rna_query import RNAQueryAttention, RNAQueryMIIB


@pytest.fixture(autouse=True)
def cpu_rng():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(46)
            yield
    finally:
        torch.set_num_threads(previous)


def models():
    rng = torch.get_rng_state()
    original = BatchedMIIB(width=8, rna_dim=13, heads=2)
    after = torch.get_rng_state()
    torch.set_rng_state(rng)
    query = RNAQueryMIIB(width=8, rna_dim=13, heads=2)
    assert torch.equal(torch.get_rng_state(), after)
    return original, query


def bags(count=4, patches=5):
    return [torch.randn(1, patches, 8) for _ in range(count)], torch.randn(count, 13)


def test_initialization_preserves_parameters_buffers_order_and_rng():
    original, query = models()
    assert list(dict(original.named_parameters())) == list(dict(query.named_parameters()))
    assert list(original.state_dict()) == list(query.state_dict())
    torch.testing.assert_close(query.state_dict(), original.state_dict(), rtol=0, atol=0)
    assert type(query.fusion.attention) is type(original.fusion.attention)
    assert isinstance(query.synergy.attention, RNAQueryAttention)
    assert query.synergy.attention.conditioned


@pytest.mark.parametrize("conditioned", [False, True])
def test_noisy_training_view_changes_only_the_enabled_synergy_branch(conditioned):
    original, query = models()
    query.synergy.attention.conditioned = conditioned
    path, rna = bags()
    rng = torch.get_rng_state()
    old_view, old_cls = original.ssl_view(path, rna, 0.2, return_cls=True)
    after = torch.get_rng_state()
    torch.set_rng_state(rng)
    view, cls = query.ssl_view(path, rna, 0.2, return_cls=True)
    assert torch.equal(torch.get_rng_state(), after)
    torch.testing.assert_close(old_view[:3], view[:3], atol=0, rtol=0)
    torch.testing.assert_close(old_cls[:, :24], cls[:, :24], atol=0, rtol=0)
    if conditioned:
        assert not torch.allclose(old_cls[:, 24:], cls[:, 24:])
        assert not torch.allclose(old_view[3], view[3])
    else:
        torch.testing.assert_close(old_cls, cls, atol=0, rtol=0)
        torch.testing.assert_close(old_view, view, atol=0, rtol=0)


@torch.no_grad()
def test_one_pathology_patch_has_no_routing_choice():
    original, query = models()
    path, rna = bags(patches=1)
    reference = original.eval().four_cls(path, rna)
    torch.testing.assert_close(query.eval().four_cls(path, rna), reference, rtol=0, atol=1e-6)


def controlled_example():
    # Two heads with identity projections and nonzero query bias. Only RNA differs.
    a = RNAQueryAttention(width=4, heads=2, rna_tokens=2)
    with torch.no_grad():
        a.in_proj_weight.copy_(torch.eye(4).repeat(3, 1))
        a.in_proj_bias.zero_()
        a.in_proj_bias[:4].copy_(torch.tensor([0.25, 0.05, 0.25, 0.05]))
        a.out_proj.weight.copy_(torch.eye(4))
        a.out_proj.bias.zero_()
    fixed = torch.tensor([[1.0, 0.0], [0.25, 1.0], [-0.25, -1.0]]).repeat(2, 1, 2)
    rna = torch.stack([torch.ones(2, 4), -torch.ones(2, 4)])
    return a, torch.cat((fixed, rna), dim=1)


def test_rna_can_reverse_patch_order_while_preserving_each_modality_mass():
    a, tokens = controlled_example()
    old, new, _ = a.routing(tokens)
    # Both heads have identical two-dimensional projections in this fixture.
    # Compute the softmaxes independently, including the query bias only once.
    x = tokens[:, :, :2]
    bias = torch.tensor([0.25, 0.05])
    old_q = x[:, 0] + bias
    new_q = (x[:, 0] + x[:, -2:].sum(1) / math.sqrt(2)) / math.sqrt(2) + bias
    original = ((old_q[:, None] * x).sum(-1) / math.sqrt(2)).softmax(-1)
    conditional = ((new_q[:, None] * x[:, 1:3]).sum(-1) / math.sqrt(2)).softmax(-1)
    expected = original.clone()
    expected[:, 1:3] = conditional * original[:, 1:3].sum(1, keepdim=True)
    torch.testing.assert_close(old, original[:, None, None, :].expand_as(old))
    torch.testing.assert_close(new, expected[:, None, None, :].expand_as(new))
    torch.testing.assert_close(new[..., :1], old[..., :1], rtol=0, atol=0)
    torch.testing.assert_close(new[..., -2:], old[..., -2:], rtol=0, atol=0)
    torch.testing.assert_close(new[..., 1:3].sum(-1), old[..., 1:3].sum(-1))
    torch.testing.assert_close(new.sum(-1), torch.ones_like(new[..., 0]))
    old_ratio = old[..., 1] / old[..., 2]
    torch.testing.assert_close(old_ratio[0], old_ratio[1])
    assert not torch.allclose(old[0, ..., 1:3].sum(-1), old[1, ..., 1:3].sum(-1))
    assert (new[0, ..., 1] > new[0, ..., 2]).all()
    assert (new[1, ..., 1] < new[1, ..., 2]).all()
    pooled = (expected.unsqueeze(-1) * tokens).sum(1, keepdim=True)
    torch.testing.assert_close(a(tokens), pooled)


@pytest.mark.parametrize("k", [1, 3])
@torch.no_grad()
def test_distinct_heads_preserve_individual_token_weights_outside_pathology(k):
    attention = RNAQueryAttention(width=8, heads=4, rna_tokens=k)
    attention.in_proj_bias.normal_(std=0.3)
    tokens = torch.randn(3, 1 + 5 + k, 8)
    old, new, values = attention.routing(tokens)
    assert old.shape == new.shape == (3, 4, 1, 6 + k)
    assert not torch.allclose(old[:, 0], old[:, 1])
    torch.testing.assert_close(new[..., 0], old[..., 0], rtol=0, atol=0)
    torch.testing.assert_close(new[..., -k:], old[..., -k:], rtol=0, atol=0)
    torch.testing.assert_close(new[..., 1:6].sum(-1), old[..., 1:6].sum(-1))
    assert (new >= 0).all()
    for enabled, weights in ((False, old), (True, new)):
        attention.conditioned = enabled
        reference = attention.out_proj((weights @ values).transpose(1, 2).reshape(3, 1, 8))
        torch.testing.assert_close(attention(tokens), reference)


def test_patch_preferences_receive_rna_gradients_only_with_conditioning():
    a, tokens = controlled_example()
    tokens.requires_grad_()
    old, new, _ = a.routing(tokens)

    # A raw patch weight also depends on the RNA softmax denominator.
    # Restrict to the within-pathology share to isolate relative preferences.
    def first_share(w):
        return (w[..., 1] / w[..., 1:3].sum(-1)).sum()

    base = torch.autograd.grad(first_share(old), tokens, retain_graph=True)[0]
    changed = torch.autograd.grad(first_share(new), tokens)[0]
    assert base[:, -2:].abs().max() < 1e-6
    assert torch.isfinite(changed).all()
    assert (changed[:, -2:].norm(dim=-1) > 1e-4).all()


def test_clean_synergy_backpropagates_to_both_inputs_and_qkv():
    _, model = models()
    path, rna = bags()
    path = [p.requires_grad_() for p in path]
    rna.requires_grad_()
    synergy = model.four_cls(path, rna)[:, 24:]
    loss = (synergy * torch.arange(8)).sum()
    loss.backward()
    qkv_grad = model.synergy.attention.in_proj_weight.grad
    for grad in [rna.grad, *(p.grad for p in path), *qkv_grad.chunk(3)]:
        assert torch.isfinite(grad).all() and grad.norm() > 0


@torch.no_grad()
def test_other_validation_patients_cannot_change_fixed_patient():
    _, query = models()
    query.eval()
    path, rna = bags()
    original = query.four_cls(path, rna)
    path[1].neg_()
    rna[2].neg_()
    changed = query.four_cls(path, rna)
    torch.testing.assert_close(changed[[0, 3]], original[[0, 3]], rtol=0, atol=0)
    for row in (1, 2):
        assert not torch.allclose(changed[row, 24:], original[row, 24:])
    solo = query.four_cls(path[:1], rna[:1])
    torch.testing.assert_close(solo, original[:1], rtol=1e-5, atol=1e-6)
