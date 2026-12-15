"""CPU parity checks for resident paired views, fixed loss and batched Four CLS."""

import math

import pytest
import torch

from scripts import noon234 as n


CPU = torch.device("cpu")
MIXED = (256, 19, 256, 11, 19, 256, 31, 256, 11, 256, 256, 19, 31, 256, 256, 17)


@pytest.fixture(autouse=True)
def cpu_seed():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(13)
            yield
    finally:
        torch.set_num_threads(threads)


def make_data(lengths):
    assert len(lengths) == n.BATCH == 16
    generator = torch.Generator().manual_seed(13)
    base = n.m.base

    def view():
        return [base.RealBag(torch.randn(size, 16, generator=generator)) for size in lengths]

    model = base.FlexibleMIIB(width=16, rna_dim=23, heads=8).to(CPU).train()
    return model, view(), view(), torch.randn(16, 23, generator=generator)


@pytest.mark.parametrize("lengths", [(256,) * 16, MIXED], ids=["full", "mixed"])
def test_resident_matches_offdiag_batch(lengths):
    original, primary, alternate, rna = make_data(lengths)
    candidate = n.GroupedMIIB(width=16, rna_dim=23, heads=8)
    candidate.load_state_dict(original.state_dict())
    ix = torch.randperm(16, generator=torch.Generator().manual_seed(13))
    before = torch.get_rng_state()
    resident = n.Resident(primary, alternate, rna, CPU)
    assert torch.equal(before, torch.get_rng_state())

    ref, terms = n.o.ssl_batch(original, primary, alternate, rna, CPU, ix.clone())
    ref.backward()
    after = torch.get_rng_state()
    torch.set_rng_state(before)
    loss, actual = resident.batch(candidate, ix.clone())
    loss.backward()
    assert torch.equal(after, torch.get_rng_state())
    assert actual.keys() == terms.keys()
    torch.testing.assert_close(loss, ref, rtol=2e-5, atol=2e-6)
    for key, value in terms.items():
        torch.testing.assert_close(actual[key], value, rtol=2e-5, atol=2e-6, msg=key)

    params = dict(candidate.named_parameters())
    used = 0
    for name, ref_param in original.named_parameters():
        grad = params[name].grad
        assert (grad is None) == (ref_param.grad is None), name
        if grad is not None:
            assert torch.isfinite(grad).all(), name
            torch.testing.assert_close(grad, ref_param.grad, rtol=2e-4, atol=2e-5, msg=name)
            used += 1
    assert used > 0


def test_fixed_repeatable_without_changing_rng_or_batchnorm():
    model, primary, alternate, rna = make_data(MIXED)
    resident = n.Resident(primary, alternate, rna, CPU)
    # Use non-initial BN statistics so resetting to the defaults cannot pass.
    resident.batch(model, torch.arange(16))
    buffers = {k: v.clone() for k, v in model.named_buffers()}
    assert any("running_mean" in key for key in buffers)

    def measure():
        before = torch.get_rng_state()
        value = resident.fixed(model)
        assert isinstance(value, float) and math.isfinite(value)
        assert torch.equal(before, torch.get_rng_state())
        assert model.training
        for key, buf in model.named_buffers():
            assert torch.equal(buf, buffers[key]), key
        return value

    first = measure()
    torch.rand(37)
    assert measure() == first


def test_fast_encode_preserves_patient_order_for_mixed_bags():
    model, primary, _, rna = make_data(MIXED)
    model.eval().requires_grad_(False)
    settings = dict(patch_chunk_size=n.m.base.LENGTH)
    ix = torch.randperm(len(primary), generator=torch.Generator().manual_seed(13))
    bags = [primary[i] for i in ix.tolist()]
    reference = n.v.miib.encode_probe_features(model, primary, rna, settings, CPU)
    actual = n.fast_encode(model, bags, rna[ix], settings, CPU)
    assert actual.shape == (16, 64)
    torch.testing.assert_close(actual, reference[ix], rtol=2e-5, atol=2e-6)
