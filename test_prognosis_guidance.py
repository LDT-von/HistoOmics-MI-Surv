"""The research arm must reuse MIIB's view and route only training supervision into the encoder."""
import torch

from cancer_parity import discrete_nll
from comparison_miib import FullQueryMIIB


def test_guided_view_reuses_rng_and_returns_the_survival_readout_order():
    torch.manual_seed(31)
    model = FullQueryMIIB(width=8, rna_dim=13, heads=2).eval()
    bags = [torch.randn(1, 5, 8) for _ in range(4)]
    rna = torch.randn(4, 13)
    rng = torch.get_rng_state()
    original = model.ssl_view(bags, rna, .2)
    after_original = torch.get_rng_state()
    torch.set_rng_state(rng)
    projected, _ = model.ssl_view(bags, rna, .2, return_cls=True)
    assert torch.equal(after_original, torch.get_rng_state())
    for old, new in zip(original, projected):
        torch.testing.assert_close(old, new, atol=0, rtol=0)
    _, clean = model.ssl_view(bags, rna, 0., return_cls=True)
    torch.testing.assert_close(clean, model.four_cls(bags, rna), atol=0, rtol=0)


def test_zero_initial_head_routes_dss_to_both_pools_after_first_update():
    torch.manual_seed(7)
    model = FullQueryMIIB(width=8, rna_dim=13, heads=2)
    bags = [torch.randn(1, 5, 8) for _ in range(4)]
    _, features = model.ssl_view(bags, torch.randn(4, 13), .2, return_cls=True)
    head = torch.nn.Linear(32, 4)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    target = torch.tensor([0, 1, 2, 3])
    censor = torch.tensor([0, 1, 1, 0])
    pools = (model.fusion.cls, model.synergy.cls)
    loss = discrete_nll(head(features).double(), target, censor) * .1
    grads = torch.autograd.grad(loss, (*pools, head.weight, head.bias), retain_graph=True)
    assert all(g.count_nonzero() == 0 for g in grads[:2])
    with torch.no_grad():
        head.weight.sub_(.01 * grads[2])
        head.bias.sub_(.01 * grads[3])
    later = discrete_nll(head(features).double(), target, censor) * .1
    for g in torch.autograd.grad(later, pools):
        assert torch.isfinite(g).all() and g.norm() > 0
