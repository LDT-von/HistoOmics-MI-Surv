"""Independent CPU checks of the off-diagonal objective on synthetic inputs."""

import pytest
import torch

from scripts import offdiag234 as o


def test_u_center_hand_calculated_and_ignores_diagonal():
    # Off-diagonal row sums are 14, 19, 12, 27. The grand correction is
    # 72 / (3 * 2) = 12, and each row correction is its sum divided by 2.
    k = torch.tensor([
        [101., 2., 4., 8.],
        [2., -3., 3., 14.],
        [4., 3., 23., 5.],
        [8., 14., 5., 10.],
    ])
    expected = torch.tensor([
        [0., -2.5, 3., -.5],
        [-2.5, 0., -.5, 3.],
        [3., -.5, 0., -2.5],
        [-.5, 3., -2.5, 0.],
    ])
    zero_diag = k.clone().fill_diagonal_(0.)
    for matrix in (k, zero_diag):
        result = o.u_center(matrix)
        torch.testing.assert_close(result, expected, check_dtype=False)


def test_u_center_zero_sums_and_equivariance():
    generator = torch.Generator().manual_seed(13)
    x = torch.randn(7, 5, generator=generator)
    k = x @ x.T
    p = torch.tensor([5, 0, 4, 6, 3, 1, 2])
    result = o.u_center(k.clone())
    assert result.shape == k.shape
    assert torch.count_nonzero(result.diagonal()).item() == 0
    torch.testing.assert_close(result, result.T)
    torch.testing.assert_close(result.sum(1), result.new_zeros(7), atol=1e-5, rtol=0.)
    torch.testing.assert_close(o.u_center(k[p][:, p]), result[p][:, p], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_u_center_rejects_small_batches(n):
    with pytest.raises(ValueError):
        o.u_center(torch.eye(n))


def test_extra_loss_patient_permutation_and_gradient_boundaries():
    generator = torch.Generator().manual_seed(13)

    def leaf(*shape):
        return torch.randn(*shape, generator=generator, requires_grad=True)

    n, d = 8, 16
    views = (leaf(n, 4 * d), leaf(n, 4 * d))
    patches = [leaf(1, 11, d) for _ in range(n)]
    rna = leaf(n, 23)
    loss = o.extra_loss(views, patches, rna)
    assert loss.ndim == 0 and torch.isfinite(loss)

    p = torch.tensor([3, 1, 5, 0, 7, 6, 2, 4])
    reordered = o.extra_loss(
        tuple(view[p] for view in views), [patches[i] for i in p.tolist()], rna[p]
    )
    torch.testing.assert_close(reordered, loss, atol=1e-5, rtol=1e-5)

    loss.backward()
    for view in views:
        assert view.grad is not None and torch.isfinite(view.grad).all()
        assert torch.count_nonzero(view.grad[:, :3 * d]).item() > 0
        assert torch.count_nonzero(view.grad[:, 3 * d:]).item() == 0
    assert rna.grad is None
    assert all(patch.grad is None for patch in patches)


def test_high_dimensional_independent_geometry():
    g = torch.Generator().manual_seed(13)
    a = torch.randn(500, 8, 1024, generator=g)
    b = torch.randn(500, 8, 1024, generator=g)

    def centered(x):
        z = x - x.mean(dim=1, keepdim=True)
        return o.unit(z @ z.transpose(1, 2))

    def alignment(x, y, transform):
        return (transform(x) * transform(y)).sum((-2, -1)).mean().item()

    assert alignment(a, b, centered) > .98
    assert abs(alignment(a, b, o.relation)) < .05
    assert .40 < alignment(a, .7*a+.714*b, o.relation) < .60
    assert alignment(a, a, o.relation) == pytest.approx(1., abs=1e-6)
