"""Controls for the patient-axis gate and its two-view mask decision."""

import torch

from dense_cohort_routing import CohortRouting


def test_cohort_calibration_detects_reproducible_positive_axis_and_reloads():
    generator = torch.Generator().manual_seed(723)
    path = torch.randn(2, 96, 1, 2, generator=generator)
    rna = torch.randn(path.shape, generator=generator)
    rna[0, :, 0, 1] = path[1, :, 0, 1]
    rna[1, :, 0, 1] = path[0, :, 0, 1]
    gate = CohortRouting(1, 2, 2, 1)
    gate.fit(path, rna, seed=11, noise=.05, rna_mask=None, permutations=255)
    assert gate.eligible.tolist() == [[False, True]]
    torch.testing.assert_close(gate.score[0, 1], torch.tensor(1.))
    copy = CohortRouting(1, 2, 2, 1)
    copy.load_state_dict(gate.state_dict(), strict=True)
    assert torch.equal(copy(path, rna), gate(path, rna))


def test_cohort_gate_preserves_fixed_mask_if_only_one_view_supports_flipping():
    gate = CohortRouting(1, 3, 3, 1)
    gate.ready.fill_(True)
    gate.eligible[0] = torch.tensor([True, True, False])
    gate.upper.fill_(.8)
    gate.lower.fill_(-.8)
    path = torch.ones(2, 2, 1, 3)
    rna = torch.tensor([[[[-1., 1., 1.]], [[.2, .2, 1.]]],
                        [[[-1., 1., 1.]], [[-1., 1., 1.]]]])
    assert gate(path, rna).squeeze(1).tolist() == [[False, True, False], [True, False, False]]


def test_cohort_permutation_removes_between_block_only_agreement():
    ids = torch.arange(96) % 2
    values = ids.float().expand(2, -1).reshape(2, 96, 1, 1)
    gate = CohortRouting(1, 1, 2, 0)
    report = gate.fit(values, values, seed=19, noise=0., rna_mask=None,
                      blocks=ids.tolist(), permutations=255)
    assert report['qualified_coordinates'] == 0
    assert report['within_block_wrong_pairs'] > 0
