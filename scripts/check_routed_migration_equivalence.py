"""Verify the routed migration preserves the original Dense-family primitives.

The routed baseline no longer imports the Dense architecture family.  The
Dense modules have been deleted from the repository, so this script restores
them from the pre-deletion Git revision into a temporary directory and checks
that the migrated primitives in ``routed_shared`` are numerically identical
to the originals they replace.

The comparison is a source-level regression check, not a clinical result.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The last revision in which the Dense architecture family was still present.
PRE_DELETION_REVISION = '2fdff40'
PRE_DELETION_MODULES = ('dense_pairing', 'dense_three_features', 'dense_transformer',
                         'dense_adaptive_three_features', 'dense_adaptive_three_training',
                         'dense_three_training', 'dense_three_score', 'dense_cohort_routing',
                         'cancer_dense_model', 'cancer_dense_tokens')


def restore_originals(directory):
    """Materialize the pre-deletion Dense modules and import them."""
    for name in PRE_DELETION_MODULES:
        source = subprocess.run(['git', 'show', f'{PRE_DELETION_REVISION}:{name}.py'],
                                cwd=ROOT, capture_output=True, check=True).stdout
        (directory/f'{name}.py').write_bytes(source)
    sys.path.insert(0, str(directory))
    import dense_adaptive_three_features
    import dense_adaptive_three_training
    import dense_pairing
    import dense_three_features
    import dense_three_training
    import dense_transformer
    return dict(dense_adaptive_three_features=dense_adaptive_three_features,
                dense_adaptive_three_training=dense_adaptive_three_training,
                dense_pairing=dense_pairing,
                dense_three_features=dense_three_features,
                dense_three_training=dense_three_training,
                dense_transformer=dense_transformer)


def check(name, left, right, tolerance=0.):
    difference = (left - right).abs().max().item() if torch.is_tensor(left) else abs(left - right)
    status = 'OK ' if difference <= tolerance else 'FAIL'
    print(f'{status} {name}: max|diff| = {difference:.3e}')
    return difference <= tolerance


def main():
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        original_modules = restore_originals(Path(tmp))
        dense_pairing = original_modules['dense_pairing']
        dense_three_features = original_modules['dense_three_features']
        dense_transformer = original_modules['dense_transformer']
        dense_adaptive_three_features = original_modules['dense_adaptive_three_features']
        dense_adaptive_three_training = original_modules['dense_adaptive_three_training']
        dense_three_training = original_modules['dense_three_training']

        import routed_shared

        # Patient key hashing.
        for identity in ('blca-001', 'blca-002', 'x'):
            failures += not check(f'_patient_key({identity})',
                                  routed_shared._patient_key(identity),
                                  dense_pairing._patient_key(identity))

        # Token transformer: same weights, same output.
        torch.manual_seed(7)
        original = dense_transformer.TokenTransformer(16, True)
        migrated = routed_shared.TokenTransformer(16, True)
        migrated.load_state_dict(original.state_dict())
        tokens = torch.randn(3, 5, 16)
        failures += not check('TokenTransformer.forward', migrated(tokens), original(tokens))

        # Even-row subsampling.
        rows = torch.randn(200, 16)
        failures += not check('_even_rows', routed_shared._even_rows(rows, 128),
                              dense_transformer._even_rows(rows, 128))

        # RNA view perturbation: identical RNG stream.
        rna = torch.randn(2, 7)
        bags = [type('B', (), {'patient_id': 'a'})(), type('B', (), {'patient_id': 'b'})()]
        mask = torch.ones(7)
        failures += not check('rna_view', routed_shared.rna_view(rna, bags, 11, 'A', .05, mask),
                              dense_three_features.ThreeBranchDenseSurvival._rna_view(
                                  rna, bags, 11, 'A', .05, mask))

        # Dimension partition: same allocation and weights.
        torch.manual_seed(13)
        original_partition = dense_adaptive_three_features.AdaptiveDimensionPartition(8)
        migrated_partition = routed_shared.AdaptiveDimensionPartition(8)
        migrated_partition.load_state_dict(original_partition.state_dict())
        path, rna_view_tokens = torch.randn(2, 3, 8), torch.randn(2, 3, 8)
        gate = torch.tensor([[.9, .2, .5], [.1, .8, .3]])
        for allocation in ('threshold', 'rank', 'anchored'):
            migrated = migrated_partition.weights(path, rna_view_tokens, gate, allocation=allocation,
                                                  fixed_common=4)
            original = original_partition.weights(path, rna_view_tokens, gate, allocation=allocation,
                                                  fixed_common=4)
            failures += not check(f'AdaptiveDimensionPartition.weights[{allocation}]',
                                  migrated[0], original[0])
            failures += not check(f'AdaptiveDimensionPartition.mask[{allocation}]',
                                  migrated[1].to(torch.float64), original[1].to(torch.float64))

        # HSIC / alignment / entropy primitives.
        left, right = torch.randn(6, 5), torch.randn(6, 5)
        failures += not check('_alignment', routed_shared._alignment(left, right),
                              dense_adaptive_three_training._alignment(left, right))
        failures += not check('_kernel_dependence', routed_shared._kernel_dependence(left, right),
                              dense_adaptive_three_training._kernel_dependence(left, right))
        failures += not check('_entropy_loss', routed_shared._entropy_loss(left),
                              dense_three_training._entropy_loss(left))
        failures += not check('_HSIC_MIN_PATIENTS', routed_shared._HSIC_MIN_PATIENTS,
                              dense_adaptive_three_training._HSIC_MIN_PATIENTS)

        # Pairing scores and the excess gate, using the shapes of the real call site:
        # probes are [patches, dim], the observed RNA rows are [views, pathways, dim]
        # and the donors are [donors, views, pathways, dim].
        torch.manual_seed(19)
        left, right = torch.randn(12, 8), torch.randn(12, 8)
        observed, donors = torch.randn(2, 5, 8), torch.randn(3, 2, 5, 8)
        failures += not check(
            'pathway_pairing_scores',
            routed_shared.pathway_pairing_scores(left, right, observed, donors, .2,
                                                 scorer='single_scale', block_elements=1 << 20),
            dense_pairing.pathway_pairing_scores(left, right, observed, donors, .2,
                                                 scorer='single_scale', block_elements=1 << 20))
        # The gate operates on per-pathway scores: observed [pathways],
        # reference [donors, pathways] and a per-donor validity mask.
        observed_scores = torch.randn(5)
        reference = torch.randn(3, 5)
        valid = torch.ones(3, dtype=torch.bool)
        failures += not check('excess_gate',
                              routed_shared.excess_gate(observed_scores, reference, valid)[0],
                              dense_pairing.excess_gate(observed_scores, reference, valid)[0])

    print()
    print('ALL EQUIVALENT' if not failures else f'{failures} MISMATCHES')
    return 0 if not failures else 1


if __name__ == '__main__':
    raise SystemExit(main())
