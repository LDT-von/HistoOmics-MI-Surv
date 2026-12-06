"""Guards for the strict determinism of the comparison entry points.

The BLCA fold 0 ``miib_full_query`` arm reported three different Harrell C
values for the same code, the same plan and the same data: 0.702060, 0.589540
and 0.583201.  The cause was located and is documented in
``MIIB_ATTENTION_NONDETERMINISM_20261201.md``:

``torch.use_deterministic_algorithms(True, warn_only=True)`` does **not**
forbid a non deterministic kernel, it only warns about it.  The attention
backward therefore kept running
``flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel``, whose dq/dk/dv reduction
order follows the thread schedule.  The forward output and the loss stayed
bit identical while the attention gradient diverged by ~1e-6 per step, which
the training budget amplified into a ~0.11 difference in the validation
concordance.

These tests pin the properties that make that finding actionable:

  * every production entry point must request strict determinism
  * the runtime metadata must say ``strict`` and not ``warn_only``
  * under strict mode the attention backward must be bit identical across
    repeated executions, which is the property that was missing

No test asserts a numeric value of the metric.  The metric is a validation
concordance on one fold and it is deliberately not asserted here; what is
asserted is that the run is now reproducible.
"""
import hashlib
import os
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Training entries that use the strict comparison protocol.
ENTRY_POINTS = (
    'comparison_fold0.py',
    'comparison_5fold.py',
    'comparison_outer_test.py',
    'comparison_miib_readout.py',
)


def digest_tensor(tensor):
    """A stable digest of a tensor's exact bit pattern."""
    import torch
    data = tensor.detach().float().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


class StrictDeterminismSource(unittest.TestCase):
    """The source of the production entry points must request strict mode."""

    def test_every_entry_point_requests_strict_determinism(self):
        """No production entry point may fall back to the warning only mode."""
        for name in ENTRY_POINTS:
            source = (ROOT/name).read_text(encoding='utf-8')
            calls = re.findall(r'torch\.use_deterministic_algorithms\(([^)]*)\)', source)
            self.assertTrue(calls, f'{name} does not set the determinism mode at all')
            for call in calls:
                self.assertIn('warn_only=False', call,
                              f'{name} must use warn_only=False, found: {call}')

    def test_no_entry_point_reports_the_warn_only_runtime(self):
        """The runtime metadata must not advertise a mode the code does not use."""
        for name in ENTRY_POINTS:
            source = (ROOT/name).read_text(encoding='utf-8')
            self.assertNotIn("'deterministic_algorithms': 'warn_only'", source,
                             f'{name} still reports the warn_only runtime')
            self.assertIn("'deterministic_algorithms': 'strict'", source,
                          f'{name} must report the strict runtime')

    def test_the_fold0_runtime_metadata_claims_strict(self):
        """The fold 0 report carries the strict runtime description."""
        source = (ROOT/'comparison_fold0.py').read_text(encoding='utf-8')
        self.assertIn("'deterministic_algorithms': 'strict'", source)


class StrictDeterminismAttention(unittest.TestCase):
    """The attention backward must be reproducible under strict mode."""

    def test_attention_gradient_is_bit_identical_across_repetitions(self):
        """Repeating the same attention backward must give the same bits.

        The synthetic shape matches BLCA fold 0. Strict mode must be stable
        regardless of whether the platform also happens to be stable in
        permissive mode.
        """
        import torch
        from torch import nn

        if not torch.cuda.is_available():
            self.skipTest('the attention backward reproducibility check needs CUDA')
        device = torch.device('cuda:0')
        was_enabled = torch.are_deterministic_algorithms_enabled()
        was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        seen = set()
        try:
            torch.use_deterministic_algorithms(True, warn_only=False)
            for _ in range(3):
                torch.manual_seed(3)
                attention = nn.MultiheadAttention(1024, 8, batch_first=True).to(device)
                patches = torch.randn(20, 4096, 1024, device=device)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    fused, _ = attention(patches, patches, patches, need_weights=False)
                    loss = fused.float().square().mean()
                loss.backward()
                seen.add(digest_tensor(attention.in_proj_weight.grad))
        finally:
            torch.use_deterministic_algorithms(was_enabled, warn_only=was_warn_only)
        self.assertEqual(len(seen), 1,
                         f'The strict attention backward produced {len(seen)} distinct results.')



class StrictDeterminismEnvironment(unittest.TestCase):
    """The environment must provide the settings the strict mode needs."""

    def test_the_cublas_workspace_configuration_is_available(self):
        """Deterministic cuBLAS reductions need a fixed workspace size."""
        value = os.environ.get('CUBLAS_WORKSPACE_CONFIG')
        if value is None:
            self.skipTest('CUBLAS_WORKSPACE_CONFIG is set by the run scripts, '
                          'not by the interactive shell')
        self.assertTrue(value, 'CUBLAS_WORKSPACE_CONFIG must not be empty')


if __name__ == '__main__':
    unittest.main()
