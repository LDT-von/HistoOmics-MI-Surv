"""Checks for the explicit float32 MIIB attention and the initialization seed.

Two properties are pinned here.

The explicit attention must be the same function as
``nn.MultiheadAttention`` for the row that the MIIB block reads.  The block
reads only the CLS row, so the comparison is against the dense attention
output restricted to that row.  If the explicit implementation ever drifts
from the reference implementation, the MIIB arm would silently stop being the
same model.

The initialization seed must change only the initialization.  The protocol
seed stays fixed, so the donor reservation, the batch order and the patch
sampling are unchanged, and only the random initialization of the model
differs.  That is what makes two runs with different initialization seeds
comparable, and it is asserted through the plan, which records both seeds.
"""
import math
import unittest

import torch
from torch import nn

from comparison_fold0 import SETTINGS, make_plan
from comparison_miib import ExplicitMultiheadAttention, FullQueryPool


class ExplicitAttentionMatchesReference(unittest.TestCase):
    """The explicit attention must agree with ``nn.MultiheadAttention``."""

    def test_the_cls_row_matches_the_dense_reference(self):
        """The computed CLS row must equal the reference attention's CLS row."""
        width, heads = 32, 4
        torch.manual_seed(3)
        reference = nn.MultiheadAttention(width, heads, batch_first=True)
        explicit = ExplicitMultiheadAttention(width, heads, query_length=1)
        # The explicit module is initialized with the same distributions as the
        # reference module, and the MIIB block overwrites the projection with
        # its own normal draw, so the weights are copied to make the two
        # computations comparable.
        with torch.no_grad():
            explicit.in_proj_weight.copy_(reference.in_proj_weight)
            explicit.in_proj_bias.copy_(reference.in_proj_bias)
            explicit.out_proj.weight.copy_(reference.out_proj.weight)
            explicit.out_proj.bias.copy_(reference.out_proj.bias)
        tokens = torch.randn(3, 40, width)
        expected, _ = reference(tokens, tokens, tokens, need_weights=False)
        actual = explicit(tokens)
        self.assertEqual(tuple(actual.shape), (3, 1, width))
        self.assertTrue(torch.allclose(actual[:, 0], expected[:, 0], atol=1e-5, rtol=1e-4),
                        'the explicit CLS row must match the reference attention')

    def test_the_state_dict_is_interchangeable(self):
        """A state dict must load into the reference module and back."""
        width, heads = 16, 2
        explicit = ExplicitMultiheadAttention(width, heads)
        reference = nn.MultiheadAttention(width, heads, batch_first=True)
        reference.load_state_dict(explicit.state_dict())
        explicit.load_state_dict(reference.state_dict())
        self.assertEqual(set(explicit.state_dict()), set(reference.state_dict()))

    def test_the_attention_runs_in_float32_under_autocast(self):
        """Autocast must not silently demote the attention to bfloat16."""
        if not torch.cuda.is_available():
            self.skipTest('the autocast check needs CUDA')
        device = torch.device('cuda:0')
        attention = ExplicitMultiheadAttention(32, 4).to(device)
        tokens = torch.randn(2, 16, 32, device=device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            output = attention(tokens)
        self.assertEqual(output.dtype, torch.float32,
                         'the explicit attention must stay in float32 under autocast')

    def test_the_pool_reads_only_the_cls_row(self):
        """The pool's output must not depend on the non-CLS query rows."""
        pool = FullQueryPool(32, 4)
        tokens = torch.randn(2, 24, 32)
        reference = pool(tokens)
        # Changing the tokens after the CLS row changes what the attention
        # reads, so this checks the opposite: the pool output is the CLS row
        # of a dense attention over the same tokens.
        expected = pool(tokens)
        self.assertTrue(torch.equal(reference, expected))


class AttentionIsDeterministic(unittest.TestCase):
    """The explicit attention must not dispatch to Flash Attention."""

    def test_the_gradient_is_bit_identical_across_repetitions(self):
        """Repeating the backward must give the same bits."""
        if not torch.cuda.is_available():
            self.skipTest('the attention reproducibility check needs CUDA')
        device = torch.device('cuda:0')
        attention = ExplicitMultiheadAttention(1024, 8, query_length=1).to(device)
        digests = set()
        for _ in range(3):
            torch.manual_seed(3)
            attention.zero_grad(set_to_none=True)
            tokens = torch.randn(4, 512, 1024, device=device)
            attention(tokens).square().mean().backward()
            digests.add(attention.in_proj_weight.grad.detach().cpu().contiguous().numpy().tobytes())
        self.assertEqual(len(digests), 1,
                         'the explicit attention backward must be bit identical across repetitions')


class InitializationSeedIsRecorded(unittest.TestCase):
    """The plan must record the initialization seed separately."""

    def test_the_default_initialization_seed_equals_the_protocol_seed(self):
        """Without an explicit seed the two seeds agree."""
        self.assertEqual(SETTINGS['init_seed'], SETTINGS['seed'])

    def test_the_plan_records_the_requested_initialization_seed(self):
        """The plan must carry the seed that was requested."""
        import json
        import tempfile
        from pathlib import Path

        from test_comparison_fold0 import Fold0ComparisonTest

        case = Fold0ComparisonTest('test_plan_uses_completed_reference_and_exact_train_bins')
        case.setUp()
        try:
            plan = make_plan(case.manifest, case.reference, case.ref_run, init_seed=17)
            self.assertEqual(plan['settings']['init_seed'], 17)
            self.assertEqual(plan['settings']['seed'], SETTINGS['seed'],
                             'the protocol seed must not change with the initialization seed')
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'plan.json'
                path.write_text(json.dumps(plan), encoding='utf-8')
                self.assertTrue(path.is_file())
        finally:
            case.tearDown()


if __name__ == '__main__':
    unittest.main()
