"""Source-contract checks for the shared CUDA device resolver.

These tests never launch a patient-training run and never touch a GPU.  They
only read the shell sources, so they stay cheap and deterministic.
"""
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / 'scripts'
RESOLVER = SCRIPTS / 'gpu_devices.sh'
CONSUMERS = ('run_parity_controls.sh', 'run_aux_comparison.sh')


class GpuDeviceResolutionTest(unittest.TestCase):
    def test_resolver_exists_and_is_sourced_not_executed(self):
        source = RESOLVER.read_text(encoding='utf-8')
        self.assertTrue(source.startswith('#!/usr/bin/env bash'))
        # The resolver must not run anything by itself; it only defines
        # functions.  A stray top-level command would fire on sourcing.
        # Track brace depth so only statements outside a function body are
        # examined, and skip heredoc payloads.
        depth = 0
        in_heredoc = None
        for raw in source.splitlines():
            line = raw.strip()
            if in_heredoc is not None:
                if line == in_heredoc:
                    in_heredoc = None
                continue
            if not line or line.startswith('#'):
                continue
            heredoc = re.search(r"<<'?(PY)'?", line)
            if heredoc:
                in_heredoc = heredoc.group(1)
                continue
            if depth == 0:
                # A top-level statement is only allowed to open a function
                # definition; everything else must live inside a body.
                self.assertRegex(
                    line, r'^(detect_visible_gpu_count|resolve_parity_devices)\(\)\s*\{$',
                    f'unexpected top-level statement in the resolver: {line!r}')
            depth += line.count('{') - line.count('}')
            self.assertGreaterEqual(depth, 0)
        self.assertEqual(in_heredoc, None, 'an unterminated heredoc was found')
        self.assertEqual(depth, 0, 'the resolver has an unbalanced function body')

    def test_resolver_never_hardcodes_a_fixed_device_count(self):
        source = RESOLVER.read_text(encoding='utf-8')
        # The old behaviour was a hardcoded DEVICE_1=cuda:1.  The count must
        # now come from a runtime query instead.
        self.assertNotIn('DEVICE_1="${PARITY_DEVICE_1:-cuda:1}"', source)
        self.assertIn('torch.cuda.device_count()', source)

    def test_resolver_honours_cuda_visible_devices(self):
        source = RESOLVER.read_text(encoding='utf-8')
        # Counting through torch honours CUDA_VISIBLE_DEVICES, which is what
        # makes the single-GPU fallback correct after a card is removed.
        self.assertIn('VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-unset}"', source)

    def test_resolver_refuses_to_run_without_a_visible_device(self):
        source = RESOLVER.read_text(encoding='utf-8')
        self.assertIn('No visible CUDA device was found.', source)
        self.assertIn('return 2', source)

    def test_consumers_source_the_shared_resolver(self):
        for name in CONSUMERS:
            with self.subTest(script=name):
                source = (SCRIPTS / name).read_text(encoding='utf-8')
                self.assertIn('source -- "$(dirname -- "${BASH_SOURCE[0]}")/gpu_devices.sh"',
                              source)
                self.assertIn('resolve_parity_devices "$PY"', source)
                # The hardcoded default must be gone from the consumers too.
                self.assertNotIn('DEVICE_1="${PARITY_DEVICE_1:-cuda:1}"', source)
                self.assertNotIn('DEVICE_0="${PARITY_DEVICE_0:-cuda:0}"', source)

    def test_consumers_record_the_device_choice_in_the_protocol_file(self):
        for name in CONSUMERS:
            with self.subTest(script=name):
                source = (SCRIPTS / name).read_text(encoding='utf-8')
                self.assertIn('printf \'device_0=%s\\n\' "$DEVICE_0"', source)
                self.assertIn('printf \'device_1=%s\\n\' "$DEVICE_1"', source)
                self.assertIn('printf \'visible_gpu_count=%s\\n\'', source)
                self.assertIn('printf \'shared_device=%s\\n\' "$SHARED_DEVICE"', source)

    def test_consumers_serialise_the_arms_when_the_device_is_shared(self):
        for name in CONSUMERS:
            with self.subTest(script=name):
                source = (SCRIPTS / name).read_text(encoding='utf-8')
                self.assertIn('if (( SHARED_DEVICE )); then', source)
                self.assertIn('run_serial()', source)
                # The serial branch must not leave the concurrent launch
                # reachable, so it exits before the parallel block.
                branch = source.index('if (( SHARED_DEVICE )); then')
                parallel = source.index('run aux_on "$DEVICE_0" &') if \
                    'aux' in name else source.index('run null "$DEVICE_0" --shuffle-train-labels &')
                self.assertLess(branch, parallel)
                serial_block = source[branch:parallel]
                self.assertIn('exit 0', serial_block)

    def test_sequential_arms_cover_every_arm(self):
        expected = {
            'run_parity_controls.sh': ('null', 'rna_only', 'path_only'),
            'run_aux_comparison.sh': ('aux_on', 'aux_off'),
        }
        for name, tags in expected.items():
            with self.subTest(script=name):
                source = (SCRIPTS / name).read_text(encoding='utf-8')
                for tag in tags:
                    self.assertIn(f'run_serial {tag} ', source)


if __name__ == '__main__':
    unittest.main()
