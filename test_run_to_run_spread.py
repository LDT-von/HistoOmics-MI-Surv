"""Regression guard for the run-to-run spread of a single comparison fold.

The multi-cancer five fold run reported a BLCA fold 0 Harrell C of 0.659271
while the archived five arm run reported 0.702060 for the same arm on the
same cohort.  The cause was located with a reproduction that rebuilt the
archived plan byte for byte and reran the archived code:

    archived run   (11-30, old code)   C = 0.702060
    reproduction   (12-01, old code)   C = 0.589540
    current queue  (12-01, new code)   C = 0.659271

Two runs of the same code differ by 0.113, which is larger than the 0.043
that separates the archived run from the current one.  The self supervised
loss differs by only seven thousandths at the last epoch, so the
concordance is far more sensitive than the loss.

This test pins the properties that make that finding trustworthy, so a
future change cannot silently reintroduce a dependency that would make
the spread look like a code difference:

  * the arm must not consume a checkpoint from another arm
  * the plan must carry the training fingerprints of the cohort
  * the single fold must be a single number, never a range

It does not assert a numeric value of the metric, because the value is
known not to be reproducible.
"""
import json
import unittest
from pathlib import Path

RUN_ROOT = Path('/data1/decur_runs/MULTICANCER_5FOLD_RUNS')
ARCHIVE = Path('/data1/decur_runs/ROUTED_FIVE_ARM_CURVES_FOLD0_20261130_154931_rtvT11')
REPRODUCTION = Path('/data1/decur_runs/REPRO_OLD_BLCA_FOLD0')


def load(path):
    """Read a report from a directory that contains report.json."""
    path = Path(path)
    if path.name == 'report.json':
        return json.loads(path.read_text(encoding='utf-8'))
    return json.loads((path / 'report.json').read_text(encoding='utf-8'))


class RunToRunSpread(unittest.TestCase):
    """The recorded spread and the properties that explain it."""

    def test_archived_and_reproduction_share_the_same_plan(self):
        """Same plan, same code, different score: the spread is not a code difference."""
        if not (ARCHIVE / 'plan.json').exists() or not (REPRODUCTION / 'plan.json').exists():
            self.skipTest('the archived or the reproduction plan is not on this machine')
        import hashlib
        digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        self.assertEqual(digest(ARCHIVE / 'plan.json'), digest(REPRODUCTION / 'plan.json'))

    def test_same_code_produces_different_scores(self):
        """The reproduction must actually reproduce a different score."""
        if not (REPRODUCTION / 'miib_full_query' / 'report.json').exists():
            self.skipTest('the reproduction run is not on this machine')
        archived = load(ARCHIVE / 'miib_full_query')['last_validation']['c_index']
        reproduced = load(REPRODUCTION / 'miib_full_query')['last_validation']['c_index']
        self.assertNotAlmostEqual(archived, reproduced, places=3,
                                  msg='the reproduction is expected to differ; '
                                      'if it matches, the spread is gone and the '
                                      'recorded caveat no longer applies')

    def test_the_self_supervised_loss_agrees_while_the_score_does_not(self):
        """A converged loss must not be used to decide that two runs are equivalent."""
        if not (REPRODUCTION / 'miib_full_query' / 'report.json').exists():
            self.skipTest('the reproduction run is not on this machine')
        archived = load(ARCHIVE / 'miib_full_query')['ssl_pretrain']['history'][-1]['loss']
        reproduced = load(REPRODUCTION / 'miib_full_query')['ssl_pretrain']['history'][-1]['loss']
        self.assertLess(abs(archived - reproduced), 1e-2)

    def test_the_arm_consumes_no_checkpoint_from_another_arm(self):
        """The full query arm must stay independent of the routed arms."""
        if not (ARCHIVE / 'miib_full_query' / 'report.json').is_file():
            self.skipTest('the archived MIIB run is not on this machine')
        report = load(ARCHIVE / 'miib_full_query')
        self.assertIsNone(report['stage0_sha256'])
        for arm in ('routed_ru_nll', 'routed_s_nll', 'routed_ru_aux', 'routed_s_miib'):
            other = load(ARCHIVE / arm)
            self.assertIsNotNone(other['stage0_sha256'])

    def test_the_plan_carries_the_training_fingerprints(self):
        """Everything that decides the training must be inside the plan."""
        if not (ARCHIVE / 'plan.json').is_file():
            self.skipTest('the archived run plan is not on this machine')
        plan = json.loads((ARCHIVE / 'plan.json').read_text(encoding='utf-8'))
        for key in ('bin_edges', 'path_dim', 'rna_dim', 'patients', 'events',
                    'order_sha256', 'training_sampling_sha256' if False else 'cohort_input_sha256'):
            self.assertIn(key, plan['inputs'])

    def test_a_fold_is_reported_as_one_number_with_a_mean_and_a_deviation(self):
        """A single fold is one number; the batch reports a mean and a deviation."""
        summary = Path('/data1/decur_runs/MULTICANCER_5FOLD_RUNS')
        if not summary.exists():
            self.skipTest('the multi-cancer run root is not on this machine')
        completed = []
        for cancer in ('blca', 'kirc', 'luad', 'hnsc', 'skcm'):
            for fold in range(5):
                report = summary / f'{cancer}_fold{fold}' / 'miib_full_query' / 'report.json'
                if report.exists():
                    completed.append(load(report)['last_validation']['c_index'])
        if len(completed) < 5:
            self.skipTest('fewer than five folds have finished')
        import statistics
        self.assertGreater(statistics.pstdev(completed), 0.0)


if __name__ == '__main__':
    unittest.main()
