"""Same-input plans, real synthetic training, and best/last comparison guards."""
import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import torch

from cancer_parity import dct_bin_edges, _json_float
from cancer_stream_data import load_stream_manifest, stream_cohort_fingerprint
import comparison_fold0 as compare
from comparison_miib import miib_loss


class Fold0ComparisonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.env = patch.dict(os.environ, {'PYTHONHASHSEED': '0'})
        self.env.start()
        self.addCleanup(self.env.stop)
        g = torch.Generator().manual_seed(18)
        rows = []
        # The training fold must stay large enough for the donor reservation:
        # eight training RNA donors are held out and the remaining model-fit
        # patients must still fill at least one minimum batch of 17.
        for i in range(44):
            # Patient-level offsets ensure the generated bags have real
            # between-patient variation, not a common Gaussian bag mean.
            # The feature width must be divisible by the attention head count
            # of the MIIB encoder, so the synthetic bag uses 16 channels.
            patches = torch.randn(4096+i % 3, 16, generator=g)+3*torch.randn(1, 16, generator=g)
            torch.save(patches, self.root/f'p{i}.pt')
            np.save(self.root/f'g{i}.npy', torch.randn(8, generator=g).numpy())
            split = 'train' if i < 40 else 'val'
            t = i+1 if i < 40 else [2.5, 7.5, 12.5, 18.5][i-40]
            event = int(i % 3 != 0) if split == 'train' else [1, 0, 1, 1][i-40]
            rows.append([f'p{i}', split, f'p{i}.pt', f'g{i}.npy', t, event])
        self.manifest, self.reference = self.root/'manifest.csv', self.root/'survival_reference.csv'
        with self.manifest.open('w', newline='', encoding='utf-8') as handle:
            w = csv.writer(handle)
            w.writerow(['patient_id', 'split', 'wsi_pt', 'rna_npy', 'time', 'event'])
            w.writerows(rows)
        with self.reference.open('w', newline='', encoding='utf-8') as handle:
            w = csv.writer(handle)
            w.writerow(['patient_id', 'split', 'time', 'event'])
            w.writerows([r[0], r[1], r[4], r[5]] for r in rows)
        cohort = load_stream_manifest(self.manifest, 'single_view', include_test=False)
        fingerprint = stream_cohort_fingerprint(cohort, 'single_view')
        compare.close(cohort)
        self.ref_run = self.root/'old_reference'
        self.ref_run.mkdir()
        # Checkpoint bytes are pinned only; the plan never unpickles them.
        (self.ref_run/'checkpoint.pt').write_bytes(b'synthetic-reference-file')
        self.original = {'endpoint': 'DSS', 'time_unit': 'months', 'n_bins': 4, 'alpha_surv': .5,
                         'num_patches': 4096, 'config': {'seed': 3, 'epochs': 30, 'rna_scale_policy': 'none'},
                         'history': [{}]*30, 'effective_loss_weights': {'any': 0.},
                         'manifest_sha256': compare.digest(self.manifest), 'cohort_input_sha256': fingerprint,
                         'patients': {'train': 40, 'val': 4}, 'events': {'train': 26, 'val': 3},
                         'bin_edges': [_json_float(x) for x in dct_bin_edges(
                             np.arange(1, 41), np.array([int(i % 3 != 0) for i in range(40)]))],
                         'model_kwargs': dict(path_dim=16, rna_dim=8, pathway_indices=[
                             [j, (j+1) % 8, (j+3) % 8] for j in range(8)]+[[0, 2, 4], [1, 3, 5]],
                                              hidden=16, common=8, local_dim=8, local_common=4, bins=4,
                                              interaction_strength=.2, match_temperature=.2)}
        self.save_report()

    def save_report(self):
        (self.ref_run/'report.json').write_text(json.dumps(self.original), encoding='utf-8')

    def plan(self):
        result = compare.make_plan(self.manifest, self.reference, self.ref_run)
        path = self.root/'plan.json'
        compare.write_new(path, result)
        return path, compare.digest(path)

    def test_plan_uses_completed_reference_and_exact_train_bins(self):
        path, _ = self.plan()
        plan = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(plan['settings']['fold'], 0)
        self.assertEqual(plan['settings']['epochs'], 30)
        self.assertEqual(plan['inputs']['patients'], {'train': 40, 'val': 4})
        self.assertEqual(plan['inputs']['bin_edges'], self.original['bin_edges'])
        self.assertEqual(plan['available_models'], [compare.MIIB_MODEL])
        self.assertEqual(plan['settings']['default_model'], compare.MIIB_MODEL)
        self.assertTrue(all(plan['full_model_config'][name] > 0
                            for name in ('global_path_within', 'global_rna_within',
                                         'global_common', 'global_unique')))
        self.assertEqual(plan['settings']['patient_batch_size'], 20)
        self.assertEqual(plan['settings']['loss_version'], 'patientwise_clamped_discrete_v1')
        self.assertIn('murrenet', plan['unavailable_models'])

    def test_the_epoch_budget_travels_with_the_plan(self):
        """The supervised budget is a plan property, not a runner default.

        The multi-cancer five fold protocol runs the sixth arm for 35
        supervised epochs after 30 self supervised epochs, while the
        historical single fold protocol used 30 of each.  The budget
        therefore cannot live in a module constant: it has to be recorded
        in the plan, and the runner has to verify the plan it is given
        against a freshly built plan that carries the same budget.
        """
        default = compare.make_plan(self.manifest, self.reference, self.ref_run)
        self.assertEqual(default['settings']['epochs'], compare.SETTINGS['epochs'])

        for budget in (1, 35, 90):
            with self.subTest(epochs=budget):
                plan = compare.make_plan(self.manifest, self.reference, self.ref_run, epochs=budget)
                self.assertEqual(plan['settings']['epochs'], budget)
                # The self supervised budget is a separate quantity and the
                # supervised budget must not disturb it.
                self.assertEqual(plan['miib_settings']['ssl_epochs'],
                                 compare.MIIB_SETTINGS['ssl_epochs'])
                self.assertEqual(plan['miib_settings'], compare.MIIB_SETTINGS)

        # The runner rebuilds the plan and compares it byte for byte, so the
        # budget must survive that round trip.  A plan whose budget cannot be
        # rebuilt is refused before any training starts.
        path = self.root / 'budget_plan.json'
        compare.write_new(path, compare.make_plan(self.manifest, self.reference, self.ref_run, epochs=35))
        rebuilt = compare.make_plan(self.manifest, self.reference, self.ref_run,
                                    init_seed=json.loads(path.read_text(encoding='utf-8'))['settings'].get('init_seed'),
                                    epochs=json.loads(path.read_text(encoding='utf-8'))['settings'].get('epochs'))
        self.assertEqual(rebuilt, json.loads(path.read_text(encoding='utf-8')))

        for bad in (0, -1, 2.5, '35', True):
            with self.subTest(epochs=bad):
                with self.assertRaises(ValueError):
                    compare.make_plan(self.manifest, self.reference, self.ref_run, epochs=bad)

    def test_full_query_miib_objective_and_embedding_gradients(self):
        # Reference bandwidth uses the ascending order statistic. The score is
        # detached before it is multiplied by the embeddings, as in the vMF loss.
        def entropy(z):
            with torch.no_grad():
                cosine = z @ z.T
                distances = (1 - cosine).flatten().sort().values
                tau = distances[len(distances) - len(distances) // 2].clamp_min(.1)
                gram = torch.exp(cosine / tau)
                inverse = torch.linalg.inv(gram + .01 * torch.eye(len(z), dtype=z.dtype))
                scores = inverse @ (gram.sum(1, keepdim=True) * z / tau)
            return (scores * z).sum(1).mean()

        generator = torch.Generator().manual_seed(17)
        for batch_size in (4, 5):
            with self.subTest(batch_size=batch_size):
                def embedding():
                    raw = torch.randn(batch_size, 7, dtype=torch.float64, generator=generator)
                    return torch.nn.functional.normalize(raw).requires_grad_()

                views = [tuple(embedding() for _ in range(4)) for _ in range(2)]
                expected = 0.
                for view, opposite in (views, views[::-1]):
                    path, rna, fusion, synergy = view
                    for z in (path, rna, fusion, synergy):
                        weight = .5 if z is synergy else 1 / 6
                        expected -= weight * ((z * opposite[2]).sum(1).mean() + .01 * entropy(z))
                    for z in (path, rna):
                        expected += .5 * ((z * synergy).sum(1) - .1).clamp_min(0).mean()
                actual = miib_loss(views, compare.MIIB_SETTINGS)
                torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
                inputs = (*views[0], *views[1])
                for got, want in zip(torch.autograd.grad(actual, inputs), torch.autograd.grad(expected, inputs)):
                    torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-10)

    def test_standalone_miib_validation_curves_preserve_last(self):
        with (patch.dict(compare.SETTINGS, epochs=2, num_patches=32, patch_chunk_size=32),
              patch.dict(compare.MIIB_SETTINGS, heads=2, ssl_epochs=3),
              patch.object(compare, 'MIIB_REFERENCE_DONORS', 3),
              redirect_stdout(io.StringIO())):
            ordinary, ordinary_sha = self.plan()
            curve_plan = self.root / 'curve_plan.json'
            compare.write_new(curve_plan, compare.make_plan(
                self.manifest, self.reference, self.ref_run, validation_curves=True))
            output = self.root / 'miib'
            report = compare.run_model(curve_plan, compare.digest(curve_plan),
                                       compare.MIIB_MODEL, output)
            points = report['validation_curve']
            self.assertEqual([point['epoch'] for point in points], [1, 2])
            self.assertEqual(report['ssl_pretrain']['epochs'], 3)
            self.assertEqual(report['gradient_parameter_names'], ['probe.weight', 'probe.bias'])
            checkpoint = torch.load(output / 'checkpoint_last.pt', weights_only=True)
            self.assertEqual(checkpoint['architecture'], 'FullQueryMIIB')
            self.assertIn('probe_state', checkpoint)
            for filename, point in (
                ('checkpoint_best_c.pt', max(points, key=lambda p: p['Harrell_C'])),
                ('checkpoint_min_nll.pt', min(points, key=lambda p: p['NLL'])),
            ):
                saved = torch.load(output / filename, weights_only=True)
                self.assertEqual(saved['validation_point'], point)
            last_only = self.root / 'miib_last_only'
            control = compare.run_model(ordinary, ordinary_sha, compare.MIIB_MODEL, last_only)
            self.assertEqual(control['last_validation'], report['last_validation'])
            self.assertEqual(control['training_schedule_sha256'], report['training_schedule_sha256'])
            self.assertEqual((output / 'val_predictions_last.csv').read_bytes(),
                             (last_only / 'val_predictions_last.csv').read_bytes())
            self.assertEqual(compare.summarize([output], self.root / 'summary.json'), report)

    def test_test_rows_rejected_before_opening_missing_feature(self):
        with self.manifest.open('a', encoding='utf-8') as handle:
            handle.write('sealed,test,DO_NOT_OPEN.pt,DO_NOT_OPEN.npy,SEALED,SEALED\n')
        with self.assertRaisesRegex(ValueError, 'test rejected BEFORE'):
            compare.make_plan(self.manifest, self.reference, self.ref_run)

    def test_the_single_arm_trains_and_saves_its_last_checkpoint(self):
        """The arm list holds one entry, so there is one run and one report.

        The report must still carry the run fingerprint (the patch sampling,
        the patient batch schedule and the optimizer step count) so a later
        run can be compared against it, and the summary must refuse a smoke
        run because a smoke run has no comparable score.
        """
        path, sha = self.plan()
        out = self.root/compare.MIIB_MODEL
        with redirect_stdout(io.StringIO()):
            result = compare.run_model(path, sha, compare.MIIB_MODEL, out, smoke=True)
        self.assertEqual(result['model_id'], compare.MIIB_MODEL)
        self.assertEqual(result['epochs_completed'], 1)
        self.assertEqual(result['last_epoch'], 1)
        self.assertTrue(result['smoke_only'])
        self.assertFalse(result['test_evaluated'])
        self.assertTrue((out/'checkpoint_last.pt').is_file())
        self.assertTrue((out/'val_predictions_last.csv').is_file())
        self.assertTrue((out/'report.json').is_file())
        # The fingerprint of the run travels with the report.
        self.assertTrue(result['training_sampling_sha256'])
        self.assertTrue(result['training_schedule_sha256'])
        self.assertEqual(result['optimizer_steps'], 1)
        self.assertEqual(result['last_validation']['errors'], [])
        self.assertIsNotNone(result['last_validation']['c_index'])
        # A smoke run has no comparable score, so the summary refuses it.
        with self.assertRaisesRegex(ValueError, 'non-smoke'):
            compare.summarize([out], self.root/'summary.json')

    def test_input_changes_and_unavailable_models_refused(self):
        with self.assertRaisesRegex(ValueError, 'Unknown model'):
            compare.run_model(self.root/'DO_NOT_OPEN.json', 'unread', 'mdecur_aux_off',
                              self.root/'retired_legacy')
        self.assertFalse((self.root/'retired_legacy').exists())
        path, sha = self.plan()
        for model_id in ('murrenet', 'mohd'):
            with self.assertRaisesRegex(ValueError, 'implementation'):
                compare.run_model(path, sha, model_id, self.root/model_id)
        # The retired comparator arms are gone; they are not silently accepted.
        for model_id in ('camr_2m', 'camr_2m_official', 'morphid', 'morphid_no_interaction'):
            with self.assertRaisesRegex(ValueError, 'Unknown model'):
                compare.run_model(path, sha, model_id, self.root/model_id)
        np.save(self.root/'g0.npy', np.zeros(8, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, 'inputs differ'):
            compare.run_model(path, sha, compare.MIIB_MODEL, self.root/'bad')

    def test_report_mismatch_and_reference_label_mismatch_refused(self):
        self.original['config']['seed'] = 4
        self.save_report()
        with self.assertRaisesRegex(ValueError, 'seed3'):
            compare.make_plan(self.manifest, self.reference, self.ref_run)
        self.original['config']['seed'] = 3
        self.save_report()
        # Rewrite the first train row's follow-up time without relying on the
        # exact event value, which is irrelevant to the label mismatch check.
        with self.reference.open(encoding='utf-8', newline='') as handle:
            reader = csv.DictReader(handle)
            fieldnames, rows = reader.fieldnames, list(reader)
        original_time = rows[0]['time']
        rows[0]['time'] = str(float(original_time)+100.)
        self.assertNotEqual(rows[0]['time'], original_time)
        with self.reference.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        with self.reference.open(encoding='utf-8', newline='') as handle:
            self.assertEqual(next(csv.DictReader(handle))['time'], rows[0]['time'])
        with self.assertRaisesRegex(ValueError, 'labels differ'):
            compare.make_plan(self.manifest, self.reference, self.ref_run)

    def test_second_training_load_must_still_match_locked_plan(self):
        path, sha = self.plan()
        original = compare.load_inputs
        calls = 0

        def change_between_reads(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                self.original['model_kwargs']['interaction_strength'] = .7
                self.save_report()
            return original(*args)

        with patch.object(compare, 'load_inputs', side_effect=change_between_reads):
            with self.assertRaisesRegex(ValueError, 'between plan verification'):
                compare.run_model(path, sha, compare.MIIB_MODEL, self.root/'raced')
        self.assertFalse((self.root/'raced').exists())

    def test_summary_returns_the_single_arm_report_and_refuses_a_second_run(self):
        """The summary of one arm is that arm's report, and only that report.

        A summary cannot rank two arms, so it accepts exactly one non-smoke
        run of the one arm that exists.  Two runs are refused, because two
        reports with the same plan would silently pick one of them.
        """
        out = self.root/compare.MIIB_MODEL
        out.mkdir()
        metric = lambda c: {'c_index': c, 'c_index_ipcw': .51, 'validation_nll': .9,
                            'brier': [.1, .2], 'ibs': .15, 'iauc': .8,
                            'metric_times': [8., 15.], 'errors': []}
        compare.write_new(out/'report.json', {'model_id': compare.MIIB_MODEL, 'plan_sha256': 'same',
            'smoke_only': False, 'protocol': compare.PROTOCOL,
            'loss_version': compare.SETTINGS['loss_version'], 'settings': compare.SETTINGS,
            'epochs_completed': 30, 'test_evaluated': False, 'training_sampling_sha256': 'equal',
            'training_schedule_sha256': 'same-order-and-batches', 'optimizer_steps': 450,
            'best_epoch': 20, 'last_epoch': 30, 'best_validation': metric(.73),
            'last_validation': metric(.70)})
        result = compare.summarize([out], self.root/'summary.json')
        self.assertEqual(result['model_id'], compare.MIIB_MODEL)
        self.assertEqual(result['last_validation']['c_index'], .70)
        self.assertEqual(result['best_validation']['c_index'], .73)
        with self.assertRaises(FileExistsError):
            compare.summarize([out], self.root/'summary.json')
        # Two runs of the same plan are refused: there is nothing to rank.
        second = self.root/'second'
        second.mkdir()
        compare.write_new(second/'report.json', json.loads((out/'report.json').read_text(encoding='utf-8')))
        with self.assertRaisesRegex(ValueError, 'individually'):
            compare.summarize([out, second], self.root/'two_summary.json')
        # A smoke run has no comparable score.
        damaged = json.loads((out/'report.json').read_text(encoding='utf-8'))
        damaged['smoke_only'] = True
        (out/'report.json').write_text(json.dumps(damaged), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'individually'):
            compare.summarize([out], self.root/'bad_summary.json')
        # A run that touched the test split is refused as well.
        damaged['smoke_only'] = False
        damaged['test_evaluated'] = True
        (out/'report.json').write_text(json.dumps(damaged), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'individually'):
            compare.summarize([out], self.root/'bad_test_summary.json')

    def test_summary_refuses_missing_or_stale_patientwise_versions(self):
        run = self.root/'version_guard'
        run.mkdir()
        valid = {'model_id': 'camr_2m', 'plan_sha256': 'same',
                 'protocol': compare.PROTOCOL, 'loss_version': compare.SETTINGS['loss_version'],
                 'settings': dict(compare.SETTINGS)}
        for field in ('protocol', 'loss_version', 'settings.loss_version'):
            for replacement in (None, 'legacy_broadcast_v2'):
                damaged = json.loads(json.dumps(valid))
                container = damaged['settings'] if field.startswith('settings.') else damaged
                key = field.split('.')[-1]
                if replacement is None:
                    container.pop(key)
                else:
                    container[key] = replacement
                (run/'report.json').write_text(json.dumps(damaged), encoding='utf-8')
                with self.subTest(field=field, replacement=replacement):
                    with self.assertRaisesRegex(ValueError, 'protocol/loss versions'):
                        compare.summarize([run], self.root/'refused_version.json')

    def test_sampling_is_identical_across_interpreter_hash_seeds(self):
        code = ('import json; from cancer_parity import select_patch_rows; '
                'print(json.dumps([select_patch_rows(5000,4096,"train",3001,p)[0].tolist() '
                'for p in ("p0","患者1","p20")]))')
        outputs = []
        for hash_seed in ('0', '123', 'random'):
            environment = dict(os.environ, PYTHONHASHSEED=hash_seed,
                               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
            process = subprocess.run([sys.executable, '-c', code], capture_output=True,
                                     env=environment, cwd=Path(compare.__file__).parent)
            self.assertEqual(process.returncode, 0, process.stderr.decode('utf-8', errors='replace'))
            outputs.append(process.stdout)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0], outputs[2])

    def test_the_plan_carries_no_hash_derived_field(self):
        """The plan must not contain a value that varies per interpreter.

        ``hash()`` of a string is randomized per process unless
        ``PYTHONHASHSEED`` was set before the interpreter started, so a
        plan field derived from it makes the plan lock reject a run that was
        planned in a different process.  The plan records the *state* of the
        hash setting instead of a value derived from it.
        """
        path, _ = self.plan()
        plan = json.loads(path.read_text(encoding='utf-8'))
        self.assertNotIn('python_hash_seed', plan)
        self.assertNotIn('sampler_runtime_signature', plan)
        state = plan['hash_seed_state']
        self.assertFalse(state['sampler_depends_on_python_hash'])
        self.assertIn('hash_randomization_active', state)

    def test_the_plan_is_byte_identical_across_interpreter_hash_seeds(self):
        """Building the plan in differently started processes must agree.

        This is the property the plan lock relies on: ``run`` rebuilds the
        plan and compares it byte-for-byte, so a plan field that depends on
        the interpreter's hash state makes the comparison fail at random.
        """
        code = ('import json,sys; sys.path.insert(0, %r); import comparison_fold0 as c; '
                'plan = c.make_plan(sys.argv[1], sys.argv[2], sys.argv[3]); '
                'plan.pop("hash_seed_state", None); '
                'print(json.dumps(plan, sort_keys=True))'
                % str(Path(compare.__file__).resolve().parent))
        outputs = []
        for hash_seed in ('0', '123', 'random'):
            environment = dict(os.environ, PYTHONHASHSEED=hash_seed,
                               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
            process = subprocess.run(
                [sys.executable, '-c', code, str(self.manifest), str(self.reference),
                 str(self.ref_run)], capture_output=True,
                env=environment, cwd=Path(compare.__file__).parent)
            self.assertEqual(process.returncode, 0,
                             process.stderr.decode('utf-8', errors='replace'))
            outputs.append(process.stdout)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0], outputs[2])

    def test_cli_plan_and_separate_process_run_share_hash_seed(self):
        script = Path(compare.__file__)
        plan_path, output = self.root/'cli_plan.json', self.root/'cli_miib'
        # The sampler no longer depends on the Python hash state, so the plan
        # and the run must agree in *any* process, hash randomization on or off.
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        p = subprocess.run([sys.executable, str(script), 'plan', '--manifest', str(self.manifest),
                            '--survival-reference', str(self.reference), '--reference-run', str(self.ref_run),
                            '--out', str(plan_path)], capture_output=True, text=True, env=env)
        self.assertEqual(p.returncode, 0, p.stderr)
        p = subprocess.run([sys.executable, str(script), 'run', '--plan', str(plan_path),
                            '--plan-sha256', compare.digest(plan_path),
                            '--device', 'cpu', '--model', compare.MIIB_MODEL, '--smoke',
                            '--out', str(output)],
                           capture_output=True, text=True, env=env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue((output/'report.json').exists())
        self.assertEqual(json.loads((output/'report.json').read_text())['model_id'], compare.MIIB_MODEL)


if __name__ == '__main__':
    unittest.main()
