"""Synthetic image-cache integration through extraction, fitting and checkpoint replay."""
import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import train_pathway_parity as runner
from comparison_synthetic import write_synthetic_cohort
from test_uni_views import FakeSlide, RECIPE, fixture, write_csv
from uni_views.core import extract_slide, inspect_slides


class SyntheticSlide(FakeSlide):
    def __init__(self, path):
        super().__init__(path)
        self.patient_number = int(Path(path).stem[1:])

    def read_region(self, xy, level, size):
        pixels = np.array(super().read_region(xy, level, size))
        offsets = self.patient_number * np.array([19, 31, 41])
        pixels[:, :, :3] = (pixels[:, :, :3] + offsets) % 256
        return Image.fromarray(pixels)


def encode_fixture(images):
    # Keep samples from all three color channels and both image axes.
    return np.ascontiguousarray(images.reshape(len(images), -1)[:, ::147])


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


class CachedThreeBranchCLITest(unittest.TestCase):
    def test_dense_transformer_requires_distinct_views_and_replays(self):
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = write_synthetic_cohort(root, patients=40, feature_dim=4, rna_dim=6, seed=81)
            rows = read_csv(data['manifest'])
            manifest = root / 'cached.csv'
            for index, row in enumerate(rows):
                source = fixture(root, f'C{index}', row['patient_id'])
                items, errors = inspect_slides([source])
                self.assertFalse(errors)
                cache = root / f'C{index}.h5'
                extract_slide(items[0], RECIPE, encode_fixture, SyntheticSlide, cache,
                              'synthetic-run', 'synthetic-encoder', batch_size=2,
                              include_reference=True, distinct_views=True)
                del row['wsi_pt']
                row['wsi_h5'] = cache.name
            write_csv(manifest, rows)
            out = root / 'dense_transformer'
            args = ['train_pathway_parity.py', '--manifest', str(manifest),
                    '--survival-reference', str(data['survival_reference']),
                    '--genes', str(data['genes']), '--pathways', str(data['gmt']),
                    '--num-patches', '6', '--patch-chunk-size', '3', '--patient-batch-size', '8',
                    '--endpoint', 'SYNTHETIC', '--time-unit', 'months', '--split-name', 'generated',
                    '--epochs', '2', '--n-bins', '3', '--out', str(out), '--dense-transformer',
                    '--dense-transformer-pairing-threshold', 'upper_median',
                    '--dense-transformer-allocation', 'rank',
                    '--three-branch-warmup', '1']
            with patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()):
                runner.main()
            report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
            self.assertTrue(report['training_views']['distinct_d4_training_cache_verified'])
            self.assertTrue(set(runner.DENSE_LOSS_NAMES) <= report['history'][0]['auxiliary_terms'].keys())
            self.assertIn('miib_ms', report['history'][0]['auxiliary_terms'])
            validation = runner.load_stream_manifest(manifest, path_views='cached_uni',
                                                     include_test=False)['val']
            for selection in ('best', 'last'):
                checkpoint = torch.load(out / f'checkpoint_{selection}.pt', weights_only=True)
                self.assertEqual(checkpoint['architecture'], 'DenseTransformerSurvival')
                self.assertEqual(checkpoint['model_kwargs']['pairing_threshold'], 'upper_median')
                self.assertEqual(checkpoint['model_kwargs']['coordinate_allocation'], 'rank')
                matched = runner.predict_parity_checkpoint(checkpoint, validation)
                predictions = read_csv(out / f'val_predictions_{selection}.csv')
                expected = [[float(row[f'survival_bin_{i}']) for i in range(3)] for row in predictions]
                np.testing.assert_allclose(matched['survival'], expected, rtol=0, atol=1e-7)
                self.assertIn('common_dimensions', matched)
            cohort_args = args.copy()
            threshold = cohort_args.index('--dense-transformer-pairing-threshold')
            del cohort_args[threshold:threshold+2]
            cohort_args[cohort_args.index('--dense-transformer-allocation')+1] = 'cohort'
            cohort_out = root / 'cohort_routing'
            cohort_args[cohort_args.index('--out')+1] = str(cohort_out)
            with patch.object(sys, 'argv', cohort_args), redirect_stdout(io.StringIO()):
                runner.main()
            result = json.loads((cohort_out / 'report.json').read_text(encoding='utf-8'))
            calibration = result['dense_cohort_calibration']
            self.assertGreaterEqual(calibration['reserved_patients'], 6)
            self.assertEqual(calibration['encoder_fit_patients'], result['patients']['train'])
            self.assertEqual(calibration['reserved_patients'], calibration['patients'])
            checkpoint = torch.load(cohort_out / 'checkpoint_last.pt', weights_only=True)
            self.assertTrue(checkpoint['model_state']['cohort_routing.ready'])
            predictions = runner.predict_parity_checkpoint(checkpoint, validation)
            expected = [[float(row[f'survival_bin_{i}']) for i in range(3)]
                        for row in read_csv(cohort_out / 'val_predictions_last.csv')]
            np.testing.assert_allclose(predictions['survival'], expected, rtol=0, atol=1e-7)
            index, row = next((i, row) for i, row in enumerate(rows) if row['split'] == 'train')
            source, errors = inspect_slides([fixture(root, f'C{index}', row['patient_id'])])
            self.assertFalse(errors)
            invalid = root / 'independent.h5'
            extract_slide(source[0], RECIPE, encode_fixture, SyntheticSlide, invalid,
                          'synthetic-run', 'synthetic-encoder', batch_size=2, include_reference=True)
            row['wsi_h5'] = invalid.name
            write_csv(manifest, rows)
            args[args.index('--out') + 1] = str(root / 'invalid_run')
            with patch.object(sys, 'argv', args), self.assertRaisesRegex(ValueError, '--distinct-views'):
                runner.main()

    def test_distinct_cache_controls_and_checkpoint_replay(self):
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = write_synthetic_cohort(root, patients=64, feature_dim=4, rna_dim=6, seed=81)
            manifest = root / 'cached.csv'
            rows = read_csv(data['manifest'])
            for index, row in enumerate(rows):
                source = fixture(root, f'C{index}', row['patient_id'])
                items, errors = inspect_slides([source])
                self.assertFalse(errors)
                cache = root / f'C{index}.h5'
                extract_slide(items[0], RECIPE, encode_fixture, SyntheticSlide, cache,
                              'synthetic-run', 'synthetic-encoder', batch_size=2,
                              include_reference=True, distinct_views=True)
                del row['wsi_pt']
                row['wsi_h5'] = cache.name
            write_csv(manifest, rows)
            validation = runner.load_stream_manifest(manifest, path_views='cached_uni',
                                                     include_test=False)['val']
            rotated = torch.arange(len(validation['ids'])).roll(1)
            rank_one_modes = ('score_projected', 'score_unscreened', 'rank_one_cov')
            for mode in ('direct', 'projected', 'raw', 'off', *rank_one_modes):
                with self.subTest(mode=mode):
                    out = root / mode
                    args = ['train_pathway_parity.py', '--manifest', str(manifest),
                            '--survival-reference', str(data['survival_reference']),
                            '--genes', str(data['genes']), '--pathways', str(data['gmt']),
                            '--num-patches', '6', '--patch-chunk-size', '3',
                            '--endpoint', 'SYNTHETIC', '--time-unit', 'months',
                            '--split-name', 'generated', '--epochs', '3', '--out', str(out),
                            '--three-branch', '--three-branch-path-views', 'image_d4',
                            '--three-branch-interaction', mode]
                    if mode != 'direct':
                        args += ['--three-branch-warmup', '1']
                    with patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()):
                        runner.main()
                    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
                    self.assertEqual(report['training_views']['cache_source'], 'cached_uni')
                    refit = report['three_branch_additive_refit']
                    if mode == 'direct':
                        self.assertTrue(report['training_views']['views_enabled_during_training'])
                        self.assertTrue(all(row['training_stage'] == 'direct'
                                            and row['eligible_for_best_checkpoint']
                                            and 'joint_alignment' in row['auxiliary_terms']
                                            for row in report['history']))
                        self.assertIsNone(refit)
                    else:
                        self.assertTrue(report['training_views']['views_enabled_in_stage_one'])
                        self.assertEqual(report['history'][1]['patient_batches'], [48])
                        self.assertGreaterEqual(report['best_epoch'], 2)
                        self.assertEqual(refit['training_patients'], 48)
                        self.assertGreater(refit['closure_evaluations'], 0)
                        self.assertLess(refit['nll_after'], refit['nll_before'])
                    projection = report['three_branch_projection']
                    self.assertEqual(projection is None, mode in ('direct', 'off', 'raw'))
                    if mode in rank_one_modes:
                        self.assertEqual(projection['patients'], 48)
                        self.assertIn('score_direction', projection)
                    for selection in ('best', 'last'):
                        checkpoint = torch.load(out / f'checkpoint_{selection}.pt',
                                                map_location='cpu', weights_only=True)
                        self.assertEqual(checkpoint['epoch'], report[f'{selection}_epoch'])
                        self.assertEqual(checkpoint['three_branch_additive_refit'], refit)
                        self.assertEqual(checkpoint['three_branch_projection'], projection)
                        self.assertEqual(checkpoint['model_kwargs']['interaction_mode'], mode)
                        self.assertEqual(checkpoint['training_stage'],
                                         'direct' if mode == 'direct' else 'interaction')
                        matched = runner.predict_parity_checkpoint(checkpoint, validation)
                        mismatched = runner.predict_parity_checkpoint(
                            checkpoint, validation, interaction_rna_order=rotated)
                        predictions = read_csv(out / f'val_predictions_{selection}.csv')
                        self.assertEqual([row['patient_id'] for row in predictions], validation['ids'])
                        expected = [[float(row[f'survival_bin_{i}']) for i in range(4)]
                                    for row in predictions]
                        np.testing.assert_allclose(matched['survival'], expected, rtol=0, atol=1e-7)
                        np.testing.assert_allclose(matched['risk'], [float(row['risk']) for row in predictions],
                                                   rtol=0, atol=1e-7)
                        delta = (mismatched['logits'] - matched['logits']).abs().max().item()
                        if mode in rank_one_modes:
                            self.assert_rank_one_replay(checkpoint, validation, rotated, mismatched, delta)
                        elif mode == 'off':
                            self.assertEqual(delta, 0.)
                        else:
                            self.assertGreater(delta, 1e-6)

    @torch.no_grad()
    def assert_rank_one_replay(self, checkpoint, validation, rotated, mismatched, delta):
        model = runner.ThreeBranchDenseSurvival(**checkpoint['model_kwargs']).eval()
        model.load_state_dict(checkpoint['model_state'], strict=True)
        fit = checkpoint['three_branch_projection']['score_direction']
        self.assertEqual(bool(model.score_interaction.active), fit['active'])
        pathway = checkpoint['pathway_mapping']['pathways'][fit['selected_pathway']]
        self.assertEqual(fit['selected_pathway_name'], pathway['name'])
        self.assertEqual(fit['selected_pathway_id'], pathway['id'])
        eligible = fit['active'] and bool(model.estimable_bins.any())
        self.assertEqual(fit['selection_status'], 'eligible_for_readout' if eligible else 'candidate_only')
        mode = model.interaction_mode
        self.assertEqual(fit['source'], 'cross_covariance' if mode == 'rank_one_cov' else 'survival_score')
        self.assertEqual(fit['permutations'], 31 if mode == 'score_projected' else 0)
        if fit['active']:
            self.assertEqual(model.score_interaction.selected_pathway.item(), fit['selected_pathway'])
        else:
            self.assertEqual(delta, 0.)
        budgeted = runner._budget(validation, checkpoint['num_patches'], 'eval', seed=0)
        normalized = runner.transform_rna(validation['rna'], checkpoint)
        bag = [budgeted['bags'][0]]
        chunk = checkpoint['patch_chunk_size']
        own, = model.extract_view(bag, normalized[:1], chunk, include_fused=False)
        other = int(rotated[0])
        mixed, = model.extract_view(bag, normalized[other:other + 1], chunk, include_fused=False)
        expected = model.additive_logits(own) + model.interaction_strength * model.adjusted_joint_logits(mixed)
        torch.testing.assert_close(mismatched['logits'][:1], expected)
        if not model.estimable_bins.any():
            self.assertEqual(delta, 0.)
