import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from comparison_routed_curves import summarize_curves, write_curve_outputs


def records():
    reports = []
    for arm in ('routed_ru_aux', 'routed_ru_nll', 'routed_s_miib', 'routed_s_nll', 'miib_full_query'):
        trajectory = [dict(epoch=1, Harrell_C=.72, NLL=1.3),
                      dict(epoch=2, Harrell_C=.60, NLL=.8),
                      dict(epoch=3, Harrell_C=.72, NLL=.8)]
        reports.append(dict(model_id=arm, validation_curve=trajectory,
                            last_validation=dict(c_index=.72, validation_nll=.8)))
    return reports


class RoutedCurveTest(unittest.TestCase):
    def test_extrema_keep_paired_metrics_and_earliest_exact_tie(self):
        data = records()
        summary = summarize_curves(data, 3)
        for record in data:
            arm = record['model_id']
            peaks = summary['peaks'][arm]
            self.assertEqual(peaks['highest_C'], dict(epoch=1, Harrell_C=.72, NLL=1.3))
            self.assertEqual(peaks['lowest_NLL'], dict(epoch=2, Harrell_C=.60, NLL=.8))
            self.assertEqual(peaks['last'], dict(epoch=3, Harrell_C=.72, NLL=.8))
            self.assertEqual(summary['curves'][arm], record['validation_curve'])

    def test_rejects_partial_or_inconsistent_curves(self):
        with self.assertRaisesRegex(ValueError, 'exactly the 5'):
            summarize_curves(records()[:-1], 3)
        self.assertEqual(len(summarize_curves(records()[:-1], 3, include_miib=False)['curves']), 4)
        for bad in (dict(epoch=2), dict(epoch=True), dict(Harrell_C=float('nan')),
                    dict(Harrell_C=1.2), dict(NLL=float('inf')), dict(NLL=-.1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                data = records()
                data[0]['validation_curve'][0].update(bad)
                summarize_curves(data, 3)
        data = records()
        data[0]['last_validation']['c_index'] = .51
        with self.assertRaisesRegex(ValueError, 'endpoint differs'):
            summarize_curves(data, 3)
        data[0]['validation_curve'].pop()
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            summarize_curves(data, 3)

    def test_export_is_retryable_and_refuses_to_overwrite_other_results(self):
        summary = summarize_curves(records(), 3)
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / 'five_arm.json'
            csv_path = out.with_name('five_arm_curves.csv')
            png_path = out.with_name('five_arm_curves.png')
            write_curve_outputs(out, summary)
            with csv_path.open(encoding='utf-8', newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 15)
            for row in rows:
                expected = summary['curves'][row['model']][int(row['epoch']) - 1]
                self.assertEqual(float(row['Harrell_C']), expected['Harrell_C'])
                self.assertEqual(float(row['NLL']), expected['NLL'])
            self.assertEqual(png_path.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
            csv_path.unlink()
            write_curve_outputs(out, summary)
            self.assertTrue(csv_path.exists())
            csv_path.unlink()
            png_path.write_bytes(b'previous export')
            with self.assertRaises(FileExistsError):
                write_curve_outputs(out, summary)
            self.assertEqual(png_path.read_bytes(), b'previous export')
            self.assertFalse(csv_path.exists())
