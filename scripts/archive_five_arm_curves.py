"""Archive the five-arm routed fold0 per-epoch validation comparison.

Reads the completed run directory and writes a provenance archive under
results/. Patient identifiers, per-patient predictions and model weights are
NOT copied: only aggregate metrics, hashes and the per-epoch validation
curves are published.
"""
import hashlib
import json
from pathlib import Path
import sys

RUN = Path('/data1/decur_runs/ROUTED_FIVE_ARM_CURVES_FOLD0_20261130_154931_rtvT11')
OUT = Path('results/routed_five_arm_curves_fold0_20261130.json')
ARMS = ('routed_ru_nll', 'routed_ru_aux', 'routed_s_nll', 'routed_s_miib', 'miib_full_query')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    summary = json.loads((RUN / 'summary.json').read_text(encoding='utf-8'))
    curve = summary['epoch_validation']
    curves, peaks = curve['curves'], curve['peaks']

    for arm in ARMS:
        if sorted(p['epoch'] for p in curves[arm]) != list(range(1, 31)):
            raise SystemExit(f'{arm}: incomplete validation curve')
        if len(curves[arm]) != 30:
            raise SystemExit(f'{arm}: expected 30 curve points')

    arms = []
    for row in summary['rows']:
        arm = row['model']
        peak = peaks[arm]
        arms.append({**row,
                     'validation_curve': curves[arm],
                     'peak_highest_C': peak['highest_C'],
                     'peak_lowest_NLL': peak['lowest_NLL'],
                     'epoch30': curves[arm][-1]})

    artifacts = {}
    for name in ('plan.json', 'summary.json', 'summary_curves.csv', 'summary_curves.png'):
        path = RUN / name
        if path.exists():
            artifacts[name] = digest(path)
    for arm in ARMS:
        for name in ('report.json', 'checkpoint_last.pt', 'checkpoint_best_c.pt',
                     'checkpoint_min_nll.pt', 'val_predictions_last.csv'):
            path = RUN / arm / name
            if path.exists():
                artifacts[f'{arm}/{name}'] = digest(path)
    for name in ('stage0.log', 'routed_ru_nll.log', 'routed_ru_aux.log', 'routed_s_nll.log',
                 'routed_s_miib.log', 'miib_full_query.log'):
        path = RUN / name
        if path.exists():
            artifacts[name] = digest(path)
    stage0 = RUN / 'stage0' / 'checkpoint.pt'
    if stage0.exists():
        artifacts['stage0/checkpoint.pt'] = digest(stage0)

    archive = {
        'archive_id': 'routed_five_arm_curves_fold0_20261130_154931',
        'archived_at': '2026-12-01',
        'source_run_dir': str(RUN),
        'protocol': summary['protocol'],
        'plan_sha256': summary['plan_sha256'],
        'stage0_sha256': summary['stage0_sha256'],
        'training_sampling_sha256': summary['training_sampling_sha256'],
        'training_schedule_sha256': summary['training_schedule_sha256'],
        'runtime': summary['runtime'],
        'patients': summary['patients'],
        'train_fit_patients': summary['train_fit_patients'],
        'donor_patients': summary['donor_patients'],
        'selection': summary['selection'],
        'scope': summary['scope'],
        'patch_policy': summary['patch_policy'],
        'path_view_note': summary['path_view_note'],
        'ru_objective_note': summary['ru_objective_note'],
        'ru_warmup_validation': summary['ru_warmup_validation'],
        'teacher': summary['teacher'],
        'primary_comparison': summary['primary_comparison'],
        'direct_student_comparison': summary['direct_student_comparison'],
        'standalone_miib_comparisons': summary['standalone_miib_comparisons'],
        'standalone_miib_note': summary['standalone_miib_note'],
        'curve_selection_note': curve['selection_note'],
        'curve_epochs': 30,
        'curve_rows': sum(len(curves[arm]) for arm in ARMS),
        'arms': arms,
        'artifact_sha256': artifacts,
        'notes': [
            'Each arm reports a 30-point per-epoch validation curve on the same 77 '
            'development-validation patients. Every arm stores checkpoint_best_c.pt, '
            'checkpoint_min_nll.pt and checkpoint_last.pt.',
            'peak_highest_C and peak_lowest_NLL are the selected epoch with its paired '
            'metric from that same epoch; exact ties take the earliest epoch. The '
            'prespecified primary comparison remains the final epoch (30).',
            'The four routed arms share one stage-0 checkpoint; miib_full_query starts '
            'from random weights, pretrains 30 self-supervised epochs, freezes the '
            'fusion encoder and then trains a 30-epoch survival probe.',
            'Only routed_s_miib queries the frozen teacher. The direct_student_comparison '
            'against routed_s_nll is the only contrast that isolates the three MIIB '
            'objectives, because both students share the head architecture, the student '
            'initialization and the frozen R/U encoder.',
            'Validation split is a previously inspected development split; the outer test '
            'was never evaluated. Peaks describe the training process on those patients '
            'and are not independent test results.',
            'Patient data, per-patient predictions and model weights stay on this '
            'machine; only aggregate metrics and file hashes are published here.',
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(archive, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(f'wrote {OUT}  curve_rows={archive["curve_rows"]}  artifacts={len(artifacts)}')


if __name__ == '__main__':
    sys.exit(main())
