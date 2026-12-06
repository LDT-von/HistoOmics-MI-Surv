"""Repeat the arm-6 read-out on the archived MIIB weights to measure stability.

The arm 6 read-out is a zero-initialised linear probe over the frozen Fusion
CLS.  It has no stochastic component of its own: the probe starts at zero,
the optimiser is plain AdamW, and the patient batches come from a fixed
generator.  A different global seed therefore cannot change the trajectory.

What this script measures instead is the quantity that actually moves: the
run to run spread of the read-out when the same weights, plan and data are
processed again in a fresh process.  That is the spread recorded in
MIIB_ATTENTION_NONDETERMINISM_20261201.md, and it is the limit that any
comparison between the arms has to respect.

Each repetition runs in its own process so the measurement is a genuine
independent execution rather than a second call inside one interpreter.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ARCHIVE = Path('/data1/decur_runs/ROUTED_FIVE_ARM_CURVES_FOLD0_20261130_154931_rtvT11')


def one_repetition(source, destination, device, seed, epochs):
    """Run the frozen MIIB readouts once in a separate process."""
    code = (
        'import json, sys, torch;'
        'from pathlib import Path;'
        'sys.path.insert(0, %s);'
        'import comparison_miib_readout as readout;'
        'torch.manual_seed(%d);'
        'readout.run(Path(%s), Path(%s), torch.device(%s), epochs=%d);'
        'summary = json.load(open(%s + "/summary.json", encoding="utf-8"));'
        'arm6 = [row for row in summary["arms"] if row["arm"] == 6][0];'
        'print(json.dumps({"tag": "arm6", "c_index": arm6["Harrell_C"],'
        ' "validation_nll": arm6["NLL"], "epoch": arm6["epoch"]}))'
        % (json.dumps(str(REPO)), seed,
           json.dumps(str(source)), json.dumps(str(destination)), json.dumps(str(device)),
           epochs, json.dumps(str(destination)))
    )
    environment = dict(os.environ)
    environment['PYTHONHASHSEED'] = '0'
    environment['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    completed = subprocess.run([sys.executable, '-c', code], cwd=str(REPO),
                               capture_output=True, text=True, env=environment)
    if completed.returncode != 0:
        raise RuntimeError(f'Repetition failed:\n{completed.stdout}\n{completed.stderr}')
    line = [l for l in completed.stdout.splitlines() if l.startswith('{"tag"')]
    if not line:
        raise RuntimeError(f'No result line in:\n{completed.stdout}')
    return json.loads(line[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, default=ARCHIVE)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=35)
    parser.add_argument('--seeds', default='',
                        help='Comma separated seeds, one per repetition (default 3, 13, 29)')
    args = parser.parse_args()

    source = args.source_run.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    seeds = ([int(s) for s in args.seeds.split(',') if s.strip()]
             if args.seeds.strip() else [3, 13, 29][:args.repeats])

    repetitions = []
    for index, seed in enumerate(seeds):
        directory = out / f'repeat{index}_seed{seed}'
        print(f'--- repetition {index + 1}/{len(seeds)}, seed {seed} ---', flush=True)
        result = one_repetition(source, directory, args.device, seed, args.epochs)
        result['seed'] = seed
        repetitions.append(result)
        print(json.dumps({'seed': seed, 'c_index': result['c_index'],
                          'validation_nll': result['validation_nll'],
                          'epoch': result['epoch']}), flush=True)

    values = [r['c_index'] for r in repetitions]
    nlls = [r['validation_nll'] for r in repetitions]
    summary = dict(
        purpose='Run to run stability of the arm 6 Fusion CLS read-out on the archived MIIB weights.',
        source_run=str(source), device=args.device, epochs=args.epochs,
        seeds=[r['seed'] for r in repetitions],
        note=('The probe starts at zero, the optimiser is plain AdamW and the patient '
              'batches come from a fixed generator, so a different global seed does not '
              'change the trajectory. The measured spread is the run to run spread of '
              'the read-out, not a seed effect.'),
        last_epoch_Harrell_C=values, last_epoch_validation_nll=nlls,
        last_epoch_spread=max(values) - min(values),
        last_epoch_nll_spread=max(nlls) - min(nlls),
        repetitions=repetitions,
    )
    (out / 'stability.json').write_text(json.dumps(summary, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({'repeats': len(repetitions), 'last_epoch_C': values,
                      'spread': summary['last_epoch_spread']}, indent=1))


if __name__ == '__main__':
    main()
