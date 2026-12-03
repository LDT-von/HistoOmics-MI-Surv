"""Measure the run to run spread of the arm 6 read-out under both attention policies.

The archive was produced under the permissive mode, where the Flash Attention
backward reduces dq/dk/dv along the sequence in parallel and the summation
order follows the thread schedule.  The strict mode forbids that kernel and
was measured to be bit identical across repetitions.

This script runs the same read-out several times in independent processes
under each mode and reports the spread of the final epoch score.  It answers
one question: does the arm 6 score move when the same weights, the same plan
and the same data are processed again, and by how much.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ARCHIVE = Path('/data1/decur_runs/ROUTED_FIVE_ARM_CURVES_FOLD0_20261130_154931_rtvT11')

CHILD = (
    'import json, sys, torch;'
    'from pathlib import Path;'
    'sys.path.insert(0, %(repo)s);'
    'import comparison_miib_readout as readout;'
    'torch.manual_seed(%(seed)d);'
    'torch.use_deterministic_algorithms(True, warn_only=%(warn)s);'
    'readout.run(Path(%(source)s), Path(%(dest)s), torch.device(%(device)s), epochs=%(epochs)d);'
    'summary = json.load(open(%(dest)s + "/summary.json", encoding="utf-8"));'
    'arm6 = [row for row in summary["arms"] if row["arm"] == 6][0];'
    'print(json.dumps({"tag": "arm6", "c_index": arm6["Harrell_C"],'
    ' "validation_nll": arm6["NLL"], "epoch": arm6["epoch"]}))'
)


def one_run(source, destination, device, seed, epochs, warn_only):
    code = CHILD % dict(repo=json.dumps(str(REPO)), seed=seed,
                        warn='True' if warn_only else 'False',
                        source=json.dumps(str(source)), dest=json.dumps(str(destination)),
                        device=json.dumps(str(device)), epochs=epochs)
    environment = dict(os.environ)
    environment['PYTHONHASHSEED'] = '0'
    environment['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    completed = subprocess.run([sys.executable, '-c', code], cwd=str(REPO),
                               capture_output=True, text=True, env=environment)
    if completed.returncode != 0:
        raise RuntimeError(f'Run failed:\n{completed.stdout}\n{completed.stderr}')
    line = [l for l in completed.stdout.splitlines() if l.startswith('{"tag"')]
    return json.loads(line[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, default=ARCHIVE)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=35)
    args = parser.parse_args()

    source = args.source_run.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)

    modes = {'strict': False, 'permissive': True}
    report = {}
    for mode, warn_only in modes.items():
        results = []
        for index in range(args.repeats):
            directory = out / f'{mode}_run{index}'
            print(f'--- {mode} repetition {index + 1}/{args.repeats} ---', flush=True)
            result = one_run(source, directory, args.device, 3, args.epochs, warn_only)
            results.append(result)
            print(json.dumps({'mode': mode, 'c_index': result['c_index'],
                              'validation_nll': result['validation_nll']}), flush=True)
        values = [r['c_index'] for r in results]
        nlls = [r['validation_nll'] for r in results]
        report[mode] = dict(runs=results, last_epoch_Harrell_C=values,
                            last_epoch_validation_nll=nlls,
                            Harrell_C_spread=max(values) - min(values),
                            NLL_spread=max(nlls) - min(nlls))
        print(f'{mode}: C values {values} spread {report[mode]["Harrell_C_spread"]}',
              flush=True)

    payload = dict(
        purpose='Run to run spread of the arm 6 Fusion CLS read-out under both attention policies.',
        source_run=str(source), device=args.device, epochs=args.epochs,
        repeats=args.repeats,
        note=('The read-out has no stochastic component of its own: the probe starts at '
              'zero, the optimiser is plain AdamW and the patient batches come from a '
              'fixed generator. The seed is held fixed at 3 in every repetition, so the '
              'measured spread is the run to run spread of the execution and not a seed '
              'effect. The permissive mode is the one the archive used.'),
        modes=report)
    (out / 'stability_by_mode.json').write_text(json.dumps(payload, indent=1) + '\n',
                                                  encoding='utf-8')
    print(json.dumps({mode: {'C': report[mode]['last_epoch_Harrell_C'],
                              'spread': report[mode]['Harrell_C_spread']}
                      for mode in report}, indent=1))


if __name__ == '__main__':
    main()
