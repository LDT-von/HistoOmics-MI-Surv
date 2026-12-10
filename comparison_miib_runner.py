"""MIIB pretraining and frozen four-CLS survival readout for reference-locked inputs."""
import json
import time

import torch

from cancer_parity import discrete_nll
from cancer_parity_bag import BudgetedPatientBag
from cancer_rna import fit_rna_scaler, transform_rna
from comparison_batching import patient_batches, reserve_reference_donors
from comparison_miib import MIIB_MODEL, PROBE_FEATURES, fit_miib


def run_miib(plan, plan_sha, destination, device, runtime, smoke,
             cohort, bags, labels, reference, edges, minimum, check_inputs):
    from comparison_fold0 import evaluate_logits, json_hash, save_predictions, write_new

    started = time.perf_counter()
    settings = plan['settings']
    seed, size, chunk = (settings[k] for k in ('seed', 'patient_batch_size', 'patch_chunk_size'))
    count = 1 if smoke else settings['epochs']
    fit, (_, donor_ids) = reserve_reference_donors(cohort['train'], plan['miib_reference_donors'], minimum, seed)
    fit_ids = set(fit['ids'])
    fit_rows = torch.tensor([i for i, identity in enumerate(cohort['train']['ids']) if identity in fit_ids])
    scaler = fit_rna_scaler(fit['rna'], settings['rna_scale_policy'])
    val_rna = transform_rna(cohort['val']['rna'], scaler)
    train = dict(rna=transform_rna(fit['rna'], scaler), label=labels['train'][fit_rows],
                 censorship=torch.as_tensor(1 - reference['train'][1])[fit_rows],
                 bags=[bags['train'][i] for i in fit_rows.tolist()])

    def schedule(epochs):
        generator = torch.Generator().manual_seed(seed)
        return [patient_batches(torch.randperm(len(fit_rows), generator=generator), size, minimum)
                for _ in range(epochs)]

    def likelihood(logits, batch):
        return discrete_nll(logits, batch['label'], batch['censorship'], settings['alpha_surv'])

    fixed = [BudgetedPatientBag(bag, settings['num_patches'], 'eval', seed) for bag in fit['bags']]
    continuation = schedule(count)
    ssl_count = 1 if smoke else plan['miib_settings']['ssl_epochs']
    pretraining = continuation[:ssl_count] if ssl_count <= count else schedule(ssl_count)
    contract = dict(plan_sha256=plan_sha, runtime=runtime, smoke_only=smoke,
                    train_fit_patients=len(fit_rows), donor_patients=len(donor_ids),
                    train_fit_ids_sha256=json_hash(fit['ids']), donor_ids_sha256=json_hash(donor_ids),
                    training_sampling_sha256=json_hash([bag._rows for bag in fixed]),
                    training_schedule_sha256=json_hash([[ix.tolist() for ix in batch]
                                                        for batch in continuation]),
                    batch_sizes=[[len(ix) for ix in batch] for batch in continuation])
    comparison = dict(**contract, protocol=plan['protocol'], settings=settings,
                      loss_version=settings['loss_version'], test_evaluated=False,
                      comparison_models=[MIIB_MODEL], selection='prespecified_last',
                      epochs_completed=count, last_epoch=count,
                      patients=plan['inputs']['patients'], events=plan['inputs']['events'])
    curve_mode = plan.get('validation_curves', False)
    curve = []
    if curve_mode:
        comparison.update(validation_curves=True, validation_curve=curve)
    best_c, lowest_nll = -float('inf'), float('inf')
    last_score = None

    def record_validation(epoch, logits, checkpoint_at):
        nonlocal last_score, best_c, lowest_nll
        last_score = evaluate_logits(logits, labels['val'], reference, edges)
        metrics, _ = last_score
        c, nll = metrics['c_index'], metrics['validation_nll']
        row = dict(epoch=epoch, Harrell_C=c, NLL=nll)
        curve.append(row)
        for improved, name in ((c > best_c, 'best_c'), (nll < lowest_nll, 'min_nll')):
            if improved:
                path = destination / f'checkpoint_{name}.pt'
                temporary = path.with_suffix('.tmp')
                torch.save(dict(**checkpoint_at(epoch), validation_point=row), temporary)
                temporary.replace(path)
        best_c, lowest_nll = max(best_c, c), min(lowest_nll, nll)
        print(json.dumps(dict(stage='supervised_validation', model=MIIB_MODEL, **row)), flush=True)

    def curve_end():
        if len(curve) != count or curve[-1]['epoch'] != count:
            raise RuntimeError('Missing supervised validation epochs')
        return last_score

    def miib_checkpoint(epoch, state):
        return dict(**scaler, **state, plan_sha256=plan_sha, epoch=epoch,
                    num_patches=settings['num_patches'], patch_chunk_size=chunk,
                    bin_edges=plan['inputs']['bin_edges'])

    def observe_probe(epoch, logits, checkpoint_state):
        record_validation(epoch, logits, lambda k: miib_checkpoint(k, checkpoint_state()))

    train['bags'] = fixed
    logits, state, history, ssl, parameters, scalars = fit_miib(
        plan, train, bags['val'], val_rna, continuation, device, likelihood,
        after_epoch=observe_probe if curve_mode else None,
        ssl_schedules=pretraining)
    expected_batches = [len(batches) for batches in continuation]
    if ([row['batches'] for row in history] != expected_batches
            or [row['batches'] for row in ssl['history']] != [len(batches) for batches in pretraining]
            or ssl['epochs'] != ssl_count):
        raise RuntimeError('MIIB did not consume the locked SSL or survival optimizer-step budget')
    metrics, survival = curve_end() if curve_mode else evaluate_logits(logits, labels['val'], reference, edges)
    check_inputs()
    torch.save(miib_checkpoint(count, state), destination / 'checkpoint_last.pt')
    save_predictions(destination / 'val_predictions_last.csv', cohort['val']['ids'], survival)
    result = dict(**comparison, model_id=MIIB_MODEL, probe_readout='four', probe_feature_order=list(PROBE_FEATURES),
                  miib_settings=plan['miib_settings'], last_validation=metrics,
                  ssl_pretrain=ssl, optimizer_steps=sum(expected_batches),
                  training_objective='MIIB self-supervision then a frozen four-CLS patientwise NLL probe with L2',
                  gradient_parameter_names=parameters, updated_parameter_tensors=len(parameters),
                  updated_scalar_parameters=scalars, history=history, wall_seconds=time.perf_counter() - started)
    write_new(destination / 'report.json', result)
    return result
