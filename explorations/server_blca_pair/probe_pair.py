"""Run the main Fusion readout and one locked RNA readout on a single DSS fold."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from torch import nn

from cancer_parity import dct_bin_edges, discrete_nll, discretize_labels
from cancer_parity_bag import BudgetedPatientBag
from cancer_rna import fit_rna_scaler, transform_rna
from cancer_stream_data import load_stream_manifest, stream_cohort_fingerprint
from comparison_fold0 import close, digest, evaluate_logits, read_reference, save_predictions
from comparison_miib import FullQueryMIIB, MIIB_SETTINGS, encode_fused, fit_miib

SEED = 3
LR = .0005
WD = .0005
PATCHES = 256
BATCH = 8
EPOCHS = 10


def write_json(path, value):
    with path.open('x', encoding='utf-8') as file:
        json.dump(value, file, allow_nan=False, indent=2)
        file.write('\n')


def likelihood(logits, batch):
    return discrete_nll(logits.double(), batch['label'], batch['censorship'].double(), alpha=.5)


def schedule(length, epochs):
    if length < 2:
        raise ValueError('At least two training patients are required')
    generator = torch.Generator().manual_seed(SEED)
    result = []
    for _ in range(epochs):
        batches = list(torch.randperm(length, generator=generator).split(BATCH))
        if len(batches[-1]) == 1:
            tail = batches.pop()
            batches[-1] = torch.cat((batches[-1], tail))
        result.append(batches)
    return result


def archived_state(run, input_hashes, args):
    file = run/'plan.json'
    checkpoint = run/'miib_full_query/checkpoint_last.pt'
    plan = json.loads(file.read_text(encoding='utf-8'))
    report = json.loads((checkpoint.parent/'report.json').read_text(encoding='utf-8'))
    plan_sha = digest(file)
    if report.get('plan_sha256') != plan_sha:
        raise ValueError('Archived run is not tied to the selected input plan')
    source = plan['inputs']
    file_hashes = source['file_sha256']
    for path, desc in [(args.manifest, 'manifest'),(args.survival_reference,'survival_reference')]:
        matches = [v for name,v in file_hashes.items() if Path(name).resolve() == path.resolve()]
        if matches != [input_hashes[desc]]:
            raise ValueError(f'Archived encoder has a different {desc}')
    if source['cohort_input_sha256'] != input_hashes['cohort_input']:
        raise ValueError('Archived encoder was fitted on a different cohort or feature set')
    if plan['settings']['num_patches'] != args.patches:
        raise ValueError('Use the same patch budget as the selected archive')
    if args.rna_scale != 'none':
        raise ValueError('Use --rna-scale none to preserve the archived model input')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state.get('architecture') != 'FullQueryMIIB':
        raise ValueError('Expected a verified FullQueryMIIB archive')
    return state, dict(plan_sha256=plan_sha, encoder_sha256=digest(checkpoint))


@torch.no_grad()
def rna_cls(model, rna, device):
    outputs = []
    for patient in rna.split(1):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=='cuda'):
            outputs.append(model.fusion(model.rna_input(patient.to(device))).float().cpu())
    return torch.cat(outputs)


def fit_readout(features, train, batches, device, *, center, initialize):
    fitting, val = features
    mean = fitting.mean(0) if center else torch.zeros_like(fitting[0])
    fitting, val = [(x-mean).to(device) for x in (fitting,val)]
    torch.manual_seed(SEED)
    probe = nn.Linear(fitting.shape[1],4).to(device)
    labels, censor = train['label'], train['censorship']
    with torch.no_grad():
        probe.weight.zero_()
        probe.bias.zero_()
        if initialize:
            bins = torch.arange(4)
            event = (1-censor).float()
            weighted_set = ((labels[:,None]>=bins) * (.5+.5*event[:,None])).sum(0)
            bin_events = ((labels[:,None]==bins) * event[:,None]).sum(0)
            init = (bin_events/weighted_set).clamp(1e-5,1-1e-5).logit()
            probe.bias.copy_(init)
        else:
            init = torch.zeros(4)
    labels,censor = labels.to(device),censor.to(device)
    optimizer = torch.optim.AdamW(probe.parameters(),lr=LR,weight_decay=WD)
    history = []
    for indices in batches:
        total = 0.
        for ix in indices:
            batch = {'label':labels[ix], 'censorship':censor[ix]}
            nll = likelihood(probe(fitting[ix]),batch)
            loss = nll + MIIB_SETTINGS['probe_l2']*probe.weight.square().sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(),float('inf'),error_if_nonfinite=True)
            optimizer.step()
            total += ix.numel()*float(nll.detach())
        history.append(total/len(fitting))
    with torch.no_grad():
        logits = probe(val).cpu()
    return logits, dict(probe=probe.cpu().state_dict(), mean=mean, initial_intercept=init, history=history)


def run(args, device):
    with args.manifest.open(encoding='utf-8-sig', newline='') as file:
        manifest_rows = list(csv.DictReader(file))
    if any(row['split'].strip().lower() not in ('train', 'val') for row in manifest_rows):
        raise ValueError('This exploration requires a train/val-only manifest')
    input_hashes = dict(manifest=digest(args.manifest),survival_reference=digest(args.survival_reference))
    cohort = load_stream_manifest(args.manifest,'single_view',include_test=False)
    try:
        train_ids, val_ids = [cohort[key]['ids'] for key in ('train','val')]
        input_hashes['cohort_input'] = stream_cohort_fingerprint(cohort,'single_view')
        ref = read_reference(args.survival_reference,cohort)
        edges = dct_bin_edges(*ref['train'],4)
        train_t, train_e = ref['train']
        val_t, val_e = ref['val']
        train_y, val_y = [torch.from_numpy(discretize_labels(t,edges)) for t in (train_t,val_t)]
        scaling = fit_rna_scaler(cohort['train']['rna'],args.rna_scale)
        train_rna, val_rna = [transform_rna(cohort[key]['rna'],scaling) for key in ('train','val')]
        train_bags, val_bags = [[BudgetedPatientBag(b,args.patches,'eval',SEED) for b in cohort[key]['bags']]
                               for key in ('train','val')]
        train = dict(bags=train_bags,rna=train_rna,label=train_y,censorship=torch.from_numpy(1-train_e))
        batches = schedule(len(train_bags),args.epochs)
        plan = dict(settings=dict(patch_chunk_size=args.patches,n_bins=4,lr=LR,weight_decay=WD),
                    miib_settings=dict(MIIB_SETTINGS,ssl_epochs=args.epochs),
                    inputs=dict(path_dim=train_bags[0].feature_dim,rna_dim=train_rna.shape[1]))
        if args.archived_run:
            state, provenance = archived_state(args.archived_run,input_hashes,args)
            base_logits, base_head, ssl = None, None, {'epochs_this_job':0}
        else:
            torch.manual_seed(SEED)
            base_logits,state,history,ssl,_,_ = fit_miib(plan,train,val_bags,val_rna,batches,device,likelihood)
            base_head = dict(probe={k:v.cpu() for k,v in state['probe_state'].items()},history=history)
            provenance = None
        model = FullQueryMIIB(**state['model_kwargs']).to(device).eval().requires_grad_(False)
        model.load_state_dict(state['model_state'],strict=True)
        if args.archived_run:
            settings = plan['settings']
            joint = [encode_fused(model,bags,rna,settings,device)
                     for bags,rna in [(train_bags,train_rna),(val_bags,val_rna)]]
            base_logits, base_head = fit_readout(joint,train,batches,device,center=False,initialize=False)
        rna_features = [rna_cls(model,input_,device) for input_ in (train_rna,val_rna)]
        rna_logits, rna_head = fit_readout(rna_features,train,batches,device,center=True,initialize=True)
        results, arrays = {}, {}
        for name, logits in [('fusion',base_logits),('rna_centered_riskset',rna_logits)]:
            metrics, survival = evaluate_logits(logits,val_y,ref,edges)
            results[name] = dict(Harrell_C=float(metrics['c_index']),NLL=float(metrics['validation_nll']))
            save_predictions(args.out/(name+'_val_predictions.csv'),val_ids,survival)
            arrays[name+'_logits'] = logits.numpy()
        for group in cohort.values():
            for bag in group['bags']:
                bag.assert_unchanged()
        if digest(args.manifest) != input_hashes['manifest'] or digest(args.survival_reference) != input_hashes['survival_reference']:
            raise ValueError('The input manifest or survival reference changed during the run')
        frozen = {k:v.detach().cpu() for k,v in state['model_state'].items()}
        torch.save(dict(encoder=frozen,model_kwargs=state['model_kwargs'],fusion=base_head,rna=rna_head,
                        rna_scaler=scaling),args.out/'weights.pt')
        with (args.out/'val_logits.npz').open('wb') as file:
            np.savez_compressed(file,patient_ids=np.asarray(val_ids),time=val_t,
                                event=val_e,labels=val_y.numpy(),**arrays)
        report = dict(fold=args.fold_label,endpoint='DSS months',train_patients=len(train_ids),
                      validation_patients=len(val_ids),validation_events=int(val_e.sum()),
                      seed=SEED,patches=args.patches,rna_scale=args.rna_scale,probe_epochs=args.epochs,
                      bin_edges=[None if math.isinf(x) else float(x) for x in edges],
                      encoder_archive=provenance,ssl=ssl,input_sha256=input_hashes,
                      source_commit=os.environ.get('HISTOOMICS_PAIR_COMMIT'),
                      torch=str(torch.__version__),device=str(device),results=results,
                      delta_c=results['rna_centered_riskset']['Harrell_C']-results['fusion']['Harrell_C'],
                      delta_nll=results['rna_centered_riskset']['NLL']-results['fusion']['NLL'])
        write_json(args.out/'report.json',report)
        print(json.dumps({k:v for k,v in report.items() if k not in ('ssl','input_sha256')},indent=2),flush=True)
    finally:
        close(cohort)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--survival-reference',type=Path,required=True)
    p.add_argument('--fold-label',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--patches',type=int,default=PATCHES)
    p.add_argument('--epochs',type=int,default=EPOCHS)
    p.add_argument('--rna-scale',choices=('clamp','none'),default='clamp')
    p.add_argument('--archived-run',type=Path)
    args = p.parse_args()
    if args.patches<1 or args.epochs<1:
        p.error('Patch and training budgets must be positive')
    device = torch.device(args.device)
    if device.type not in ('cpu','cuda') or (device.type=='cuda' and not torch.cuda.is_available()):
        p.error('Pass a usable CUDA device or CPU')
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True,exist_ok=False)
    run(args,device)


if __name__ == '__main__':
    main()
