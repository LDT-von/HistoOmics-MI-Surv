"""Unified ``outer_test`` comparison: one method arm and four comparator arms.

This runner replaces the two-runner arrangement (``comparison_fold0.py`` plus
``comparison_5fold.py``) for the ``outer_test`` protocol.  It runs **five
arms on one fold** under one plan, one batch schedule and one metric call:

    mdecur_full_dense   the project method, complete version (all 11 legacy and
                        all 4 dense auxiliary objectives enabled)
    pibd_2m              PIBD, upstream classes executed unchanged
    camr_2m              CAMR, upstream classes executed unchanged
    deref_2m             DeReF, upstream classes executed unchanged
    dimaf_2m             DIMAF, upstream classes executed unchanged

Why the protocol changed
------------------------
The legacy ``legacy_val`` protocol reports the **maximum** validation Harrell C
over the training epochs, selected and reported on the same patients.  On the
BLCA fold 0 validation partition that maximum carries a selection bias of
roughly 0.10-0.15 C-index over the noise floor, which is why every arm used to
score 0.73-0.75.

The ``outer_test`` protocol removes that bias:

* the survival bins, the RNA standardization and every fitted quantity come
  from the **inner_train** rows only;
* the checkpoint is selected on the **inner_val** rows (60 patients);
* the held-out **outer_test** rows (76 patients) are scored **exactly once**,
  with the checkpoint already fixed, and are never used for selection.

Both the validation-selected checkpoint (``best``) and the final checkpoint
(``last``) are reported on the outer test partition, so the table shows the
selection-free final number next to the selected one.

The RNA input is also fixed here.  The shipped matrix was z-scored over all of
its samples, which leaks the held-out rows into the input, and 27.1% of its
genes carry a constant-imputed block.  The manifest produced by
``scripts/build_outer_test_manifest.py`` holds only the fully observed genes
and re-standardises every gene on the inner_train rows only.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

from cancer_parity import (discrete_nll, discrete_survival, dct_risk,
                           parity_metrics, DISCRETE_NLL_VERSION)
from cancer_parity_audit import audit_parity_metrics
from cancer_parity_bag import BudgetedPatientBag
from cancer_pathway import read_pathway_mapping
from cancer_pathway_stream import (PathwayConfig, pathway_stream_forward, patient_batches,
                                   minimum_batch_size, validate_config, effective_weights)
from cancer_dense_model import (DensePathwaySurvival, DensePathwayConfig, DENSE_LOSS_NAMES,
                                dense_pathway_objective, dense_weights, require_full_auxiliary)
from cancer_rna import fit_rna_scaler, transform_rna
from cancer_stream_data import load_stream_manifest, stream_cohort_fingerprint
from comparison_protocol import (ALPHA_SURV, ENDPOINT, FOLDS, N_BINS, NUM_PATCHES, PROTOCOL,
                                 TIME_UNIT, close_bags, load_outer_test_fold,
                                 evaluate_outer_test, sha256_file)

PROTOCOL = 'blca_outer_test_dss_uni_v1_p4096_dnll_v1'
METHOD_MODEL = 'mdecur_full_dense'
COMPARATOR_MODELS = ('pibd_2m', 'camr_2m', 'deref_2m', 'dimaf_2m')
MODELS = (METHOD_MODEL,) + COMPARATOR_MODELS

SETTINGS = dict(
    protocol=PROTOCOL, folds=list(FOLDS), endpoint=ENDPOINT, time_unit=TIME_UNIT,
    epochs=30, seed=3, patient_batch_size=20, num_patches=NUM_PATCHES,
    patch_chunk_size=4096, n_bins=N_BINS, alpha_surv=ALPHA_SURV,
    lr=5e-4, weight_decay=5e-4, scheduler='CosineAnnealingLR(T_max=30)',
    rna_scale_policy='none',
    selection='maximum inner_val Harrell C, earliest exact tie',
    outer_test_scored_once=True,
    outer_test_note='the outer test partition is scored once with the checkpoint '
                    'already fixed; it never selects a checkpoint and never fits '
                    'a quantity',
    batching='same epoch order and merged tail for every arm; minimum B=hidden+1',
    patch_resample='train-only random rows without replacement, sorted',
)

SOURCE_MODULES = ('comparison_outer_test', 'comparison_protocol', 'comparison_sources',
                  'comparison_pibd', 'comparison_camr', 'comparison_deref', 'comparison_dimaf',
                  'cancer_parity', 'cancer_parity_audit', 'cancer_parity_bag',
                  'cancer_pathway', 'cancer_pathway_stream', 'cancer_model', 'cancer_rna',
                  'cancer_metrics', 'cancer_stream_data', 'cancer_single_view',
                  'cancer_stream', 'decur_losses', 'cancer_dense_model',
                  'cancer_dense_tokens')

PATHWAY_SOURCES = {
    'pibd': 'protocol GMT (combine_signatures) mapped by exact gene symbol',
    'deref': 'upstream DeReF csv/signatures.csv six functional families',
    'dimaf': 'protocol GMT (combine_signatures) mapped by exact gene symbol',
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode('utf-8')).hexdigest()


def write_new(path, data):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def source_hashes():
    return {name: digest(importlib.import_module(name).__file__) for name in SOURCE_MODULES}


def runtime_versions():
    return {'python': platform.python_version(), 'torch': str(torch.__version__),
            'numpy': np.__version__,
            'sksurv': importlib.import_module('sksurv').__version__}


# ------------------------------------------------------------------ pathway
def load_gene_names(genes_path, rna_dim):
    genes = [gene.strip() for gene in
             Path(genes_path).read_text(encoding='utf-8-sig').splitlines()]
    if len(genes) != rna_dim or len(set(genes)) != len(genes) or any(not g for g in genes):
        raise ValueError('Ordered gene names must match the RNA dimension exactly')
    return genes


def load_deref_groups(path, gene_names, min_genes=5):
    """The six upstream DeReF functional families mapped by exact gene symbol.

    Only gene names and the ordered RNA schema are used, never expression
    values or labels.
    """
    import pandas as pd
    signatures = pd.read_csv(path)
    index = {gene: i for i, gene in enumerate(gene_names)}
    groups, skipped = [], []
    for column in signatures.columns:
        members = [g.strip() for g in signatures[column].dropna().unique() if str(g).strip()]
        matched = sorted(index[g] for g in members if g in index)
        if len(matched) < min_genes:
            skipped.append({'family': column, 'source_genes': len(members),
                            'matched_genes': len(matched)})
        else:
            groups.append({'family': column, 'indices': matched,
                           'source_genes': len(members), 'matched_genes': len(matched)})
    if len(groups) != 6:
        raise ValueError(f'DeReF needs exactly 6 usable functional families, got {len(groups)}')
    return {'groups': groups, 'skipped': skipped, 'signatures_sha256': sha256_file(path)}


# ------------------------------------------------------------------ the plan
def make_plan(fold, manifest, survival_reference, genes_path, gmt_path,
              deref_signatures, device='cuda'):
    """Freeze every input, code hash and protocol constant of one fold."""
    if fold not in FOLDS:
        raise ValueError(f'Unknown fold {fold}')
    cohort = load_outer_test_fold(manifest, survival_reference, fold)
    try:
        gene_names = load_gene_names(genes_path, cohort.train_rna.shape[1])
        pathway = read_pathway_mapping(genes_path, gmt_path, cohort.train_rna.shape[1])
        deref = load_deref_groups(deref_signatures, gene_names)
        import comparison_sources as sources
        upstream = sources.verify_upstream()
        return {
            'protocol': PROTOCOL,
            'settings': SETTINGS,
            'fold': fold,
            'models': list(MODELS),
            'method_model': METHOD_MODEL,
            'comparator_models': list(COMPARATOR_MODELS),
            'unavailable_models': {
                'murrenet': 'Verified author implementation not available; no placeholder model.',
                'mohd': 'Verified author implementation and hierarchical input contract not available.'},
            'inputs': cohort.metadata(),
            'pathway_mapping': {
                'gene_sha256': pathway['gene_sha256'],
                'pathway_sha256': pathway['pathway_sha256'],
                'pathways': [{k: v for k, v in item.items() if k != 'indices'}
                             | {'indices_sha256': json_hash(item['indices'])}
                             for item in pathway['pathways']],
                'pathway_count': len(pathway['pathways']),
                'skipped_pathway_count': len(pathway['skipped_pathways']),
                'source': PATHWAY_SOURCES['pibd'],
            },
            'deref_groups': {
                'signatures_sha256': deref['signatures_sha256'],
                'groups': [{k: v for k, v in item.items() if k != 'indices'}
                           | {'indices_sha256': json_hash(item['indices'])}
                           for item in deref['groups']],
                'skipped': deref['skipped'],
                'source': PATHWAY_SOURCES['deref'],
            },
            'upstream_sources': upstream,
            'source_sha256': source_hashes(),
            'versions': runtime_versions(),
            'device_requested': device,
            'files': {
                'manifest': str(Path(manifest).resolve()),
                'survival_reference': str(Path(survival_reference).resolve()),
                'genes': str(Path(genes_path).resolve()),
                'gmt': str(Path(gmt_path).resolve()),
                'deref_signatures': str(Path(deref_signatures).resolve()),
            },
            'hash_seed_state': {
                'python_hash_seed_env': os.environ.get('PYTHONHASHSEED'),
                'hash_randomization_active': bool(sys.flags.hash_randomization),
                'sampler_depends_on_python_hash': False},
            'fit_boundary': {
                'bin_edges': 'inner_train uncensored times only',
                'rna_scaler': 'inner_train rows only',
                'dimaf_prototypes': 'inner_train patch features only',
                'inner_val': 'model selection only; never fitted',
                'outer_test': 'scored once after the checkpoint is fixed',
            },
        }
    finally:
        close_bags({'train': cohort.train_bags, 'val': cohort.val_bags,
                     'test': cohort.test_bags})


# ------------------------------------------------------------------- models
def full_dense_config():
    """The complete version of the project method: every auxiliary is on."""
    cfg = DensePathwayConfig(hidden=16, common=8, local_dim=8, local_common=4,
                             interaction_strength=.2, match_temperature=.2,
                             epochs=30, patience=31, lr=5e-4, weight_decay=5e-4,
                             seed=3, rna_scale_policy='none')
    require_full_auxiliary(cfg)
    return cfg


def build_model(model_id, cohort, gene_names, pathway, deref, device, cfg):
    """Instantiate one arm with the frozen plan dimensions."""
    path_dim = cohort.train_bags[0].feature_dim
    rna_dim = cohort.train_rna.shape[1]
    if model_id == METHOD_MODEL:
        model = DensePathwaySurvival(path_dim=path_dim, rna_dim=rna_dim,
                                     pathway_indices=[item['indices'] for item in
                                                      pathway['pathways']],
                                     hidden=cfg.hidden, common=cfg.common,
                                     local_dim=cfg.local_dim, local_common=cfg.local_common,
                                     bins=N_BINS, interaction_strength=cfg.interaction_strength,
                                     match_temperature=cfg.match_temperature).to(device)
        return model, {**model.adaptation_metadata(),
                       'arm': model_id,
                       'auxiliary_weights': {**effective_weights(cfg), **dense_weights(cfg, 5)},
                       'auxiliary_config': asdict(cfg),
                       'is_complete_version': True,
                       'ablation': False}
    if model_id == 'pibd_2m':
        from comparison_pibd import PIBD2M
        model = PIBD2M(path_dim=path_dim, rna_dim=rna_dim,
                       omic_indices=[item['indices'] for item in pathway['pathways']],
                       bins=N_BINS, projection_dim=128, sample_num=16,
                       seed=SETTINGS['seed'], num_patches=NUM_PATCHES)
        return model.to(device), model.adaptation_metadata()
    if model_id == 'deref_2m':
        from comparison_deref import DeReF2M
        model = DeReF2M(path_dim=path_dim, rna_dim=rna_dim,
                        omic_indices=[item['indices'] for item in deref['groups']],
                        bins=N_BINS, seed=SETTINGS['seed'])
        return model.to(device), model.adaptation_metadata()
    if model_id == 'dimaf_2m':
        from comparison_dimaf import (DIMAF2M, DIMAF_PROTOTYPE_PATCHES_PER_PROTO,
                                      fit_prototypes, sample_prototype_rows)
        model = DIMAF2M(path_dim=path_dim, rna_dim=rna_dim,
                        omic_indices=[item['indices'] for item in pathway['pathways']],
                        bins=N_BINS, n_proto=16, seed=SETTINGS['seed'])
        # The prototypes are clustered on the inner_train patch features only.
        sample = sample_prototype_rows(cohort.train_bags, n_proto=16,
                                       n_patches_per_proto=DIMAF_PROTOTYPE_PATCHES_PER_PROTO,
                                       feature_dim=path_dim, seed=SETTINGS['seed'])
        prototypes = fit_prototypes(sample, n_proto=16, n_iter=50,
                                     feature_dim=path_dim, seed=SETTINGS['seed'])
        del sample
        model.attach_prototypes(prototypes)
        return model.to(device), model.adaptation_metadata()
    if model_id == 'camr_2m':
        from comparison_camr import CAMR2M
        model = CAMR2M(path_dim, rna_dim, bins=N_BINS)
        return model.to(device), model.adaptation_metadata()
    raise ValueError(f'Unknown model {model_id}')


def materialize_bag(bag, num_patches=NUM_PATCHES, chunk_size=NUM_PATCHES):
    arrays = [bag.read_block(block, ('features_reference',))[0]
              for block in bag.blocks(chunk_size)]
    patches = torch.cat(arrays) if arrays else torch.zeros((0, bag.feature_dim))
    if patches.shape[0] != num_patches:
        raise ValueError(f'Expected a {num_patches}-row patch budget, got {patches.shape[0]}')
    return patches


def forward_arm(model_id, model, bags, rna, indices, device, labels=None, censorship=None):
    """One forward pass in the uniform arm interface."""
    if model_id == METHOD_MODEL:
        output = pathway_stream_forward(model, [bags[i] for i in indices], rna.to(device),
                                        chunk_size=SETTINGS['patch_chunk_size'],
                                        view_source='feature_noise', checkpoint_chunks=True)
        return {'logits': output['log_rates']}
    patches = [materialize_bag(bags[i]) for i in indices]
    if model_id == 'pibd_2m':
        return model(patches, rna, labels, censorship)
    return model(patches, rna)


def evaluate_arm(model_id, model, cohort, device, bags, rna, split):
    """Score one partition of a three-way cohort with the shared metric call."""
    if hasattr(model, 'eval'):
        model.eval()
    logits = []
    with torch.no_grad():
        for index in range(len(bags)):
            output = forward_arm(model_id, model, bags, rna[index:index+1], [index], device)
            logits.append(output['logits'].detach().cpu())
    logits = torch.cat(logits)
    survival = discrete_survival(logits).numpy()
    metrics = evaluate_outer_test(cohort, survival, split)
    times = cohort.val_time if split == 'val' else cohort.test_time
    events = cohort.val_event if split == 'val' else cohort.test_event
    metrics['finite_edge_audit'] = audit_parity_metrics(
        cohort.train_time, cohort.train_event, times, events, survival, cohort.bin_edges)
    return metrics, survival, logits


# ------------------------------------------------------------------ training
def run_model(plan_path, plan_sha256, model_id, out, device='cuda', smoke=False,
              epochs=None):
    """Train one arm of one fold and write its report."""
    if model_id not in MODELS:
        raise ValueError('Unknown model; no implicit substitute')
    destination = Path(out)
    if destination.exists():
        raise FileExistsError(destination)
    if digest(plan_path) != plan_sha256:
        raise ValueError('Plan SHA mismatch')
    plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
    rebuilt = make_plan(plan['fold'], plan['files']['manifest'],
                        plan['files']['survival_reference'], plan['files']['genes'],
                        plan['files']['gmt'], plan['files']['deref_signatures'],
                        plan.get('device_requested', 'cuda'))
    if rebuilt != plan:
        raise ValueError('Plan no longer matches the inputs, code, protocol or runtime')

    cohort = load_outer_test_fold(plan['files']['manifest'],
                                  plan['files']['survival_reference'], plan['fold'])
    started = time.perf_counter()
    try:
        destination.mkdir(parents=True, exist_ok=False)
        torch_device = torch.device(device)
        if torch_device.type == 'cuda':
            torch.zeros(1, device=torch_device)
            torch.cuda.synchronize(torch_device)
        torch.manual_seed(SETTINGS['seed'])
        # Strict determinism: warn_only=True would keep the non deterministic
        # Flash Attention backward kernel and make the outer test score depend
        # on the thread schedule. See MIIB_ATTENTION_NONDETERMINISM_20261201.md.
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        runtime = {'device': str(torch_device),
                   'cuda_name': torch.cuda.get_device_name(torch_device)
                   if torch_device.type == 'cuda' else None,
                   'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                   'deterministic_algorithms': 'strict', 'tf32': False}

        gene_names = load_gene_names(plan['files']['genes'], cohort.train_rna.shape[1])
        pathway = read_pathway_mapping(plan['files']['genes'], plan['files']['gmt'],
                                       cohort.train_rna.shape[1])
        deref = load_deref_groups(plan['files']['deref_signatures'], gene_names)
        cfg = full_dense_config()
        model, metadata = build_model(model_id, cohort, gene_names, pathway, deref,
                                      torch_device, cfg)

        count_epochs = 1 if smoke else int(epochs or SETTINGS['epochs'])
        history, best_metrics, best_survival, best_epoch = [], None, None, None
        best_state = None
        labels = torch.from_numpy(cohort.train_labels)
        events = torch.from_numpy(cohort.train_event)
        scaler = fit_rna_scaler(cohort.train_rna, SETTINGS['rna_scale_policy'])
        normalized = {'train': transform_rna(cohort.train_rna, scaler),
                      'val': transform_rna(cohort.val_rna, scaler),
                      'test': transform_rna(cohort.test_rna, scaler)}
        train_bags = [BudgetedPatientBag(b, NUM_PATCHES, 'train', SETTINGS['seed'])
                      for b in cohort.train_bags]
        val_bags = [BudgetedPatientBag(b, NUM_PATCHES, 'eval', SETTINGS['seed'])
                    for b in cohort.val_bags]
        test_bags = [BudgetedPatientBag(b, NUM_PATCHES, 'eval', SETTINGS['seed'])
                     for b in cohort.test_bags]

        minimum = validate_config(cfg, 'feature_noise', SETTINGS['patient_batch_size'],
                                  SETTINGS['patch_chunk_size']) if model_id == METHOD_MODEL else 1
        main_parameters = (list(model.main_parameters())
                           if hasattr(model, 'main_parameters') else list(model.parameters()))
        discriminator_parameters = (list(model.discriminator_parameters())
                                    if hasattr(model, 'discriminator_parameters') else [])
        optimizer = torch.optim.AdamW(main_parameters, lr=SETTINGS['lr'],
                                      weight_decay=SETTINGS['weight_decay'])
        discriminator_optimizer = (torch.optim.AdamW(discriminator_parameters,
                                                      lr=SETTINGS['lr'],
                                                      weight_decay=SETTINGS['weight_decay'])
                                   if discriminator_parameters else None)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=count_epochs)
        generator = torch.Generator().manual_seed(SETTINGS['seed'])
        sample_hash = hashlib.sha256()
        schedule_hash = hashlib.sha256()
        total_optimizer_steps = total_discriminator_steps = 0
        for epoch in range(1, count_epochs+1):
            model.train()
            for bag in train_bags:
                bag.resample(3000+epoch)
                sample_hash.update(json_hash(bag._rows).encode())
            order = torch.randperm(len(train_bags), generator=generator)
            batches = patient_batches(order, SETTINGS['patient_batch_size'], minimum) \
                if model_id == METHOD_MODEL else list(order.split(SETTINGS['patient_batch_size']))
            schedule_hash.update(json_hash([epoch, [b.tolist() for b in batches]]).encode())
            losses, n = {}, 0
            epoch_optimizer_steps = epoch_discriminator_steps = 0
            for number, selected in enumerate(batches):
                indices = selected.tolist()
                rna_batch = normalized['train'][selected].to(torch_device)
                label_batch = labels[selected].to(torch_device)
                censor_batch = (1-events[selected]).to(torch_device)
                if model_id == METHOD_MODEL:
                    batch = {'bags': [train_bags[i] for i in indices],
                             'rna': rna_batch,
                             'time': torch.as_tensor(cohort.train_time[indices],
                                                     dtype=torch.float32, device=torch_device),
                             'event': torch.as_tensor(cohort.train_event[indices],
                                                     dtype=torch.float32, device=torch_device),
                             'rna_mask': scaler['rna_mask'],
                             'label': label_batch,
                             'censorship': censor_batch}

                    def likelihood(logits, current):
                        return discrete_nll(logits, current['label'], current['censorship'],
                                            alpha=ALPHA_SURV)

                    loss, stats, components = dense_pathway_objective(
                        model, batch, cfg, SETTINGS['patch_chunk_size'],
                        3_000_000+epoch*1000+number, epoch,
                        survival_loss=likelihood, return_components=True)
                    required = set(effective_weights(cfg)) | set(DENSE_LOSS_NAMES)
                    if stats['common_skipped'] or not required.issubset(components):
                        raise FloatingPointError(
                            'Full-model auxiliary missing/skipped; refuse silent disabling')
                else:
                    output = forward_arm(model_id, model, train_bags, rna_batch, indices,
                                         torch_device, label_batch, censor_batch)
                    survival_loss = discrete_nll(output['logits'].double(), label_batch,
                                                 censor_batch.double(), alpha=ALPHA_SURV)
                    loss = survival_loss
                    components = {'survival': survival_loss}
                    if discriminator_optimizer is not None:
                        discriminator_optimizer.zero_grad(set_to_none=True)
                        discriminator_loss = model.discriminator_loss(output)
                        if not torch.isfinite(discriminator_loss):
                            raise FloatingPointError('Nonfinite discriminator objective')
                        discriminator_loss.backward()
                        if any(p.grad is not None and not torch.isfinite(p.grad).all()
                               for p in discriminator_parameters):
                            raise FloatingPointError('Nonfinite discriminator gradient')
                        discriminator_optimizer.step()
                        discriminator_optimizer.zero_grad(set_to_none=True)
                        epoch_discriminator_steps += 1
                        components['discriminator'] = discriminator_loss
                    auxiliary = model.auxiliary_losses(output) if hasattr(model, 'auxiliary_losses') else {}
                    for name, value in auxiliary.items():
                        weight = getattr(model, 'auxiliary_weights', {}).get(name, 1.0)
                        loss = loss + weight*value
                        components[name] = value
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training objective')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all()
                       for p in main_parameters):
                    raise FloatingPointError('Nonfinite parameter gradient')
                optimizer.step()
                epoch_optimizer_steps += 1
                for name, value in components.items():
                    losses[name] = losses.get(name, 0.)+len(indices)*float(
                        value.detach() if torch.is_tensor(value) else value)
                n += len(indices)
            total_optimizer_steps += epoch_optimizer_steps
            total_discriminator_steps += epoch_discriminator_steps
            scheduler.step()
            metrics, survival, _ = evaluate_arm(model_id, model, cohort, torch_device,
                                                 val_bags, normalized['val'], 'val')
            history.append({'epoch': epoch,
                            'train_terms': {k: v/n for k, v in losses.items()},
                            'patient_batches': [len(x) for x in batches],
                            'patient_order_sha256': json_hash(order.tolist()),
                            'optimizer_steps': epoch_optimizer_steps,
                            'discriminator_optimizer_steps': epoch_discriminator_steps,
                            'learning_rate_after_step': scheduler.get_last_lr()[0],
                            'validation': metrics})
            print(json.dumps({'fold': plan['fold'], 'model': model_id, 'epoch': epoch,
                              'inner_val_c_index': metrics['c_index'],
                              'ibs': metrics['ibs'], 'iauc': metrics['iauc']},
                             allow_nan=False), flush=True)
            if best_metrics is None or metrics['c_index'] > best_metrics['c_index']:
                best_metrics, best_survival, best_epoch = metrics, survival.copy(), epoch
                best_state = {name: value.detach().cpu().clone()
                              for name, value in model.state_dict().items()
                              if isinstance(value, torch.Tensor)}
            last_metrics, last_survival = metrics, survival

        # The outer test partition is scored once per checkpoint, after the
        # checkpoint is already fixed.  The test rows never influenced the
        # bins, the RNA scaler, the prototypes, the training or the selection.
        # The checkpoint is restored from the saved state before the scoring,
        # so the "best" number comes from the selected epoch and the "last"
        # number from the final epoch, not from whatever the model held.
        current = {name: value.detach().cpu().clone()
                   for name, value in model.state_dict().items()
                   if isinstance(value, torch.Tensor)}
        model.load_state_dict(best_state)
        test_best_metrics, test_best_survival, _ = evaluate_arm(
            model_id, model, cohort, torch_device, test_bags, normalized['test'], 'test')
        model.load_state_dict(current)
        last_test_metrics, last_test_survival, _ = evaluate_arm(
            model_id, model, cohort, torch_device, test_bags, normalized['test'], 'test')
        del current

        result = {
            'protocol': PROTOCOL,
            'fold': plan['fold'], 'model_id': model_id, 'metadata': metadata,
            'plan_sha256': plan_sha256, 'settings': plan['settings'],
            'bin_edges': plan['inputs']['bin_edges'],
            'loss_version': DISCRETE_NLL_VERSION,
            'patients': plan['inputs']['patients'], 'events': plan['inputs']['events'],
            'source_sha256': plan['source_sha256'],
            'upstream_sources': plan['upstream_sources'],
            'epochs_completed': count_epochs, 'smoke_only': smoke,
            'test_evaluated': True, 'outer_test_used': True,
            'outer_test_scored_once': True,
            'best_epoch': best_epoch, 'last_epoch': count_epochs,
            'best_inner_val': best_metrics, 'last_inner_val': last_metrics,
            'outer_test_best': test_best_metrics,
            'outer_test_last': last_test_metrics,
            'history': history,
            'parameters': sum(p.numel() for p in model.parameters())
                         if hasattr(model, 'parameters') else None,
            'runtime': runtime,
            'training_sampling_sha256': sample_hash.hexdigest(),
            'training_schedule_sha256': schedule_hash.hexdigest(),
            'optimizer_steps': total_optimizer_steps,
            'discriminator_optimizer_steps': total_discriminator_steps,
            'wall_seconds': time.perf_counter()-started,
            'limits': [
                'The outer test partition is scored once, after the checkpoint is '
                'fixed on the inner validation partition. It is never fitted and '
                'never used for selection.',
                'The outer test partition holds 76 patients and 26 events, so the '
                'confidence interval of every number is wide; no significance '
                'test is performed and no superiority is claimed.',
                'Adapted comparator arms are not reproductions of their original '
                'papers.',
                'The shared/unique structure does not imply prognostic value.'],
        }
        write_new(destination/'report.json', result)
        _save_predictions(destination/'inner_val_predictions_best.csv',
                          cohort.val_ids, best_survival)
        _save_predictions(destination/'inner_val_predictions_last.csv',
                          cohort.val_ids, last_survival)
        _save_predictions(destination/'outer_test_predictions_best.csv',
                          cohort.test_ids, test_best_survival)
        _save_predictions(destination/'outer_test_predictions_last.csv',
                          cohort.test_ids, last_test_survival)
        return result
    finally:
        close_bags({'train': cohort.train_bags, 'val': cohort.val_bags,
                    'test': cohort.test_bags})


def _save_predictions(path, ids, survival):
    with Path(path).open('x', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['patient_id', 'risk']+[f'survival_bin_{k}' for k in range(N_BINS)])
        writer.writerows([p, float(r), *map(float, s)]
                          for p, r, s in zip(ids, dct_risk(survival), survival))


# ------------------------------------------------------------------- summary
def summarize(run_dirs, out, required_epochs=30):
    """Aggregate the arm reports into one outer-test table."""
    records = [json.loads((Path(directory)/'report.json').read_text(encoding='utf-8'))
               for directory in run_dirs]
    if not records:
        raise ValueError('No run reports to summarize')
    if len({record['plan_sha256'] for record in records}) != 1:
        raise ValueError('Every arm must use exactly the same input/protocol plan')
    for record in records:
        if record.get('smoke_only'):
            raise ValueError('Refuse a smoke run in a comparison summary')
        if not record.get('outer_test_used') or not record.get('outer_test_scored_once'):
            raise ValueError('Refuse an arm that did not score the outer test partition once')
        if record.get('epochs_completed') != required_epochs:
            raise ValueError(f'Every arm must have completed {required_epochs} epochs')
        if record.get('protocol') != PROTOCOL:
            raise ValueError('Refuse an arm under another protocol')
        if record.get('loss_version') != DISCRETE_NLL_VERSION:
            raise ValueError('Refuse an arm under another likelihood version')
    if len({record['model_id'] for record in records}) != len(records):
        raise ValueError('Duplicate arm in the summary')
    if len({record['training_schedule_sha256'] for record in records}) != 1:
        raise ValueError('The arms did not share the epoch/batch schedule')
    if len({record['optimizer_steps'] for record in records}) != 1:
        raise ValueError('The arms did not share the optimizer step count')
    if len({json_hash(record.get('runtime')) for record in records}) != 1:
        raise ValueError('The arms did not share the runtime')

    rows = []
    for record in records:
        for selection in ('best', 'last'):
            outer = record.get(f'outer_test_{selection}') or {}
            inner = record.get(f'best_inner_val' if selection == 'best' else 'last_inner_val') or {}
            rows.append({
                'model': record['model_id'],
                'group': 'project' if record['model_id'] == METHOD_MODEL else 'upstream',
                'selection': selection,
                'epoch': record['best_epoch'] if selection == 'best' else record['last_epoch'],
                'outer_test_Harrell_C': outer.get('c_index'),
                'outer_test_IPCW_C': outer.get('c_index_ipcw'),
                'outer_test_NLL': outer.get('validation_nll'),
                'outer_test_Brier': outer.get('brier'),
                'outer_test_IBS': outer.get('ibs'),
                'outer_test_AUC': outer.get('iauc'),
                'outer_test_metric_times': outer.get('metric_times'),
                'outer_test_errors': outer.get('errors'),
                'inner_val_Harrell_C': inner.get('c_index'),
                'selection_penalty_outer_minus_val': (
                    None if outer.get('c_index') is None or inner.get('c_index') is None
                    else float(outer['c_index'])-float(inner['c_index'])),
                'finite_edge_audit': outer.get('finite_edge_audit'),
                'training_loss_version': record.get('loss_version'),
            })
    rankings = {}
    for selection in ('best', 'last'):
        subset = [row for row in rows if row['selection'] == selection
                  and row['outer_test_Harrell_C'] is not None]
        rankings[selection] = [row['model'] for row in
                                sorted(subset, key=lambda r: -float(r['outer_test_Harrell_C']))]
    result = {
        'protocol': PROTOCOL,
        'plan_sha256': records[0]['plan_sha256'],
        'rows': rows,
        'outer_test_rankings': rankings,
        'method_model': METHOD_MODEL,
        'method_present': any(record['model_id'] == METHOD_MODEL for record in records),
        'metric_directions': {'outer_test_Harrell_C': 'higher', 'outer_test_IPCW_C': 'higher',
                              'outer_test_AUC': 'higher', 'outer_test_NLL': 'lower',
                              'outer_test_Brier': 'lower', 'outer_test_IBS': 'lower'},
        'protocol_note': (
            'The checkpoint is selected on the inner validation partition (60 '
            'patients) and the held-out outer test partition (76 patients) is '
            'scored exactly once with the checkpoint already fixed. The '
            'outer-test number therefore carries no selection bias of the kind '
            'the legacy validation maximum carries.'),
        'limits': [
            'One fold, one seed; no significance test and no claim of superiority.',
            'The outer test partition holds 76 patients and 26 events, so every '
            'interval is wide.',
            'Adapted comparator arms are not reproductions of their original papers.'],
    }
    write_new(out, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('plan')
    p.add_argument('--fold', type=int, required=True, choices=FOLDS)
    p.add_argument('--manifest', required=True)
    p.add_argument('--survival-reference', required=True)
    p.add_argument('--genes', required=True)
    p.add_argument('--gmt', required=True)
    p.add_argument('--deref-signatures', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', required=True)
    p = sub.add_parser('run')
    p.add_argument('--plan', required=True)
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--model', required=True, choices=MODELS)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--smoke', action='store_true')
    p = sub.add_parser('summary')
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--required-epochs', type=int, default=30)
    args = parser.parse_args()
    if Path(args.out).exists():
        raise FileExistsError(args.out)
    if args.action == 'plan':
        write_new(args.out, make_plan(args.fold, args.manifest, args.survival_reference,
                                      args.genes, args.gmt, args.deref_signatures,
                                      args.device))
    elif args.action == 'run':
        run_model(args.plan, args.plan_sha256, args.model, args.out, args.device,
                  args.smoke, args.epochs)
    else:
        summarize(args.runs, args.out, args.required_epochs)
    print(json.dumps({'action': args.action, 'out': args.out}), flush=True)


if __name__ == '__main__':
    main()
