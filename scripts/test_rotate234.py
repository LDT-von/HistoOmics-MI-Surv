"""Synthetic, CPU only. Never read a real cohort or request a CUDA context."""
import json
import shutil

import numpy as np
import pytest
import torch

from scripts import rotate234 as rot
import test_server_pairing as synthetic

n = rot.n
one_cpu_thread = synthetic.one_cpu_thread
cohort_files = synthetic.cohort_files


class Source:
    feature_dim = 2

    def __init__(self, patient, count):
        self.n_patches = count
        self.x = torch.stack((torch.full((count,), patient), torch.arange(count)), dim=1).float()

    def read_rows(self, ids):
        assert all(a < b for a, b in zip(ids, ids[1:]))
        return self.x[ids]


def inputs(counts):
    base = n.m.base
    sources = [Source(i,k) for i,k in enumerate(counts)]
    selected = [base.selection(src) for src in sources]
    primary = [base.RealBag(src.x[ids[0]]) for src,ids in zip(sources, selected)]
    alt = [base.RealBag(src.x[ids[len(ids)//2]]) for src,ids in zip(sources, selected)]
    cache = n.Resident(primary, alt, torch.zeros(len(sources),2), torch.device("cpu"))
    return rot.Rotation(sources), cache, primary, alt, selected


def test_interleaving_includes_each_real_bag_once_without_rng():
    counts = [12, 256, 511, 512, 768, 879, 1024, 1651, 4096, 9300] + [4095]*6
    rotation, cache, primary, alt, selected = inputs(counts)
    before = torch.get_rng_state()
    rotation.prepare(cache, primary, alt)
    for i, ids in enumerate(selected):
        assert torch.equal(rotation.views(1)[i], cache.bags[1][i])
        assert torch.equal(cache.bags[0][i][0], primary[i].x)
        period = max(1, len(ids)-1)
        assert torch.equal(rotation.views(1)[i], rotation.views(period+1)[i])
        rows = torch.cat([rotation.views(e)[i][0] for e in range(1, period+1)])
        assert torch.all(rows[:,0] == i)
        np.testing.assert_array_equal(np.sort(rows[:,1].numpy()), np.sort(ids[min(1,len(ids)-1):].ravel()))
    assert torch.equal(before, torch.get_rng_state())
    assert rotation.coverage(1)["extra_rows"] == 0
    s = rotation.coverage(20)
    assert s["available_rows"] == sum(counts)
    assert s["selected_rows"] == sum(a.size for a in selected)
    assert s["rotating_patients"] == 12
    assert s["fixed_rows"] == sum(a[:2].size for a in selected)


def test_reject_swapped_source_or_no_new_coverage():
    rotation, cache, primary, alt, _ = inputs([800]*16)
    alt[1], alt[0] = alt[0], alt[1]
    with pytest.raises(ValueError, match="mismatch"):
        rotation.prepare(cache, primary, alt)
    rotation, cache, primary, alt, _ = inputs([600]*16)
    with pytest.raises(ValueError, match="No training patient"):
        rotation.prepare(cache, primary, alt)


def test_fixed16_input_is_optional_and_never_accepts_rotation(tmp_path, monkeypatch):
    monkeypatch.delenv("NOON_FIXED_DIR", raising=False)
    assert rot.fixed_reference(2) is None
    monkeypatch.setenv("NOON_FIXED_DIR", str(tmp_path))
    record = dict(train=304, val=76, offdiag_weight=.25, references=dict(r100=dict(c=n.EXPECTED[2])),
                  ssl=dict(batch=16, steps=1900, epochs=100, selected_epoch=100, stop="max_epochs"))
    monkeypatch.setattr(n.o.c,"reference",lambda root, fold: (record, {}))
    path = tmp_path/"fold2"/"encoder_best.pt"
    path.parent.mkdir()
    path.touch()
    assert rot.fixed_reference(2)[2] == path
    record["view_policy"] = "fixed_primary_rotate_secondary_v1"
    with pytest.raises(ValueError, match="fixed-16"):
        rot.fixed_reference(2)


def test_real_rotation_pipeline_with_synthetic_inputs(cohort_files, tmp_path, monkeypatch):
    manifest, reference, report = cohort_files
    root = tmp_path/"synthetic"
    shutil.copytree(manifest.parent, root)
    manifest, reference = root/manifest.name, root/reference.name
    # One training and one validation patient can supply many bags. Only the former may rotate.
    gen = torch.Generator().manual_seed(13)
    for i in (0, 16):
        torch.save(torch.randn(4103,16,generator=gen), root/f"TCGA-{i%3:02d}-{i:04d}.pt")
    base = n.m.base
    co = base.load_stream_manifest(manifest, "single_view", include_test=False)
    try:
        hashes = dict(report["input_sha256"], cohort_input=base.stream_cohort_fingerprint(co, "single_view"))
    finally:
        base.close(co)
    task = ("blca", 2, manifest, reference, dict(report, input_sha256=hashes))
    old = dict(scores=dict(four=dict(c=.57,nll=.85)), ssl=dict(selected_epoch=100,stop="max_epochs"))
    monkeypatch.setattr(n.v, "OUT", root/"frozen")
    saved = n.v.OUT/"fold2"
    saved.mkdir(parents=True)
    torch.manual_seed(13)
    kwargs = dict(width=16,rna_dim=23,heads=8)
    model = base.FlexibleMIIB(**kwargs)
    checkpoint = saved/"encoder_best.pt"
    torch.save(dict(model_kwargs=kwargs, model_state=model.state_dict(), epoch=100), checkpoint)
    def fit(features, ref, edges, folder, fold, old):
        _, head = n.o.fit_new(features, ref["train"], edges, folder)
        t,e = ref["val"]
        z = n.r.logits(features[-len(t):].astype(float),head)
        score = n.v.metrics(z,t,e,base.discretize_labels(t,edges))[0]
        return dict(scores=dict(four=score), references=dict(v2=old["scores"]["four"]))
    monkeypatch.setattr(n.m, "evaluate", fit)
    cpu = torch.device("cpu")
    prior = n.m.replay(task, saved, cpu, old)
    with np.load(saved/"four.npz") as params:
        head = dict(params)
    monkeypatch.setattr(n, "reference", lambda f: (prior,head,checkpoint))
    monkeypatch.setattr(rot, "fixed_reference", lambda f: (dict(prior, fold=f),head,checkpoint))
    monkeypatch.setattr(n, "LIMIT", 20)
    fixed = n.Resident.fixed
    secondary = []
    def verify(self, model):
        if not secondary:
            secondary.extend(self.bags[1])
        assert all(a is b for a,b in zip(self.bags[1],secondary))
        return fixed(self,model)
    monkeypatch.setattr(n.Resident, "fixed", verify)
    dest = tmp_path/"fold2"
    dest.mkdir()
    result = rot.replay(task,dest,cpu,old)
    assert result["references"]["r100"] == prior["scores"]["four"]
    assert result["changes"]["fixed16"] == result["changes"]["r100"]
    assert result["paired_vs_fixed16_ci95"] == result["paired_vs_r100_ci95"]
    assert result["ssl"]["steps"] == 20
    assert result["ssl"]["coverage"]["rotating_patients"] == 1
    assert result["ssl"]["coverage"]["extra_rows"] == 14*256
    assert list(result["scores"]) == ["four"]
    assert len(json.loads((dest/"four_cv.json").read_text())) == 4
    assert np.load(dest/"paired_delta.npy").shape == (2000,)
