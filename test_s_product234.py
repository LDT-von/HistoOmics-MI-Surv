"""CPU-only synthetic checks of the S-only update. No server inputs."""
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
import pytest
import torch
from scripts import s_product234 as s

n = s.n


def init():
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(13)


def test_kernel_target_and_gradient_support():
    init()
    std, mean, rna = torch.randn(3,16,32)
    cls = [torch.randn(16,128,requires_grad=True) for _ in range(2)]
    y, mix, norm = s.target(std,mean,rna)
    torch.testing.assert_close(y,y.T)
    assert y.diag().abs().max() == 0. and y.sum(1).abs().max() < 1e-6
    assert norm > 0 and not y.requires_grad
    torch.testing.assert_close(y.norm(),torch.tensor(1.))
    out = s.s_loss(cls,std,mean,rna)
    ix = torch.randperm(16)
    torch.testing.assert_close(out,s.s_loss([c[ix] for c in cls[::-1]],std[ix],mean[ix],rna[ix]))
    grads = torch.autograd.grad(out,cls)
    for g in grads:
        assert g[:,:96].abs().max() == 0 and g[:,96:].norm() > 0
    u = [torch.randn_like(c) for c in cls]
    def f(h):
        return s.s_loss([c.detach()+h*d for c,d in zip(cls,u)],std,mean,rna)
    assert abs(float((f(.001)-f(-.001))/.002-sum((d*g).sum() for d,g in zip(u,grads)))) < .0002
    old_a,old_b = n.geometry(cls,std,mean,rna)
    new_a,new_b = s.geometry(cls,std,mean,rna)
    assert torch.equal(old_a,new_a)
    torch.testing.assert_close(n.o.WEIGHT*(new_b-old_b),s.S_WEIGHT*out)
    with pytest.raises(ValueError):
        s.s_loss(cls[:1],std,mean,rna)


def test_direction_on_full_paired_graph():
    init()
    model = n.m.base.FlexibleMIIB(16,27,8).train()
    clean = torch.randn(16,27)
    patches = torch.randn(2,16,5,16)
    path = n.v.RegionBatch(*([p[None] for p in arr] for arr in patches))
    views,cls = zip(*(model.ssl_view(path,clean,.2,return_cls=True) for _ in range(2)))
    assert path.calls == 2
    cfg = n.v.miib.MIIB_SETTINGS
    stats = torch.std_mean(patches[0],dim=1,unbiased=False)
    before = n.v.miib.miib_loss(views,cfg) + n.v.miib.cls_geometry_loss(cls,path,clean) + n.o.WEIGHT*n.o.extra_loss(cls,path,clean)
    a,b = s.geometry(cls,*stats,clean)
    after = n.paired_loss(views,cfg)[0]+a+n.o.WEIGHT*b
    extra = s.S_WEIGHT*s.s_loss(cls,*stats,clean)
    torch.testing.assert_close(after,before+extra)
    def grads(loss):
        return torch.autograd.grad(loss,list(model.parameters()),allow_unused=True,retain_graph=True)
    old,change,new = grads(before),grads(extra),grads(after)
    for (name,_),x,y,z in zip(model.named_parameters(),old,change,new):
        if name.startswith(("fusion.","project.")):
            assert y is None or y.abs().max() == 0.
        torch.testing.assert_close(z,x if y is None else x+y,atol=3.e-6,rtol=5.e-5)


def test_fixed_training(tmp_path):
    init()
    device = torch.device("cpu")
    bags = [[n.m.base.RealBag(torch.randn(5,8)) for _ in range(304)] for _ in range(2)]
    model,ssl = s.fixed_train(*bags,torch.randn(304,13),device,tmp_path,20)
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    assert n.geometry is s.ORIGINAL
    assert ssl["steps"] == 380 and ssl["s_monitor"]["selected"]["epoch"] == 20
    rows = json.loads((tmp_path/"s_monitor.json").read_text())
    assert len(rows) == 20 and all(r["target_norm"] > 0 for r in rows)
    assert all(abs(r["s_loss"]+r["s_align"]-1) < 1.e-6 for r in rows)


def test_locked_paired_replay_and_report(tmp_path):
    rng = np.random.default_rng(13)
    t,e = rng.integers(1,30,76).astype(float),rng.integers(0,2,76)
    edges = np.array([0,8,16,24,32])
    z = rng.normal(size=(76,4))
    y = n.m.base.discretize_labels(t,edges)
    fixed = n.v.metrics(z,t,e,y)[0]
    prior = dict(scores=dict(four=fixed))
    with pytest.raises(RuntimeError,match="reproduce"):
        s.paired(z,z+1.,(t,e),edges,prior,2,tmp_path)
    rows = []
    for fold in (2,3,4):
        folder = tmp_path/f"fold{fold}"
        folder.mkdir()
        values = s.paired(z,z,(t,e),edges,prior,fold,folder)
        assert values["paired_ci95"] == {"c":[0.,0.],"nll":[0.,0.]}
        row = dict(fold=fold,**values,ssl=dict(epochs=20,selected_epoch=20,steps=380,s_monitor={}),
                   selected=dict(factor=1,alpha=2),s_weight=s.S_WEIGHT,seconds=42.)
        n.m.base.publish(folder/"report.json",row)
        rows.append(row)
    n.m.base.publish(tmp_path/"summary.json",dict(folds=rows,macro=prior["scores"],gap=.68-fixed["c"],seconds=126))
    s.summarize(tmp_path)
    assert json.loads((tmp_path/"brief.json").read_text())["macro_delta"] == dict(c=0.,nll=0.)


def test_archive_gate(tmp_path):
    # Evaluate only pure supervisor function definitions, no shell, GPU, signal handling or subprocess.
    code = Path(__file__).with_name("s_product234.sh").read_text()
    source = code[code.index("def estimate("):code.index("def main(log):")]
    scope = dict(json=json,math=__import__("math"))
    exec(source,scope)
    rows = [dict(fold=i,seconds=100.,ssl=dict(epochs=50)) for i in (2,3,4)]
    n.m.base.publish(tmp_path/"summary.json",dict(folds=rows))
    assert scope["estimate"](tmp_path) == pytest.approx(870.)
    rows[2]["ssl"]["epochs"] = 0
    n.m.base.publish(tmp_path/"summary.json",dict(folds=rows))
    with pytest.raises(RuntimeError):
        scope["estimate"](tmp_path)
