"""CPU synthetic verification of the isolated S objective, replay, and launch guards."""
import datetime as dt
import json
import math
from unittest.mock import patch

import numpy as np
import pytest
import torch

from scripts import s_residual234 as s
from scripts import s_residual_guard as guard
from scripts import s_residual_loss as loss

n,m,v = s.n,s.m,s.v
cpu = torch.device("cpu")


@pytest.fixture(autouse=True)
def setup():
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(13)


def test_known_answer_and_spectral_floor():
    x = torch.tensor([1.,1.,-1.,-1.],dtype=torch.float64).repeat(8)[:,None]
    y = torch.tensor([1.,-1.,1.,-1.],dtype=torch.float64).repeat(8)[:,None]
    kernel = loss.TrainingKernels(x,y)
    w = kernel.window(torch.arange(32),cpu)
    def score(t):
        return float(loss.smooth_loss(t,t,w)[0])
    assert score(x*y)<score(torch.zeros_like(x))<min(score(x),score(y))
    assert w.dimension>28.
    # When the anchors approach identity, do not annihilate all centered directions.
    eye = torch.eye(32)
    null = loss.TrainingKernels(eye,eye).window(torch.arange(32),cpu)
    assert null.dimension==pytest.approx(15.5,abs=1.e-8)
    assert null.spectral_spread<1.e-10
    with pytest.raises(ValueError):
        kernel.window(torch.tensor([1,1,2,3]),cpu)
    with pytest.raises(ValueError):
        loss.TrainingKernels(torch.ones_like(x),y)


def test_smooth_gradients_and_width():
    x,y = [torch.randn(32,d,dtype=torch.float64,requires_grad=True) for d in (11,43)]
    ks = loss.TrainingKernels(x,y)
    ids = torch.arange(32)
    w = ks.window(ids,cpu)
    assert not w.residual.requires_grad
    torch.testing.assert_close(w.residual,w.residual.T)
    a,b = [(torch.randn(32,8,dtype=torch.float64)*.15).requires_grad_() for _ in range(2)]
    value,stats = loss.smooth_loss(a,b,w)
    assert torch.autograd.gradcheck(lambda u,t:loss.smooth_loss(u,t,w)[0],(a,b),fast_mode=True)
    gx,gy,ga,gb = torch.autograd.grad(value,(x,y,a,b),allow_unused=True)
    assert gx is gy is None
    for grad in (ga,gb):
        assert grad[:16].norm()>0 and grad[16:].norm()>0
    for t in (2,128):
        torch.testing.assert_close(loss.smooth_loss(a.repeat(1,t),b.repeat(1,t),w)[0],value)
    p = torch.randperm(32)
    torch.testing.assert_close(loss.smooth_loss(b[p],a[p],ks.window(p,cpu))[0],value)
    torch.testing.assert_close(stats["s_loss"],sum(stats[k] for k in ("s_nuisance","s_floor","hsic_wsi","hsic_rna")))
    # Independent expression of the residual, including view disagreement exactly once.
    z = [u*math.sqrt(2.) for u in (a,b)]
    shared = w.residual @ ((z[0]+z[1])/2)
    rest = sum((w.h@u-shared).square().sum(1).mean() for u in z)/2
    torch.testing.assert_close(rest,stats["s_additive"]+stats["s_disagreement"])


def cache_fixture():
    bags = [[m.base.RealBag(torch.randn(3+i%2,16)) for i in range(48)] for _ in range(2)]
    cache = loss.ResidualResident(*bags,torch.randn(48,27),cpu)
    model,opt = n.initialize(dict(width=16,rna_dim=27,heads=8),cpu)
    return cache,model,opt


def test_context_identical_to_full_view_and_legacy_gradient():
    cache,model,_ = cache_fixture()
    ix = cache.fixed_order[0]
    path,clean = cache._inputs(ix)
    state = torch.get_rng_state()
    views,cls = zip(*(model.ssl_view(path,clean,.2,return_cls=True) for _ in range(2)))
    after = torch.get_rng_state()
    buf = [b.clone() for b in model.buffers()]
    torch.set_rng_state(state)
    other = loss.context_views(model,*cache._inputs(ix))
    assert torch.equal(torch.get_rng_state(),after)
    assert all(torch.equal(a,b) for a,b in zip(model.buffers(),buf))
    for z,p in zip(cls,other):
        torch.testing.assert_close(z.chunk(4,1)[3],p,rtol=0,atol=0)
    # Validate A and H with independent algebra, including the old S term subtraction.
    original,_ = n.paired_loss(views,v.miib.MIIB_SETTINGS)
    l,r = views
    d = sum(((z[3]*u).sum(1)-.1).relu().mean() for z in views for u in z[:2])/2
    a = ((l[3]*r[2]).sum(1).mean()+(r[3]*l[2]).sum(1).mean())/2
    h = sum(v.miib.entropy_gradient(z[3]) for z in views)/2
    base = loss.shared_terms(views)[0]
    torch.testing.assert_close(original,base+d-a-.01*h)
    params = list(model.parameters())
    g0,g1 = [torch.autograd.grad(z,params,retain_graph=True,allow_unused=True)
             for z in (original,base+d-a-.01*h)]
    for i,j in zip(g0,g1):
        torch.testing.assert_close(i,j,atol=2.e-6,rtol=1.e-5)


def test_batch_order_current_gradients_rng_and_fixed_state():
    cache,model,opt = cache_fixture()
    with pytest.raises(RuntimeError,match="order"):
        cache.batch(model,cache.fixed_order[1])
    # Independent full-forward reference for every window, including the wrap.
    rng = torch.get_rng_state()
    raw = []
    for ix in cache.fixed_order:
        raw.append(loss.context_views(model,*cache._inputs(ix)))
    end = torch.get_rng_state()
    torch.set_rng_state(rng)
    for i,ix in enumerate(cache.fixed_order):
        _,terms = cache.batch(model,ix)
        j = (i+1)%3
        w = cache.kernels.window(torch.cat((ix,cache.fixed_order[j])),cpu)
        expected,_ = loss.smooth_loss(*(torch.cat((x,y)) for x,y in zip(raw[i],raw[j])),w)
        torch.testing.assert_close(terms["s_loss"],expected)
    assert torch.equal(torch.get_rng_state(),end)
    assert cache.probes[0]["groups"]["synergy"]["residual"]>0
    assert cache.probes[0]["groups"]["project"]["residual"]==0
    assert cache.probes[0]["groups"]["fusion"]["residual"]==0
    state = {k:z.clone() for k,z in model.state_dict().items()}
    assert cache.fixed(model)==cache.fixed(model)
    assert torch.equal(torch.get_rng_state(),end)
    assert all(torch.equal(z,state[k]) for k,z in model.state_dict().items())


def test_reference_reproduction_and_macro(tmp_path):
    rng = np.random.default_rng(13)
    t,e = rng.integers(1,32,76).astype(float),rng.integers(0,2,76)
    edges = np.array([-np.inf,8,16,24,np.inf])
    z = rng.normal(size=(len(t),4))
    score = v.metrics(z,t,e,m.base.discretize_labels(t,edges))[0]
    controls = {k:(z,score) for k in s.audit.REFS}
    bad = dict(controls,rotate=(z+.1,score))
    with pytest.raises(RuntimeError,match="reproduce"):
        s.audit.paired(z,bad,(t,e),edges,2,tmp_path)
    rows = []
    for fold in (2,3,4):
        folder = tmp_path/f"fold{fold}"
        folder.mkdir()
        result = s.audit.paired(z,controls,(t,e),edges,fold,folder)
        row = dict(fold=fold,train=304,val=76,seconds=1,training_diagnostics={},
                   selected=dict(factor=1,alpha=.5,mean_c=.5,nll=1.),
                   ssl=dict(steps=380,batch=16,epochs=20,selected_epoch=20,
                            s_monitor=dict(selected=dict(epoch=20))),**result)
        m.base.publish(folder/"report.json",row)
        rows.append(row)
    macro = {k:float(np.mean([score[k]]*3)) for k in ("c","nll")}
    m.base.publish(tmp_path/"summary.json",dict(folds=rows,macro=dict(four=macro),gap=.68-macro["c"],seconds=3.))
    report = s.audit.summarize(tmp_path)
    for values in report["macro_comparisons"].values():
        assert all(a["ci95"]==[0.,0.] and a["delta"]==0. for a in values.values())
    m.base.publish(tmp_path/"fold2"/"report.json",{})
    with pytest.raises(ValueError):
        s.audit.summarize(tmp_path)


def test_guard_no_launch(tmp_path):
    assert guard.HARD==dt.datetime.fromisoformat("2026-12-16T08:00:00+08:00").timestamp()
    with patch.object(guard.time,"time",return_value=guard.HARD-7200):
        sp = guard.Supervisor()
        assert 3586<sp.remaining()<=3588
    with patch.object(guard.time,"time",return_value=guard.HARD-7):
        with patch.object(guard.sp,"Popen",side_effect=AssertionError("late launch")):
            assert sp.run(None)==124
    with patch.object(guard.sp,"check_output",side_effect=["GPU-ab, NVIDIA RTX 5090, 0","123"]):
        with pytest.raises(RuntimeError):
            guard.idle()
    marker = tmp_path/"HistoOmics-s_residual234.abcdefgh"
    marker.mkdir()
    guard.single_use(tmp_path)
    (marker/".started").touch()
    with pytest.raises(RuntimeError,match="duplicate"):
        guard.single_use(tmp_path)
    (tmp_path/"rotate234.log").write_text("final exit=0\n")
    (tmp_path/"rotate234").mkdir()
    rows = [dict(fold=i,seconds=300.,ssl=dict(epochs=100)) for i in [2,3,4]]
    m.base.publish(tmp_path/"rotate234"/"summary.json",dict(folds=rows))
    assert guard.estimate(tmp_path)==1920.


class Source:
    feature_dim = 8
    n_patches = 12

    def __init__(self):
        self.rows = torch.randn(12,8)
        self.checked = False

    def read_rows(self,ids):
        return self.rows[ids]

    def assert_unchanged(self):
        self.checked = True


def test_paired_fold_end_to_end(tmp_path,monkeypatch):
    """Real rotation, paired updates, fixed monitoring, frozen CV and both replay paths on CPU."""
    rng = np.random.default_rng(13)
    sources = [Source() for _ in range(380)]
    clean = torch.randn(380,13)
    def cohort(part):
        rows = sources[part]
        return dict(ids=list(range(len(rows))),bags=rows,rna=clean[part])
    mock = dict(train=cohort(slice(304)),val=cohort(slice(304,None)))
    t = rng.permutation(np.arange(1.,381.))
    e = rng.integers(0,2,len(t))
    ref = dict(train=(t[:304],e[:304]),val=(t[304:],e[304:]))
    edges = m.base.dct_bin_edges(*ref["train"],4)
    counts = dict(train_patients=304,validation_patients=76,validation_events=int(e[304:].sum()),
                  pathology_width=8,endpoint="DSS",bin_edges=list(edges))
    files = dict(cohort_input="synthetic")
    def selected(src):
        return np.arange(12).reshape(3,4)
    def load(_,mode,*,include_test):
        assert not include_test and mode=="single_view"
        return mock
    monkeypatch.setattr(m.base,"identity",lambda *a:files)
    monkeypatch.setattr(m.base,"load_stream_manifest",load)
    monkeypatch.setattr(m.base,"stream_cohort_fingerprint",lambda *a:"synthetic")
    monkeypatch.setattr(m.base,"read_reference",lambda *a:ref)
    monkeypatch.setattr(m.base,"selection",selected)
    monkeypatch.setattr(m.base,"LENGTH",4)  # three disjoint four-token bags per synthetic source
    monkeypatch.setattr(m.base,"close",lambda z:None)
    kwargs = dict(width=8,rna_dim=13,heads=8)
    baseline = m.base.FlexibleMIIB(**kwargs).eval().requires_grad_(False)
    bags = [m.base.RealBag(a.rows[:4]) for a in sources]
    rna = m.base.transform_rna(clean,m.base.fit_rna_scaler(clean[:304],"clamp"))
    head = dict(keys=v.sr.CLS,center=np.zeros(32),scale=np.ones(32),
                coef=rng.normal(size=(32,4))*.05,bias=np.zeros(4))
    x = v.miib.encode_probe_features(baseline,bags[304:],rna[304:],dict(patch_chunk_size=256),cpu)
    score = v.metrics(n.r.logits(x.numpy().astype(float),head),*ref["val"],
                      m.base.discretize_labels(t[304:],edges))[0]
    old = dict(scores=dict(four=score))
    path = tmp_path/"reference.pt"
    torch.save(dict(model_kwargs=kwargs,epoch=20,model_state=baseline.state_dict()),path)
    prior = dict(ssl=dict(selected_epoch=20),fold=2,references=dict(v2=score),**old)
    monkeypatch.setattr(s,"references",lambda fold:dict.fromkeys(s.audit.REFS,(prior,head,path)))
    original = s.train_residual
    def shorter(primary,alternate,rna,device,folder,limit,rotation):
        assert limit==100
        return original(primary,alternate,rna,device,folder,20,rotation)
    monkeypatch.setattr(s,"train_residual",shorter)
    folder = tmp_path/"fold2"
    folder.mkdir()
    row = s.replay(("blca",2,"mock",ref,counts),folder,cpu,old)
    assert set(row["scores"])=={"four"} and row["window"]==32
    assert all(obj.checked for obj in sources)
    assert row["ssl"]["steps"]==380 and row["ssl"]["coverage"]["rotating_patients"]==304
    assert row["ssl"]["s_monitor"]["selected"]["epoch"]==20
    assert row["training_diagnostics"]["candidate"]["max_reconstruction_error"]<1.e-8
    assert row["comparisons"]["rotate"]["baseline"]==score
    assert row["comparisons"]["r100"]["baseline"]==score
    assert len(json.loads((folder/"four_cv.json").read_text()))==4
    assert len(json.loads((folder/"gradients.json").read_text()))==2
    history = [json.loads(x) for x in (folder/"history.jsonl").read_text().splitlines()]
    assert len(history)==20
    for z in history:
        formula = (-z["alignment"]-.01*z["entropy"]+z["s_loss"]+
                   z["original_geometry"]+.25*z["offdiag"])
        assert z["loss"]==pytest.approx(formula,abs=1.e-6)
        assert z["batch"]==16 and z["patients"]==304 and 0<z["residual_df"]<32


def test_prior_equal_cosine_construction_and_rotation():
    """8 original atoms, repeated four times for the 32-row estimator. No pair swaps."""
    c = torch.eye(2,dtype=torch.float64).repeat_interleave(4,0)
    u = torch.tensor([1.,1.,-1.,-1.]*2,dtype=c.dtype)[:,None]
    vbit = torch.tensor([1.,-1.,1.,-1.]*2,dtype=c.dtype)[:,None]
    f,p,q,z = [torch.cat([a*c for a in row],1) for row in torch.eye(4,dtype=c.dtype)]
    m0 = (3*.7278-1.)/2
    beta = (.102-.851*m0)/math.sqrt(.97-m0**2)
    center = m0*f+math.sqrt(.97-m0**2)*p
    w,r = center+math.sqrt(.03)*q,center-math.sqrt(.03)*q
    ks = loss.TrainingKernels(*[torch.cat((c,a),1).repeat(4,1) for a in (u,vbit)])
    window = ks.window(torch.arange(32),cpu)
    records = {}
    for name,code in (("common",1.),("parity",u*vbit),("wsi",u),("rna",vbit)):
        s0 = .851*f+beta*p+math.sqrt(1.-.851**2-beta**2)*z*code
        pair = ((w,r,f,s0),)*2
        old,parts = v.miib.miib_loss(pair,v.miib.MIIB_SETTINGS,return_terms=True)
        for key,value in zip(("alignment","synergy_alignment","diversity"),(.7278,.851,.004)):
            assert float(parts[key])==pytest.approx(value,abs=1.e-12)
        full = s0.repeat(4,1)
        new,terms = loss.smooth_loss(full,full,window)
        records[name] = float(old),float(new),float(terms["s_energy"])
    for name in ("wsi","rna"):
        assert records[name][0]==pytest.approx(records["parity"][0],abs=1.e-12)
    for name in ("common","wsi","rna"):
        assert records[name][1]>records["parity"][1]
        assert records[name][2]<records["parity"][2]
    # A known invertible map at the old margin. A small cosine cannot certify privacy.
    a = torch.eye(8,dtype=c.dtype).repeat(4,1)
    def rot(t):
        return torch.stack((-t[:,1::2],t[:,::2]),dim=2).flatten(1)
    repeated = .1*a+math.sqrt(.99)*rot(a)
    torch.testing.assert_close(.1*repeated-math.sqrt(.99)*rot(repeated),a)
    ww = loss.TrainingKernels(a,a).window(torch.arange(32),cpu)
    assert loss.smooth_loss(repeated,repeated,ww)[0]>math.log(10.)


def test_high_dimensional_window_gradients():
    # Continuous training anchors at UNI scale, not a finite-table grouping shortcut.
    x,y = torch.randn(32,1024),torch.randn(32,17025)
    ks = loss.TrainingKernels(x,y)
    w = ks.window(torch.arange(32),cpu)
    a = (torch.randn(32,1024)*.2).requires_grad_()
    b = (a.detach()+torch.randn_like(a)*.05).requires_grad_()
    value,info = loss.smooth_loss(a,b,w)
    da,db = torch.autograd.grad(value,(a,b))
    assert all(torch.isfinite(g).all() and g.norm()>0 for g in (da,db))
    assert all(torch.isfinite(k) for k in info.values())
    assert 1.<w.dimension<30. and w.ridge>loss.RIDGE_FLOOR
    assert 0.<info["s_kernel_off_mean"]<1.


def test_scoped_queue_identity_and_disjoint_validation(tmp_path,monkeypatch):
    from types import SimpleNamespace
    # Only report metadata for the two unused folds. No matching input directories there.
    args = SimpleNamespace(cancers=["blca"],folds=[2,3,4],encoder="uni",inputs=None,
                           runs=tmp_path/"queue")
    monkeypatch.setattr(m.base,"DEFAULT",tmp_path)
    files = {}
    for fold in range(5):
        folder = args.runs/f"blca_fold{fold}"
        folder.mkdir(parents=True)
        report = dict(fold=folder.name,pathology_features="uni",results={"four":{}},
                      endpoint="DSS",rna_scaling="clamp",ssl=dict(epochs=20),probe_epochs=15,
                      initialization_seed=3,patch_budget=4096,patient_batch_size=8,schedule_seed=3,
                      train_patients=304,validation_patients=76)
        if fold in args.folds:
            directory = tmp_path/"MULTICANCER_5FOLD_INPUTS"/folder.name
            directory.mkdir(parents=True)
            a,b = directory/"manifest.csv",directory/"survival_reference.csv"
            rows = ["patient_id,split,time,event\n"]
            for i in range(380):
                split = "val" if i//76==fold else "train"
                rows.append(f"TCGA-AA-{i:04d},{split},{i+1},{i%2}\n")
            a.write_text("patient_id,split\n"+"".join(
                ",".join(x.split(",")[:2])+"\n" for x in rows[1:]),encoding="utf8")
            b.write_text("".join(rows),encoding="utf8")
            t,e = zip(*[(i+1,i%2) for i in range(380) if i//76!=fold])
            edges = m.base.dct_bin_edges(t,e,4)
            report.update(input_sha256=dict(manifest=m.base.digest(a),survival_reference=m.base.digest(b)),
                          bin_edges=[None,*edges[1:-1],None])
            files[fold] = a,b
        m.base.publish(folder/"report.json",report)
    tasks = list(s.scoped_tasks(args))
    assert [(f,a,b) for _,f,a,b,_ in tasks]==[(f,*files[f]) for f in [2,3,4]]
    a,b = files[3]
    saved = b.read_bytes()
    b.write_bytes(saved+b"\n")
    with pytest.raises(ValueError,match="Missing original"):
        list(s.scoped_tasks(args))
    a.write_bytes(files[2][0].read_bytes())
    b.write_bytes(files[2][1].read_bytes())
    report = dict(tasks[1][-1],input_sha256=tasks[0][-1]["input_sha256"])
    m.base.publish(args.runs/"blca_fold3"/"report.json",report)
    with pytest.raises(ValueError,match="membership"):
        list(s.scoped_tasks(args))


def test_control_metadata_and_checkpoint(tmp_path,monkeypatch):
    monkeypatch.setattr(s,"ROTATE",tmp_path)
    score = dict(c=.5,nll=.8,pairs=50)
    prior = dict(references=dict(v2=score),scores=dict(four=score))
    monkeypatch.setattr(n,"reference",lambda f:(prior,{},None))
    both = dict(references=dict(v2=score,r100=score),view_policy=s.POLICY,
                train=304,val=76,offdiag_weight=.25,fold=2,
                ssl=dict(epochs=100,steps=1900,best_epoch=70,selected_epoch=70,
                         coverage={},stop="max_epochs",batch=16))
    monkeypatch.setattr(n.o.c,"reference",lambda path,f:(both,{}))
    with pytest.raises(FileNotFoundError):
        s.references(2)
    best = tmp_path/"fold2"/"encoder_best.pt"
    best.parent.mkdir()
    best.touch()
    assert s.references(2)["rotate"][2]==best
    both["ssl"]["selected_epoch"] = 100
    with pytest.raises(ValueError,match="seventh-round"):
        s.references(2)


def test_supervisor_own_group_timeout_and_idle(monkeypatch):
    import io
    from unittest.mock import Mock
    child = Mock(pid=456)
    child.poll.return_value = None
    child.wait.side_effect = [guard.sp.TimeoutExpired("child",2),124]
    monkeypatch.setattr(guard.sp,"Popen",Mock(return_value=child))
    idle = guard.idle
    monkeypatch.setattr(guard,"idle",lambda:"GPU-123")
    kills = []
    monkeypatch.setattr(guard.os,"killpg",lambda pid,sig:kills.append((pid,sig)),raising=False)
    monkeypatch.setattr(guard.signal,"SIGKILL",9,raising=False)
    sup = guard.Supervisor()
    sup.remaining = Mock(return_value=15.)
    assert sup.step("preflight",[],io.StringIO(),20.)==124
    guard.sp.Popen.assert_not_called()
    sup.remaining = Mock(side_effect=lambda:0. if guard.sp.Popen.called else 45.)
    assert sup.step("preflight",[],io.StringIO())==124
    assert kills==[(456,guard.signal.SIGTERM),(456,guard.signal.SIGKILL)]
    kw = guard.sp.Popen.call_args.kwargs
    assert kw["start_new_session"] and kw["pass_fds"]==(9,)
    assert kw["env"]["CUDA_VISIBLE_DEVICES"]=="GPU-123"
    for reply in (["GPU-123,RTX 4090,0"],["GPU-123,RTX 5090,1"],["GPU-123,RTX 5090,0","111"]):
        with patch.object(guard.sp,"check_output",side_effect=reply):
            with pytest.raises(RuntimeError):
                idle()
