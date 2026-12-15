"""CPU synthetic tests only. No patient manifests, GPU, or pre-existing archives."""
import json
from unittest.mock import patch

from scripts import risk234 as q
import numpy as np
import pytest
import torch
from cancer_parity import discrete_nll, discrete_survival, dct_risk

r, v = q.r, q.v


def synthetic(count=112, width=16):
    rng = np.random.default_rng(13)
    x = rng.normal(size=(count, width*4))
    t = rng.integers(1, 41, size=count).astype(float)
    e = rng.integers(0, 2, size=count)
    edges = np.array([0, 11, 21, 31, 42])
    return x, t, e, q.m.base.discretize_labels(t, edges), edges


def test_risk_order_and_jacobian():
    z = np.array([[-2., -2., -2., 3.], [2., -2., -2., -2.], [0.]*4, [80., -80., 30., -30.]])
    a, jac = q.risk_jac(z)
    assert a[0] < a[1] and z[0].mean() > z[1].mean()
    assert q.reversals(z[:2], np.array([1, 2]), np.array([1, 0]))["fraction"] == 1.
    u = torch.tensor(z, requires_grad=True)
    s = discrete_survival(u)
    np.testing.assert_allclose(a, dct_risk(s.detach().numpy()), atol=1e-15)
    np.testing.assert_allclose(jac, torch.autograd.grad(-s.sum(), u)[0].numpy(), atol=1e-15)
    np.testing.assert_allclose(jac[2], np.array([15., 7., 3., 1.])/32)
    assert np.isfinite(jac).all()


def test_ties():
    t, e = np.array([1, 1, 1, 2]), np.array([1, 0, 1, 0])
    assert set(zip(*r.pairs(t, e))) == {(0, 1), (0, 3), (2, 1), (2, 3)}
    with pytest.raises(ValueError):
        r.pairs(t, np.zeros_like(e))


def test_objective():
    x, t, e, y, _ = synthetic(32, 2)
    flat = np.random.default_rng(13).normal(size=(x.shape[1]+1)*4)*.1
    theta = torch.tensor(flat.reshape(-1, 4), requires_grad=True)
    b = theta[:-1]
    z = torch.from_numpy(x) @ b + theta[-1]
    i, j = r.pairs(t, e)
    a = -discrete_survival(z).sum(1)
    base = discrete_nll(z, torch.tensor(y), torch.tensor(1-e), alpha=.5)
    ridge = .5*v.INDEPENDENT_RIDGE*.25*(b.square().sum()+3*(b-b.mean(1, keepdim=True)).square().sum())
    obj = base + ridge + 2*torch.nn.functional.softplus(a[j]-a[i]).mean()
    oracle = torch.autograd.grad(obj, theta)[0].numpy().ravel()
    loss = q.objective(x, t, e, y, .25, 2)
    value, grad = loss(flat)
    np.testing.assert_allclose(value, obj.item(), atol=1e-12, rtol=0)
    np.testing.assert_allclose(grad, oracle, atol=1e-12, rtol=0)
    for k in range(len(flat)):
        delta = np.zeros_like(flat)
        delta[k] = 1e-5
        assert abs((loss(flat+delta)[0]-loss(flat-delta)[0])/2e-5 - grad[k]) < 1e-8
    for new, old in zip(q.objective(x, t, e, y, .25, 0)(flat), r.objective(x, t, e, y, .25, 0)(flat)):
        np.testing.assert_allclose(new, old, rtol=0, atol=1e-14)


def test_reject_failed_solve():
    x, t, e, y, _ = synthetic(40, 2)
    with patch.object(r, "minimize") as fn:
        fn.return_value.success = False
        fn.return_value.message = "simulated"
        with pytest.raises(RuntimeError, match="warm start"):
            q.solve(r.design(x), t, e, y, .25, 2, [])
    real = r.minimize
    def fake(fun, start, **kwargs):
        result = real(fun, start, **kwargs)
        if fun.__module__ == q.__name__:
            result.jac[0] = np.nan
        return result
    with patch.object(r, "minimize", fake), pytest.raises(RuntimeError, match="Risk fit failed"):
        q.solve(r.design(x), t, e, y, 1, .5, [])


def test_pipeline(tmp_path):
    x, t, e, y, edges = synthetic()
    a, b = slice(0, 80), slice(80, None)
    with v.threadpool_limits(1):
        old = r.solve(r.design(x[a]), t[a], e[a], y[a], 1, 2)
        head, info = q.fit_train(x[a], (t[a], e[a]), edges, tmp_path, old)
        assert info["solver"]["max_grad"] <= 1e-7
        assert len(json.loads((tmp_path/"optimization.json").read_text())) == 17
        expected = v.metrics(r.logits(x[b], old), t[b], e[b], y[b])[0]
        with pytest.raises(ValueError, match="replay mismatch"):
            q.score_locked(x[b], (t[b], e[b]), edges, old, head, dict(expected, c=5.), 2, tmp_path)
        result = q.score_locked(x[b], (t[b], e[b]), edges, old, head, expected, 2, tmp_path)
        assert result["paired"]["c"]["valid"] > 1900
        assert result["paired"]["nll"]["valid"] == 2000
        json.dumps(result, allow_nan=False)
        with np.load(tmp_path/"four.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(r.logits(x[b], saved), r.logits(x[b], head))
        assert max(h["risk_sum_error"] for h in info["explanation"]["inner"]) < 1e-10


def make_views():
    torch.set_num_threads(2)
    torch.random.default_generator.manual_seed(13)
    model = q.m.base.FlexibleMIIB(16, 27, 8)
    paths = [[q.m.base.RealBag(torch.randn(7+i%2, 16)) for i in range(8)] for _ in range(2)]
    return model, paths, torch.randn(8, 27)


def test_frozen_and_no_parameter_change():
    model, paths, clean = make_views()
    with pytest.raises(RuntimeError, match="frozen encoder"):
        q.audit.ssl_audit(model, *paths, clean, torch.device("cpu"))
    model.eval().requires_grad_(False)
    frozen = {k: z.clone() for k, z in model.state_dict().items()}
    state = torch.get_rng_state()
    diag = q.audit.ssl_audit(model, *paths, clean, torch.device("cpu"))
    assert torch.equal(state, torch.get_rng_state())
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert all(torch.equal(val, frozen[k]) for k, val in model.state_dict().items())
    assert diag["batches"] == 1 and diag["max_value_error"] < 1e-5
    assert diag["gradients"]["fusion"]["mean_norm"]["synergy_entropy"] == 0
    assert diag["gradients"]["synergy"]["mean_norm"]["offdiag"] == 0
    assert diag["gradients"]["project"]["mean_norm"]["geometry"] == 0
    assert diag["gradients"]["fusion"]["mean_norm"]["synergy_alignment"] > 0
    assert 0 <= diag["cosine"]["hinge/WS"]["mean"] <= 1
    json.dumps(diag, allow_nan=False)


def test_weighted_gradient_oracle():
    model, paths, clean = make_views()
    cfg = v.miib.MIIB_SETTINGS
    path = v.RegionBatch(*(v.miib.load_patches(b, torch.arange(8), 256, torch.device("cpu")) for b in paths))
    views, cls = zip(*(model.ssl_view(path, clean, cfg["view_noise"], return_cls=True) for _ in range(2)))
    terms, _ = q.audit.weighted(views, cls, path, clean)
    ref = v.miib.miib_loss(views, cfg) + v.miib.cls_geometry_loss(cls, path, clean) + .25*q.n.o.extra_loss(cls, path, clean)
    params = list(model.parameters())
    a = torch.autograd.grad(ref, params, retain_graph=True)
    fast = q.n.paired_loss(views, cfg)[0] + sum(terms[5:])
    b = torch.autograd.grad(fast, params, retain_graph=True)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, atol=1e-6, rtol=2e-5)
    gram = q.audit.gradient_grams(model, terms)
    direct = sum(g.square().sum().item() for g in a)
    assert abs(gram["all"].sum()-direct) < 2e-5*direct


def test_orthogonal_rotation_redundancy():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(64, 16))
    rotation = np.linalg.qr(rng.normal(size=(16, 16)))[0]
    s = x @ rotation
    np.testing.assert_allclose(s @ rotation.T, x, atol=1e-12)
    k, l = [q.audit.remove_diagonal(q.audit.centered_kernel(b)) for b in (x, s)]
    assert q.audit.kernel_similarity(k, l) == pytest.approx(1.)


def test_fixed_query_vs_conditional_patch_log_odds():
    """Only a synthetic query calculation, never a second encoder or survival prediction."""
    model, paths, clean = make_views()
    pool = model.synergy
    attention = pool.attention
    rna = clean[:1].clone().requires_grad_(True)
    patches = paths[0][0].x[None]+model.path_type
    tokens = pool.before_attention(torch.cat((pool.cls, patches, model.rna_input(rna)), dim=1))
    q, k, val = torch.nn.functional.linear(tokens, attention.in_proj_weight,
                                            attention.in_proj_bias).chunk(3, -1)
    def split(a):
        return a.reshape(1, -1, attention.heads, attention.head_dim).transpose(1, 2)
    def logits(gain):
        query = q[:, :1]+gain*q[:, 1+patches.size(1):].mean(1, keepdim=True)
        return (split(query) @ split(k).transpose(-2,-1))*attention.head_dim**-.5
    weights = torch.softmax(logits(0.), -1)
    actual = attention.out_proj((weights @ split(val)).transpose(1, 2).reshape(1, 1, -1))
    torch.testing.assert_close(actual, attention(tokens))
    def grad(t):
        return torch.autograd.grad(t.sum(), rna, retain_graph=True)[0].norm().item()
    def odds(gain):
        scores = logits(gain)
        return scores[..., 1]-scores[..., 2]
    assert grad(odds(0.)) == 0.
    assert grad(weights[..., 1]) > 1e-8
    assert grad(odds(.25)) > 1e-8


def test_synthetic_full_replay_and_aggregate(tmp_path):
    model, _, _ = make_views()
    file = tmp_path/"encoder_best.pt"
    torch.save(dict(epoch=100, model_kwargs=dict(width=16, rna_dim=27, heads=8),
                    model_state=model.state_dict()), file)
    x, t, e, y, edges = synthetic(380)
    old = dict(scores={"four": {"c": .58}})
    with v.threadpool_limits(1):
        previous = r.solve(r.design(x[:304]), t[:304], e[:304], y[:304], 1, .5)
        ref = {"train": (t[:304], e[:304]), "val": (t[304:], e[304:])}
        original = v.metrics(r.logits(x[304:], previous), *ref["val"], y[304:])[0]
        prior = dict(references=dict(v2=old["scores"]["four"]), scores=dict(four=original),
                     ssl={"selected_epoch": 100})
        def fake_run(manifest, reference, report, fold, device, folder, limit):
            encoder, _ = v.train_encoder([0]*304, [0]*304, None, device, folder, limit)
            assert not encoder.training and not any(p.requires_grad for p in encoder.parameters())
            return v.compare(x, ref, edges, folder, fold)
        diag = dict(batches=38, max_value_error=0., signed_terms={}, cosine={}, gradients={})
        rows = []
        with patch.object(q.n, "reference", return_value=(prior, previous, file)), \
                patch.object(v, "run_fold", fake_run), patch.object(q.audit, "ssl_audit", return_value=diag):
            for fold in (2, 3, 4):
                folder = tmp_path/f"fold{fold}"
                folder.mkdir()
                row = q.replay(("blca", fold, None, None, None), folder, torch.device("cpu"), old)
                rows.append(dict(fold=fold, **row))
                q.m.base.publish(folder/"report.json", rows[-1])
        q.m.base.publish(tmp_path/"summary.json", dict(folds=rows))
        q.aggregate(tmp_path)
        comp = json.loads((tmp_path/"comparison.json").read_text())
        assert comp["macro_delta"]["c"] == pytest.approx(rows[0]["delta"]["c"])
        assert comp["macro_paired"]["nll"]["valid"] == 2000
