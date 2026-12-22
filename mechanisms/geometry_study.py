"""W5 frozen read-only geometry audit. Standalone, stdin-safe. No optimiser or disk writes."""
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import numpy as np

APP = "UNI2H_W5_native_10C5F_B32_P4096_E60_Every1_01"
SHA = "396aed4a638bfa303139015f6a9f479f92ca55a02849b59ec6852ad380348f45"
BRANCHES = "FWRS"
SEED, REPS, SUBSETS, KNN = 20261221, 2047, 64, 5


def check(ok, label):
    if not ok:
        raise ValueError(label)


def unit(x):
    norm = np.linalg.norm(x)
    check(np.isfinite(norm) and norm > 1e-12, "degenerate matrix")
    return x / norm


def inner(x, y):
    return float((x * y).sum())


def center(x):
    a = x - x.mean(axis=0, keepdims=True)
    return a - a.mean(axis=1, keepdims=True)


def gram(x):
    x = np.asarray(x, dtype=float)
    z = x - x.mean(0, keepdims=True)
    return unit(z @ z.T)


def ucenter(k):
    n = len(k)
    check(k.shape == (n, n) and n >= 4, "U needs n>=4")
    a = k.copy()
    np.fill_diagonal(a, 0.)
    s = a.sum(1)
    a -= (s[:, None] + s[None]) / (n - 2)
    a += s.sum() / ((n - 1) * (n - 2))
    np.fill_diagonal(a, 0.)
    return a


def split(k):
    n = len(k)
    check(np.allclose(k, k.T, atol=1e-11) and np.max(abs(k.sum(1))) < 1e-9, "uncentered")
    h = np.eye(n) - 1/n
    common = h * (np.trace(k)/(n-1))
    radial = n/(n-2) * center(np.diag(np.diag(k) - np.trace(k)/n))
    pair = ucenter(k)
    check(np.max(abs(common + radial + pair - k)) < 1e-10, "decomposition")
    check(max(abs(inner(a, b)) for a, b in itertools.combinations((common, radial, pair), 2)) < 1e-10,
          "orthogonality")
    return common, radial, pair


def decompose(x, y):
    n = len(x)
    a, b = split(x), split(y)
    terms = [inner(k, m) for k, m in zip(a, b)]
    energy = [inner(k, k) * inner(m, m) for k, m in zip(a, b)]
    var = energy[1]/(n-1) + 2*energy[2]/(n*(n-3))
    check(abs(sum(terms)-inner(x, y)) < 1e-9, "dot product identity")
    return dict(full=inner(x, y), common=terms[0], radial=terms[1], pair=terms[2],
                null_sd=math.sqrt(var), pair_capacity=math.sqrt(energy[2]))


def targets(mean, std, rna):
    m, s, r = gram(mean), gram(std), gram(np.clip(rna, -5., 5.))
    w = unit(m + s)
    full = dict(F=unit(w+r), W=w, R=r, S=unit(center(w*r)))
    wu = unit(unit(ucenter(m)) + unit(ucenter(s)))
    ru = unit(ucenter(r))
    # S diagnostic is not a training term. F and W normalize constituents before summing.
    off = dict(F=unit(wu+ru), W=wu, R=ru, S=unit(ucenter(full["S"])))
    return full, off


def neighbors(k, count=KNN):
    # Top similarities, excluding diagonal. Fractional weight at tied cutoffs.
    a = k.copy()
    np.fill_diagonal(a, -np.inf)
    cut = np.partition(a, -count, axis=1)[:, -count, None]
    hi, eq = a > cut, a == cut
    w = hi + eq * ((count-hi.sum(1))/eq.sum(1))[:, None]
    check(np.allclose(w.sum(1), count) and not w.diagonal().any(), "neighbors")
    return w


def residual(k, basis):
    x = np.stack([m.ravel() for m in basis], 1)
    return k - (x @ np.linalg.lstsq(x, k.ravel(), rcond=1e-12)[0]).reshape(k.shape)


def permute_eval(output, target, idx):
    out = []
    for j in range(0, len(idx), 64):
        ii = idx[j:j+64]
        out.append(np.einsum("bij,ij->b", output[ii[:, :, None], ii[:, None, :]], target))
    vals = np.concatenate(out)
    return dict(mean=float(vals.mean()), sd=float(vals.std(ddof=1)),
                q95=float(np.quantile(vals, .95)), ge=int((vals >= inner(output, target)).sum()))


def measure(mean, std, rna, features, permutations=None):
    full, off = targets(mean, std, rna)
    rep = {b: gram(x) for b, x in zip(BRANCHES, np.split(features, 4, axis=1), strict=True)}
    out = {}
    for b in BRANCHES:
        x, y = rep[b], full[b]
        a, v = unit(ucenter(x)), off[b]
        item = decompose(x, y)
        item.update(u_same_target=inner(a, unit(ucenter(y))), u=inner(a, v),
                    target_cos=inner(unit(ucenter(y)), v))
        if permutations is not None:
            item["shuffle_full"] = permute_eval(x, y, permutations)
            item["shuffle_u"] = permute_eval(a, v, permutations)
            item["nn"] = inner(neighbors(a), neighbors(v))/(KNN*len(x))
            item["nn_null"] = KNN/(len(x)-1)
            eig = np.linalg.eigvalsh(x).clip(0)
            eig = eig[eig > eig.max()*1e-12]
            p = eig/eig.sum()
            item.update(effective_rank=float(np.exp(-np.sum(p*np.log(p)))),
                        pc1=float(p[-1]), participation=float(1/(p@p)))
        out[b] = item
    # Does the product relation share an additional direction with S beyond
    # the two single-input kernels? No target labels or fitted survival models.
    basis = [unit(ucenter(full[k])) for k in "WR"]
    prod = residual(off["S"], basis)
    detail = {"product_residual_energy": inner(prod, prod)}
    for b in "SF":
        a = unit(ucenter(rep[b]))
        ar = residual(a, basis)
        partial = (inner(unit(ar), unit(prod)) if min(np.linalg.norm(ar), np.linalg.norm(prod)) > 1e-12
                   else None)
        detail[b] = dict(partial=partial, residual_energy=inner(ar, ar),
                         w=inner(a, basis[0]), r=inner(a, basis[1]), product=inner(a, off["S"]))
    detail["F_S"] = inner(unit(ucenter(rep["F"])), unit(ucenter(rep["S"])))
    return out, detail


def synthetic():
    rng = np.random.default_rng(SEED)
    maxerr = 0.
    trials = 0
    for n in [4, 5, 6, 7]:
        for case in range(3):
            x, y = [gram(rng.normal(size=(n, p))) for p in [3, 31]]
            if case == 1:
                y = x
            if case == 2:
                y = unit(np.eye(n)-1/n)
            d = decompose(x, y)
            ii = np.array(list(itertools.permutations(range(n))))
            vals = (x[ii[:, :, None], ii[:, None, :]] * y).sum((1, 2))
            maxerr = max(maxerr, abs(vals.mean()-d["common"]), abs(vals.var()-d["null_sd"]**2))
            if case != 2:
                a, b = [unit(ucenter(z)) for z in [x, y]]
                u = (a[ii[:, :, None], ii[:, None, :]] * b).sum((1, 2))
                maxerr = max(maxerr, abs(u.mean()), abs(u.var()-2/(n*(n-3))))
            trials += len(ii)
    check(maxerr < 1e-11, "exhaustive null")
    # Exact negative control: heterogeneous patient norms, no pair component.
    n = 32
    r = unit(center(np.diag(np.linspace(1., 20., n))))
    d = decompose(r, r)
    check(d["radial"] > .1 and abs(d["pair"]) < 1e-12, "radial case")
    # Four equally frequent independent input combinations repeated eight times.
    w, rna = np.array(list(itertools.product([-1., 1.], repeat=2))*8).T
    z = w*rna
    a, b, p = [unit(ucenter(gram(q[:, None]))) for q in (w, rna, z)]
    pu = unit(residual(p, (a, b)))
    check(abs(inner(pu, a))+abs(inner(pu, b)) < 1e-12, "single kernels")
    add = unit(ucenter(gram(np.stack([w, rna], 1))))
    check(abs(inner(pu, add)) < 1e-12 and inner(pu, p) > .98, "known interaction")
    try:
        unit(ucenter(np.eye(6)))
    except ValueError:
        pass
    else:
        raise AssertionError("zero must be undefined")
    check(abs(inner(neighbors(np.zeros((n,n))), neighbors(np.zeros((n,n))))/(n*KNN)
              - KNN/(n-1)) < 1e-12, "ties")
    # High-dimensional independent, no matched identities vs a shared signal.
    raw = []
    for _ in range(128):
        x, y = [rng.standard_normal((n, 1536)) for _ in range(2)]
        v = rng.standard_normal((n, 5))
        for tag, a0, b0 in (("independent", x, y),
                            ("shared", x+v@rng.normal(size=(5,1536))*.35,
                             y+v@rng.normal(size=(5,1536))*.35)):
            a, b = gram(a0), gram(b0)
            raw.append(dict(case=tag, **decompose(a,b), u=inner(unit(ucenter(a)),unit(ucenter(b)))))
    return dict(permutations=trials, max_error=float(maxerr), radial_only=d,
                xor=inner(pu, p), additive=inner(pu, add), simulations=raw)
