"""Known-structure and null controls. Does not read any patient data."""
import json
import numpy as np
from pathlib import Path
from geometry_study import (SEED, check, center, decompose, gram, inner, residual,
                            synthetic, ucenter, unit)


def trial(w, r):
    p = unit(center(w*r))
    uw, up = unit(ucenter(w)), unit(ucenter(p))
    q = residual(up, [uw])
    return dict(full_w=inner(w,p), u_w=inner(uw,up),
                unexplained_by_w=inner(q,q), pair_energy=inner(ucenter(p),ucenter(p)),
                **decompose(w,p))


def controls():
    rng = np.random.default_rng([SEED, 1])
    studies = []
    for n in [8, 16, 32, 76]:
        h = np.eye(n) - 1/n
        r = unit(h)
        check(np.linalg.norm(ucenter(unit(center(r*r)))) < 1e-12, "both isotropic")
        for i in range(64):
            x = rng.normal(size=(n,1536))
            std = np.abs(rng.normal(size=(n,1536)))
            w = unit(gram(x) + gram(std))
            q = gram(rng.normal(size=(n,1536)))
            equal = trial(w,r)
            check(abs(equal["u_w"] + 1) < 1e-10 and equal["unexplained_by_w"] < 1e-18,
                  "equidistant RNA")
            # Direct realization via the original mean/std and RNA target construction.
            # Full kernel only. The equidistant RNA U-component itself is zero.
            full_s = unit(center(w*gram(h)))
            check(abs(inner(full_s, unit(center(w*r)))-1) < 1e-10, "target parity")
            for a in [0.,.05,.25,1.]:
                studies.append(dict(n=n, replicate=i, mixture=a, **trial(w, unit((1-a)*r+a*q))))
    # Independent balanced Rademacher signs; the centered product is exactly the XOR sign kernel.
    w, r = np.tile([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]],(8,1)).T
    xor = w*r
    p = unit(center(gram(w[:,None])*gram(r[:,None])))
    z = gram(xor[:,None])
    add = gram(np.column_stack((w,r)))
    c = dict(product_xor=inner(p,z), additive_xor=inner(add,z),
             w_xor=inner(gram(w[:,None]),z), r_xor=inner(gram(r[:,None]),z))
    check(abs(c["product_xor"]-1)<1e-10 and max(abs(c[k]) for k in list(c)[1:])<1e-10, "XOR")
    return dict(seed=SEED, synthetic=synthetic(), product=studies, balanced_binary=c)


if __name__ == "__main__":
    path = Path(__file__).resolve().with_name("synthetic_raw.json")
    data = controls()
    if path.exists():
        check(json.loads(path.read_text(encoding="utf-8"))==data, "existing simulation differs")
    else:
        with path.open("x",encoding="utf-8") as f:
            json.dump(data,f,allow_nan=False,indent=1)
    print("CONTROL_OK",len(data["product"]),data["synthetic"]["permutations"])
