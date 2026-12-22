"""Decomposition of the pre-normalization pair part of the W5 product target."""
import numpy as np
if "decompose" not in globals():
    from geometry_study import check, unit, ucenter, center, inner, gram


def product_identity(w, r):
    n = len(w)
    h = np.eye(n) - 1/n
    a, b = np.trace(w)/(n-1), np.trace(r)/(n-1)
    p = center(w*r)
    u = ucenter(p)
    first = -a/n*ucenter(r) - b/n*ucenter(w)
    second = ucenter((w-a*h)*(r-b*h))
    check(np.max(np.abs(u-first-second))<2e-12, "product expansion")
    scale = np.linalg.norm(u)
    check(scale>1e-12, "no product pair direction")
    # These vectors need not be orthogonal, so their norms need not sum to one.
    m = np.stack([ucenter(w).ravel(), ucenter(r).ravel()],1)
    proj = m @ np.linalg.lstsq(m, u.ravel(),rcond=1e-12)[0]
    rest = u - proj.reshape(u.shape)
    pair = inner(u,u) / inner(p,p)
    return dict(pair_energy=pair, residual_fraction=inner(rest,rest)/inner(u,u),
                first_share=inner(first,u)/inner(u,u),
                second_share=inner(second,u)/inner(u,u),
                first_relative=float(np.linalg.norm(first)/scale),
                second_relative=float(np.linalg.norm(second)/scale),
                cos_w=inner(unit(u),unit(ucenter(w))),
                cos_r=inner(unit(u),unit(ucenter(r))) if np.linalg.norm(ucenter(r))>1e-12 else None)


def verify_identity():
    rng = np.random.default_rng(20261221)
    for n in [4,8,32,76]:
        h = unit(np.eye(n)-1/n)
        for _ in range(16):
            w = gram(rng.normal(size=(n,83)))
            for r in (h,gram(rng.normal(size=(n,257))),w):
                v = product_identity(w,r)
                check(abs(v["first_share"]+v["second_share"]-1)<1e-10,"additivity")
                if r is h:
                    check(abs(v["cos_w"]+1)<1e-10 and v["residual_fraction"]<1e-18,"equidistant")
    return 192


if __name__ == "__main__" and "decompose" not in globals():
    print("IDENTITY_OK",verify_identity())
