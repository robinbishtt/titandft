import numpy as np
from titan_dft.core.config import CX, K3, GAMMA, MU, ETA, DELTA, ALPHA_SHIFT, CORR_W_TERMS

B1C, B2C, B3C, CHI_INF, GC_SLOPE = 0.0285764, 0.0889, 0.125541, 0.128026, 2.3631

EX_P = [(1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]
EX_D = [2, 3, 4]
CORR = sorted([(a, b, c, d) for a in range(3) for b in range(3) for c in range(3) for d in range(3)
               if a + b + c + d <= 2 and (CORR_W_TERMS or b == 0)], key=lambda e: (sum(e), e))
NP_, ND_, NX, NC = len(EX_P), len(EX_D), len(EX_P) + len(EX_D), len(CORR)
NK = 1
N = NX + NC + NK
NAMES = ([f"xP_q{i}w{j}" for i, j in EX_P] + [f"xD_w{k}" for k in EX_D]
         + [f"cQ_y{a}w{b}r{c}z{d}" for a, b, c, d in CORR] + ["kappa_alpha0"])


def split(c):
    c = np.asarray(c, float)
    return c[:NX], c[NX:NX + NC]


def kap(c):
    return float(np.asarray(c, float)[NX + NC])


_PW = {"e0": (0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294),
       "e1": (0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517),
       "ac": (0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)}
FZ20 = 1.709920934161365617563962776245


def _g(rs, A, a1, b1, b2, b3, b4):
    s = np.sqrt(rs)
    return -2 * A * (1 + a1 * rs) * np.log1p(1 / (2 * A * (b1 * s + b2 * rs + b3 * rs * s + b4 * rs * rs)))


def eps_pw92(rs, z):
    e0, e1, mac = _g(rs, *_PW["e0"]), _g(rs, *_PW["e1"]), _g(rs, *_PW["ac"])
    fz = ((1 + z) ** (4 / 3) + (1 - z) ** (4 / 3) - 2) / (2 ** (4 / 3) - 2)
    z4 = z ** 4
    return e0 - mac * fz / FZ20 * (1 - z4) + (e1 - e0) * fz * z4


def smooth_pos(a0):
    s = a0 + ALPHA_SHIFT
    return 0.5 * (s + np.sqrt(s * s + DELTA ** 2)) - ALPHA_SHIFT


def quintic(a):
    a = np.minimum(a, 1.0)
    return 1 - a ** 3 * (10 - 15 * a + 6 * a * a)


def ex_vars(rho, sig, tau):
    p = sig / (K3 ** (2 / 3) * 2 ** (8 / 3) * rho ** (8 / 3))
    q = p / (1 + p)
    tw = sig / (4 * rho)
    tu = 0.3 * K3 ** (2 / 3) * (2 * rho) ** (5 / 3)
    al = smooth_pos((2 * tau - tw) / (tu + ETA * tw))
    return q, (1 - al) / (1 + al)


def fx(q, w, cx):
    P = MU + sum(cx[k] * q ** i * w ** j for k, (i, j) in enumerate(EX_P))
    D = sum(cx[NP_ + k] * w ** e for k, e in enumerate(EX_D))
    return 1 + D + q * P


def ex_density(rho, sig, tau, cx):
    q, w = ex_vars(rho, sig, tau)
    return -CX * 2 ** (1 / 3) * rho ** (4 / 3) * fx(q, w, cx)


def ex_features(rho, sig, tau):
    q, w = ex_vars(rho, sig, tau)
    base = -CX * 2 ** (1 / 3) * rho ** (4 / 3)
    cols = [base * (1 + MU * q)]
    cols += [base * q ** (i + 1) * w ** j for i, j in EX_P]
    cols += [base * w ** e for e in EX_D]
    return np.stack(cols, axis=1)


def corr_vars(ra, rb, sig, tau):
    rho = ra + rb
    z = (ra - rb) / rho
    rs = (3 / (4 * np.pi * rho)) ** (1 / 3)
    phi = 0.5 * ((1 + z) ** (2 / 3) + (1 - z) ** (2 / 3))
    ds = 0.5 * ((1 + z) ** (5 / 3) + (1 - z) ** (5 / 3))
    kf = (K3 * rho) ** (1 / 3)
    t2 = sig * np.pi / (16 * phi ** 2 * kf * rho ** 2)
    eps = eps_pw92(rs, z)
    beta = 0.066725 * (1 + 0.1 * rs) / (1 + 0.1778 * rs)
    w1 = np.expm1(-eps / (GAMMA * phi ** 3))
    x = beta * t2 / (GAMMA * w1)
    y = x / (1 + x)
    tw = sig / (8 * rho)
    tu = 0.3 * K3 ** (2 / 3) * rho ** (5 / 3) * ds
    al = smooth_pos((tau - tw) / (tu + ETA * tw))
    wc = (1 - al) / (1 + al)
    p = sig / (4 * K3 ** (2 / 3) * rho ** (8 / 3))
    return dict(p=p, rho=rho, z=z, rs=rs, phi=phi, eps=eps, w1=w1, y=y, al=al, wc=wc, rt=rs / (1 + rs), zz=z * z)


def eps_alpha0(rs, z, p):
    e0 = -B1C / (1 + B2C * np.sqrt(rs) + B3C * rs)
    w0 = np.expm1(-e0 / B1C)
    h0 = B1C * np.log1p(w0 * (1 - (1 + 4 * CHI_INF * p) ** (-0.25)))
    dx = 0.5 * ((1 + z) ** (4 / 3) + (1 - z) ** (4 / 3))
    return (e0 + h0) * (1 - GC_SLOPE * (dx - 1))


def mix(wc):
    return wc * wc * (1 + wc) / 2


def corr_monos(v):
    return np.stack([v["y"] ** a * v["wc"] ** b * v["rt"] ** c * v["zz"] ** d for a, b, c, d in CORR], axis=1)


def g1e(v):
    return 1 - v["z"] ** 12 * quintic(v["al"])


def corr_density(ra, rb, sig, tau, cq, kappa=0.0):
    v = corr_vars(ra, rb, sig, tau)
    Q = corr_monos(v) @ cq
    G = v["y"] * (1 + v["y"] * (1 - v["y"]) * Q)
    e1 = v["eps"] + GAMMA * v["phi"] ** 3 * np.log1p(v["w1"] * G)
    e0 = eps_alpha0(v["rs"], v["z"], v["p"])
    return v["rho"] * g1e(v) * (e1 + kappa * mix(v["wc"]) * (e0 - e1))


def corr_value_jac(ra, rb, sig, tau, cq, kappa=0.0):
    v = corr_vars(ra, rb, sig, tau)
    M = corr_monos(v)
    G = v["y"] * (1 + v["y"] * (1 - v["y"]) * (M @ cq))
    g = g1e(v); F = mix(v["wc"])
    h1 = GAMMA * v["phi"] ** 3 * np.log1p(v["w1"] * G)
    e1 = v["eps"] + h1
    e0 = eps_alpha0(v["rs"], v["z"], v["p"])
    rg = v["rho"] * g
    e = rg * (e1 + kappa * F * (e0 - e1))
    dH = GAMMA * v["phi"] ** 3 * v["w1"] / (1 + v["w1"] * G) * v["y"] ** 2 * (1 - v["y"])
    J = np.concatenate([((rg * (1 - kappa * F) * dH)[:, None]) * M, (rg * F * (e0 - e1))[:, None]], axis=1)
    return e, J


def exc_total(ra, rb, saa, sab, sbb, ta, tb, c):
    cx, cq = split(c)
    return (ex_density(ra, saa, ta, cx) + ex_density(rb, sbb, tb, cx)
            + corr_density(ra, rb, saa + 2 * sab + sbb, ta + tb, cq, kap(c)))
