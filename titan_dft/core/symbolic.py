import sympy as sp
from sympy.codegen.cfunctions import expm1, log1p
from titan_dft.core.config import CX, K3, GAMMA, MU, ETA, DELTA, ALPHA_SHIFT
from titan_dft.core import ansatz as A

R = sp.Rational
F = sp.Float


def _pw(rs, z):
    def g(rs, a, a1, b1, b2, b3, b4):
        s = sp.sqrt(rs)
        return -2 * a * (1 + a1 * rs) * log1p(1 / (2 * a * (b1 * s + b2 * rs + b3 * rs * s + b4 * rs * rs)))
    e0, e1, mac = (g(rs, *[F(x, 17) for x in A._PW[k]]) for k in ("e0", "e1", "ac"))
    if z == 0:
        return e0
    fz = ((1 + z) ** R(4, 3) + (1 - z) ** R(4, 3) - 2) / F(2 ** (4 / 3) - 2, 17)
    return e0 - mac * fz / F(A.FZ20, 17) * (1 - z ** 4) + (e1 - e0) * fz * z ** 4


def _sp(a0):
    s_ = a0 + F(ALPHA_SHIFT, 17)
    return (s_ + sp.sqrt(s_ ** 2 + F(DELTA ** 2, 17))) / 2 - F(ALPHA_SHIFT, 17)


def _fl(x):
    return F(x, 17)


def fx_kernel(c):
    r, s, t = sp.symbols("r s t", positive=True)
    cx = c[:A.NX]
    p = s / (_fl(K3 ** (2 / 3) * 2 ** (8 / 3)) * r ** R(8, 3))
    q = p / (1 + p)
    tw = s / (4 * r)
    tu = _fl(0.3 * K3 ** (2 / 3) * 2 ** (5 / 3)) * r ** R(5, 3)
    al = _sp((2 * t - tw) / (tu + _fl(ETA) * tw))
    w = (1 - al) / (1 + al)
    P = _fl(MU) + sum(_fl(cx[k]) * q ** i * w ** j for k, (i, j) in enumerate(A.EX_P))
    D = sum(_fl(cx[A.NP_ + k]) * w ** e for k, e in enumerate(A.EX_D))
    e = -_fl(CX * 2 ** (1 / 3)) * r ** R(4, 3) * (1 + D + q * P)
    return e, (r, s, t)


def fc_kernel(c, polarised):
    cq = c[A.NX:]
    if polarised:
        ra, rb, s, t = sp.symbols("ra rb s t", positive=True)
        rho = ra + rb
        z = (ra - rb) / rho
        vars_ = (ra, rb, s, t)
    else:
        rho, s, t = sp.symbols("r s t", positive=True)
        z = 0
        vars_ = (rho, s, t)
    rs = (3 / (4 * sp.pi * rho)) ** R(1, 3)
    phi = ((1 + z) ** R(2, 3) + (1 - z) ** R(2, 3)) / 2 if polarised else sp.Integer(1)
    ds = ((1 + z) ** R(5, 3) + (1 - z) ** R(5, 3)) / 2 if polarised else sp.Integer(1)
    kf = (_fl(K3) * rho) ** R(1, 3)
    t2 = s * sp.pi / (16 * phi ** 2 * kf * rho ** 2)
    eps = _pw(rs, z)
    beta = _fl(0.066725) * (1 + _fl(0.1) * rs) / (1 + _fl(0.1778) * rs)
    w1 = expm1(-eps / (_fl(GAMMA) * phi ** 3))
    x = beta * t2 / (_fl(GAMMA) * w1)
    y = x / (1 + x)
    tw = s / (8 * rho)
    tu = _fl(0.3 * K3 ** (2 / 3)) * rho ** R(5, 3) * ds
    al = _sp((t - tw) / (tu + _fl(ETA) * tw))
    wc = (1 - al) / (1 + al)
    rt = rs / (1 + rs)
    zz = z * z
    Q = sum(_fl(cq[k]) * y ** a * wc ** b * rt ** cc * zz ** d for k, (a, b, cc, d) in enumerate(A.CORR))
    G = y * (1 + y * (1 - y) * Q)
    kappa = _fl(c[A.NX + A.NC])
    pc = s / (4 * _fl(K3 ** (2 / 3)) * rho ** R(8, 3))
    e0a = -_fl(A.B1C) / (1 + _fl(A.B2C) * sp.sqrt(rs) + _fl(A.B3C) * rs)
    w0 = expm1(-e0a / _fl(A.B1C))
    h0 = _fl(A.B1C) * log1p(w0 * (1 - (1 + 4 * _fl(A.CHI_INF) * pc) ** R(-1, 4)))
    dx = ((1 + z) ** R(4, 3) + (1 - z) ** R(4, 3)) / 2 if polarised else sp.Integer(1)
    eps0 = (e0a + h0) * (1 - _fl(A.GC_SLOPE) * (dx - 1))
    mixw = wc ** 2 * (1 + wc) / 2
    e1 = eps + _fl(GAMMA) * phi ** 3 * log1p(w1 * G)
    eb = e1 + kappa * mixw * (eps0 - e1)
    e = rho * eb
    if polarised:
        ac = (al + 0 * al)
        amin = (ac + 1 - sp.Abs(ac - 1)) / 2
        S = 1 - amin ** 3 * (10 - 15 * amin + 6 * amin ** 2)
        e = rho * ((1 - z ** 12 * S) * eb)
    return e, vars_


def kernel_with_grad(expr, vars_):
    return [expr] + [sp.diff(expr, v) for v in vars_]
