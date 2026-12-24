import itertools
from math import comb
import numpy as np
from titan_dft.core import ansatz as A
from titan_dft.core import config as C

EXB = [(0.0, 1.0), (-1.0, 1.0)]
CRB = [(0.0, 1.0), (-1.0, 1.0), (0.0, 1.0), (0.0, 1.0)]


def _ex_row(q, w):
    cols = [q ** (i + 1) * w ** j for i, j in A.EX_P] + [w ** e for e in A.EX_D]
    return np.stack(cols, axis=1)


def _ex_drow(q, w):
    cols = [j * q ** (i + 1) * w ** max(j - 1, 0) if j > 0 else 0 * q for i, j in A.EX_P]
    cols += [e * w ** (e - 1) for e in A.EX_D]
    return np.stack(cols, axis=1)


def _cr_row(y, w, rt, zz):
    return np.stack([y ** a * w ** b * rt ** c * zz ** d for a, b, c, d in A.CORR], axis=1)


def families():
    sw = C.SWITCHES
    fam = []
    if sw["lo"]: fam += ["x_up"]
    if sw["fx_floor"]: fam += ["x_lo"]
    if sw["monotone"]: fam += ["x_mon"]
    if sw["iso_cap"]: fam += ["x_iso"]
    if sw["g_ceiling"]: fam += ["c_up"]
    if sw["g_floor"]: fam += ["c_lo"]
    return fam


def rows(fam, P, margin=C.CUT_MARGIN):
    n = len(P)
    M = np.zeros((n, A.N))
    if fam.startswith("x_"):
        q, w = P[:, 0], P[:, 1]
        if fam == "x_iso": w = np.ones_like(q)
        R = _ex_row(q, w)
        if fam in ("x_up", "x_iso"):
            M[:, :A.NX] = R; b = (C.LO_X if fam == "x_up" else C.ISO_CAP) - 1 - C.MU * q - margin
        elif fam == "x_lo":
            M[:, :A.NX] = -R; b = (1 - C.FX_FLOOR) + C.MU * q - margin
        else:
            M[:, :A.NX] = -_ex_drow(q, w); b = np.zeros(n)
    else:
        y, w, rt, zz = P.T
        R = _cr_row(y, w, rt, zz)
        if fam == "c_up":
            M[:, A.NX:A.NX + A.NC] = (y ** 2)[:, None] * R; b = np.full(n, 1 - margin)
        else:
            M[:, A.NX:A.NX + A.NC] = -(y * (1 - y))[:, None] * R; b = np.full(n, (1 - C.G_FLOOR) - margin)
    return M, b


def lattice(fam):
    if fam == "x_iso":
        return np.stack([np.linspace(0, 1, 201), np.ones(201)], 1)
    if fam.startswith("x_"):
        g = np.linspace(0, 1, 41), np.linspace(-1, 1, 41)
        return np.array(list(itertools.product(*g)))
    g = (np.concatenate([np.linspace(0, 1, 11), [0.9, 0.95, 0.99]]), np.linspace(-1, 1, 9),
         np.linspace(0, 1, 6), np.linspace(0, 1, 6))
    return np.array(list(itertools.product(*g)))


def dense_points(fam, rng, n=200000):
    if fam == "x_iso":
        return np.stack([np.linspace(0, 1, 4001), np.ones(4001)], 1)
    if fam.startswith("x_"):
        return np.array(list(itertools.product(np.linspace(0, 1, 401), np.linspace(-1, 1, 401))))
    lo = np.array([b[0] for b in CRB]); hi = np.array([b[1] for b in CRB])
    P = lo + (hi - lo) * rng.random((n, 4))
    snap = rng.random((n, 4)) < 0.25
    P = np.where(snap, np.where(rng.random((n, 4)) < 0.5, lo, hi), P)
    corners = np.array(list(itertools.product(*[(a, b) for a, b in CRB])))
    edge = np.array(list(itertools.product(*[np.linspace(a, b, 9) for a, b in CRB])))
    return np.vstack([P, corners, edge])


def _box(fam):
    return EXB if fam.startswith("x_") and fam != "x_iso" else ([(0.0, 1.0), (1.0, 1.0)] if fam == "x_iso" else CRB)


def polish(fam, c, x0):
    from scipy.optimize import minimize
    box = _box(fam)
    f = lambda x: -float(violations(c, fam, np.asarray(x)[None, :], 0.0)[0])
    r = minimize(f, x0, bounds=box, method="L-BFGS-B", options=dict(maxiter=60))
    return np.clip(r.x, [b[0] for b in box], [b[1] for b in box])


def violations(c, fam, P, margin=0.0):
    M, b = rows(fam, P, margin)
    return M @ c - b


def _poly_tensor(fam, c):
    cx, cq = A.split(c)
    if fam.startswith("x_"):
        deg = (5, 4)
        T = np.zeros((deg[0] + 1, deg[1] + 1))

        def E1(sign, const):
            for k, (i, j) in enumerate(A.EX_P): T[i + 1, j] += sign * cx[k]
            for k, e in enumerate(A.EX_D): T[0, e] += sign * cx[A.NP_ + k]
            T[1, 0] += sign * C.MU
        if fam == "x_up": T[0, 0] += C.LO_X - 1; E1(-1, 0)
        elif fam == "x_lo": T[0, 0] += 1 - C.FX_FLOOR; E1(+1, 0)
        elif fam == "x_mon":
            for k, (i, j) in enumerate(A.EX_P):
                if j > 0: T[i + 1, j - 1] += j * cx[k]
            for k, e in enumerate(A.EX_D): T[0, e - 1] += e * cx[A.NP_ + k]
        else:
            T[0, 0] += C.ISO_CAP - 1
            for k, (i, j) in enumerate(A.EX_P): T[i + 1, 0] -= cx[k]
            for k, e in enumerate(A.EX_D): T[0, 0] -= cx[A.NP_ + k]
            T[1, 0] -= C.MU
        return T, (EXB if fam != "x_iso" else [(0.0, 1.0), (1.0, 1.0)])
    T = np.zeros((6, 3, 3, 3))
    if fam == "c_up":
        T[0, 0, 0, 0] += 1
        for k, (a, b, cc, d) in enumerate(A.CORR): T[a + 2, b, cc, d] -= cq[k]
    else:
        T[0, 0, 0, 0] += 1 - C.G_FLOOR
        for k, (a, b, cc, d) in enumerate(A.CORR):
            T[a + 1, b, cc, d] += cq[k]; T[a + 2, b, cc, d] -= cq[k]
    return T, CRB


def _to_unit(T, box):
    for ax, (lo, hi) in enumerate(box):
        n = T.shape[ax]
        Mx = np.zeros((n, n))
        for e in range(n):
            for k in range(e + 1):
                Mx[k, e] = comb(e, k) * lo ** (e - k) * (hi - lo) ** k
        T = np.moveaxis(np.tensordot(Mx, T, axes=([1], [ax])), 0, ax)
    return T


def _to_bernstein(T):
    for ax in range(T.ndim):
        n = T.shape[ax] - 1
        Bm = np.zeros((n + 1, n + 1))
        for j in range(n + 1):
            for k in range(j + 1):
                Bm[j, k] = comb(j, k) / comb(n, k)
        T = np.moveaxis(np.tensordot(Bm, T, axes=([1], [ax])), 0, ax)
    return T


def _halve(b, ax):
    b = np.moveaxis(b, ax, 0)
    n = b.shape[0]
    left, right, cur = [b[0]], [b[-1]], b
    for _ in range(n - 1):
        cur = 0.5 * (cur[:-1] + cur[1:])
        left.append(cur[0]); right.append(cur[-1])
    return np.moveaxis(np.stack(left), 0, ax), np.moveaxis(np.stack(right[::-1]), 0, ax)


TOL = {"x_mon": 1e-5}


def certify(fam, c, tol=None, max_boxes=300000):
    tol = TOL.get(fam, 1e-7) if tol is None else tol
    T, box = _poly_tensor(fam, np.asarray(c, float))
    B0 = _to_bernstein(_to_unit(T, box))
    stack = [(B0, np.array([[0.0, 1.0]] * B0.ndim))]
    lower, nb = np.inf, 0
    while stack:
        B, ub = stack.pop()
        nb += 1
        m = B.min()
        lower = min(lower, m) if nb == 1 else lower
        if m >= -tol:
            continue
        corner = [B[tuple(idx)] for idx in itertools.product(*[(0, s - 1) for s in B.shape])]
        if min(corner) < -tol:
            idx = list(itertools.product(*[(0, s - 1) for s in B.shape]))[int(np.argmin(corner))]
            u = np.array([ub[a, 0] if i == 0 else ub[a, 1] for a, i in enumerate(idx)])
            x = np.array([lo + (hi - lo) * u[a] for a, (lo, hi) in enumerate(box)])
            return dict(ok=False, witness=x, lower=float(min(corner)))
        if nb > max_boxes:
            return dict(ok=False, witness=None, lower=float(m))
        widths = (ub[:, 1] - ub[:, 0]) * (np.array([s > 1 for s in B.shape]))
        ax = int(np.argmax(widths))
        mid = 0.5 * (ub[ax, 0] + ub[ax, 1])
        l, r = _halve(B, ax)
        ubl, ubr = ub.copy(), ub.copy()
        ubl[ax, 1] = mid; ubr[ax, 0] = mid
        stack += [(l, ubl), (r, ubr)]
    return dict(ok=True, witness=None, lower=float(lower))


def certify_all(c, tol=None):
    return {f: certify(f, c, tol) for f in families()}


class CutSet:
    def __init__(self, seed=0):
        self.pts = {f: lattice(f) for f in families()}
        self.rng = np.random.default_rng(seed)
        self.cert_fail = []

    def all_rows(self, margin=C.CUT_MARGIN):
        Ms, bs, lab = [], [], []
        for f, P in self.pts.items():
            M, b = rows(f, P, margin)
            Ms.append(M); bs.append(b); lab += [f] * len(b)
        return np.vstack(Ms), np.concatenate(bs), np.array(lab)

    def propose(self, c, nmax=60):
        worst = 0.0
        for f in self.pts:
            P = dense_points(f, self.rng)
            v = violations(c, f, P, 0.0)
            worst = max(worst, float(v.max()))
            bad = np.where(v > 1e-7)[0]
            if len(bad):
                top = bad[np.argsort(-v[bad])][: nmax * 20: 20][:nmax]
                self.pts[f] = np.vstack([self.pts[f], P[top]])
            cert = certify(f, c)
            seeds = [P[i] for i in np.argsort(-v)[:3]]
            if not cert["ok"]:
                self.cert_fail.append(f)
                if cert["witness"] is not None:
                    seeds.append(cert["witness"])
                    self.pts[f] = np.vstack([self.pts[f], cert["witness"][None, :]])
            pol = np.array([polish(f, c, x) for x in seeds])
            worst = max(worst, float(violations(c, f, pol, 0.0).max()))
            self.pts[f] = np.vstack([self.pts[f], pol])
        return worst

    def clean(self, c):
        self.cert_fail = []
        w = self.propose(c)
        return w <= 1e-7 and not self.cert_fail


def feasible_start(seed=1, scale=0.3):
    import cvxpy as cp
    rng = np.random.default_rng(seed)
    c0 = rng.normal(size=A.N) * scale
    cs = CutSet(seed)
    x = cp.Variable(A.N)
    for it in range(8):
        M, b, _ = cs.all_rows()
        cp.Problem(cp.Minimize(cp.sum_squares(x - c0)), [M @ x <= b]).solve(solver=cp.CLARABEL)
        c = np.array(x.value)
        if cs.clean(c):
            return c
    return c
