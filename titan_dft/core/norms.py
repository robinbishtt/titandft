import numpy as np
from titan_dft.core import ansatz as A
from titan_dft.core.config import RHO_MIN


def _quad(rmax=70.0, panels=70, nodes=32):
    x, w = np.polynomial.legendre.leggauss(nodes)
    edges = np.linspace(0, rmax, panels + 1)
    r = np.concatenate([0.5 * (b - a) * (x + 1) + a for a, b in zip(edges[:-1], edges[1:])])
    wr = np.concatenate([0.5 * (b - a) * w for a, b in zip(edges[:-1], edges[1:])])
    return r, wr


def _orbital(kind, r, mu):
    sn = np.sqrt(np.maximum(1 - mu ** 2, 0))
    if kind == "1s":
        N = 1 / np.sqrt(np.pi); psi = N * np.exp(-r); dr = -psi; dth = 0 * psi
    elif kind == "2s":
        N = 1 / (4 * np.sqrt(2 * np.pi)); e = N * np.exp(-r / 2)
        psi = (2 - r) * e; dr = (r / 2 - 2) * e; dth = 0 * psi
    else:
        N = 1 / (4 * np.sqrt(2 * np.pi)); e = N * np.exp(-r / 2)
        psi = r * mu * e; dr = mu * (1 - r / 2) * e; dth = -sn * e
    return psi, dr ** 2 + dth ** 2


def hydrogenic(kind):
    r, wr = _quad()
    mu, wm = np.polynomial.legendre.leggauss(24 if kind == "2p" else 2)
    R, M = np.meshgrid(r, mu, indexing="ij")
    psi, g2 = _orbital(kind, R, M)
    rho = psi ** 2
    sig = 4 * rho * g2
    tau = 0.5 * g2
    W = (2 * np.pi * R ** 2 * wr[:, None] * wm[None, :]).ravel() / (1.0 if kind == "2p" else 2.0) * (1.0 if kind == "2p" else 1.0)
    if kind != "2p":
        W = (4 * np.pi * R ** 2 * wr[:, None] * (wm[None, :] / 2.0)).ravel()
    rho, sig, tau = rho.ravel(), sig.ravel(), tau.ravel()
    m = rho > 1e-30
    F = A.ex_features(rho[m], sig[m], tau[m])
    feats = (W[m, None] * F).sum(0)
    L = [0] if kind != "2p" else [0, 2]
    from numpy.polynomial import legendre as Lg
    J = 0.0
    for l in L:
        Pl = Lg.legval(mu, [0] * l + [1])
        rl = (2 * l + 1) / 2 * np.sum(rho.reshape(R.shape) * Pl[None, :] * wm[None, :], axis=1)
        inner = _cumulative(r, rl * r ** (l + 2))
        J += (4 * np.pi / (2 * l + 1)) ** 2 * np.sum(wr * rl * r ** (1 - l) * inner)
    return feats[0], feats[1:], -J


_NODES, _PANELS, _RMAX = 32, 70, 70.0


def _cumulative(r, f):
    x, _ = np.polynomial.legendre.leggauss(_NODES)
    V = np.polynomial.legendre.legvander(x, _NODES - 1)
    Vinv = np.linalg.inv(V)
    P = np.polynomial.legendre.legvander(x, _NODES)
    I = np.zeros((_NODES, _NODES))
    I[:, 0] = x + 1
    for k in range(1, _NODES):
        I[:, k] = (P[:, k + 1] - P[:, k - 1]) / (2 * k + 1) + (1.0 if k == 1 else 0.0) * 0
    for k in range(1, _NODES):
        pass
    Cm = I @ Vinv
    edges = np.linspace(0, _RMAX, _PANELS + 1)
    out, acc = np.empty_like(f), 0.0
    xw = np.polynomial.legendre.leggauss(_NODES)[1]
    for p in range(_PANELS):
        sl = slice(p * _NODES, (p + 1) * _NODES)
        h = 0.5 * (edges[p + 1] - edges[p])
        out[sl] = acc + h * (Cm @ f[sl])
        acc += h * np.sum(xw * f[sl])
    return out


HARD = ("1s",)
SOFT = ("2s", "2p")


def equalities(kinds=HARD):
    Aeq, beq = [], []
    for k in kinds:
        x0, X, mj = hydrogenic(k)
        row = np.zeros(A.N); row[:A.NX] = X
        Aeq.append(row); beq.append(mj - x0)
    return np.array(Aeq), np.array(beq)
