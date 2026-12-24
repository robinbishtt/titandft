import ctypes
import numpy as np
from titan_dft.core import ansatz as A
from titan_dft.core.config import RHO_MIN


def _fields(n, rng, pol):
    ra = 10 ** rng.uniform(-4, 0.3, n)
    rb = ra * rng.uniform(0.05, 1.0, n) if pol else ra.copy()
    def gr(r):
        g = rng.normal(size=(3, n)); g /= np.linalg.norm(g, axis=0)
        return g * (r * 10 ** rng.uniform(-0.5, 0.8, n))
    ga, gb = gr(ra), (gr(rb) if pol else None)
    if not pol: gb = ga.copy()
    def tau(r, g):
        return (g ** 2).sum(0) / (8 * r) + 0.3 * (6 * np.pi ** 2 * r) ** (2 / 3) * r * rng.uniform(0.02, 3, n) * 0.5
    return ra, rb, ga, gb, tau(ra, ga), tau(rb, gb)


def _rows(ra, rb, ga, gb, ta, tb):
    rows = lambda r, g, t: np.vstack([r, g, t])
    return rows(ra, ga, ta), rows(rb, gb, tb)


def test_energy_parity_and_fd(gen):
    mod, c = gen["mod"], gen["c"]
    rng = np.random.default_rng(1)
    n = 300
    ra, rb, ga, gb, ta, tb = _fields(n, rng, True)
    exc, (vr, vs, _, vt), _, _ = mod.eval_xc("", _rows(ra, rb, ga, gb, ta, tb), spin=1)
    saa, sbb, sab = (ga ** 2).sum(0), (gb ** 2).sum(0), (ga * gb).sum(0)
    ref = A.exc_total(ra, rb, saa, sab, sbb, ta, tb, c)
    assert np.allclose(exc * (ra + rb), ref, rtol=1e-11, atol=1e-16)

    def E(ra=ra, rb=rb, saa=saa, sab=sab, sbb=sbb, ta=ta, tb=tb):
        return A.exc_total(ra, rb, saa, sab, sbb, ta, tb, c)
    h = 1e-6
    fd = lambda name, x, i: (E(**{name: x * (1 + h)}) - E(**{name: x * (1 - h)})) / (2 * h * x)
    assert np.allclose(vr[:, 0], fd("ra", ra, 0), rtol=2e-5, atol=1e-9)
    assert np.allclose(vr[:, 1], fd("rb", rb, 1), rtol=2e-5, atol=1e-9)
    assert np.allclose(vs[:, 0], fd("saa", saa, 0), rtol=2e-5, atol=1e-9)
    assert np.allclose(vs[:, 1], fd("sab", np.where(sab == 0, 1e-3, sab), 1) * 1.0, rtol=2e-5, atol=1e-9)
    assert np.allclose(vs[:, 2], fd("sbb", sbb, 2), rtol=2e-5, atol=1e-9)
    assert np.allclose(vt[:, 0], fd("ta", ta, 0), rtol=2e-5, atol=1e-9)
    assert np.allclose(vt[:, 1], fd("tb", tb, 1), rtol=2e-5, atol=1e-9)


def test_unpolarised_equals_polarised_zero_zeta(gen):
    mod = gen["mod"]
    rng = np.random.default_rng(2)
    ra, _, ga, _, ta, _ = _fields(200, rng, False)
    r0 = np.vstack([2 * ra, 2 * ga, 2 * ta])
    e0, (v0r, v0s, _, v0t), _, _ = mod.eval_xc("", r0, spin=0)
    ep, (vpr, vps, _, vpt), _, _ = mod.eval_xc("", _rows(ra, ra, ga, ga, ta, ta), spin=1)
    assert np.allclose(e0, ep, rtol=1e-10)
    assert np.allclose(v0r, vpr[:, 0], rtol=1e-8) and np.allclose(v0t, vpt[:, 0], rtol=1e-8)
    assert np.allclose(v0s, 0.25 * (vps[:, 0] + vps[:, 1] + vps[:, 2]), rtol=1e-8)


def test_c_matches_numpy(gen):
    mod, lib = gen["mod"], gen["lib"]
    rng = np.random.default_rng(3)
    n = 400
    dp = ctypes.POINTER(ctypes.c_double)
    ra, rb, ga, gb, ta, tb = _fields(n, rng, True)
    exc, (vr, vs, _, vt), _, _ = mod.eval_xc("", _rows(ra, rb, ga, gb, ta, tb), spin=1)
    rho = np.ascontiguousarray(np.stack([ra, rb], 1)); sig = np.ascontiguousarray(
        np.stack([(ga ** 2).sum(0), (ga * gb).sum(0), (gb ** 2).sum(0)], 1)); tau = np.ascontiguousarray(np.stack([ta, tb], 1))
    zk, vro, vsi, vta = (np.zeros(n), np.zeros((n, 2)), np.zeros((n, 3)), np.zeros((n, 2)))
    P = lambda a: a.ctypes.data_as(dp)
    lib.titan_pol(ctypes.c_int(n), P(rho), P(sig), P(tau), P(zk), P(vro), P(vsi), P(vta))
    for a, b in ((zk, exc), (vro, vr), (vsi, vs), (vta, vt)):
        assert np.allclose(a, b, rtol=1e-10, atol=1e-13)
    r0 = np.ascontiguousarray(2 * ra); s0 = np.ascontiguousarray(4 * (ga ** 2).sum(0)); t0 = np.ascontiguousarray(2 * ta)
    e0, (v0r, v0s, _, v0t), _, _ = mod.eval_xc("", np.vstack([r0, 2 * ga, t0]), spin=0)
    zk, vro, vsi, vta = (np.zeros(n) for _ in range(4))
    lib.titan_unpol(ctypes.c_int(n), P(r0), P(s0), P(t0), P(zk), P(vro), P(vsi), P(vta))
    for a, b in ((zk, e0), (vro, v0r), (vsi, v0s), (vta, v0t)):
        assert np.allclose(a, b, rtol=1e-10, atol=1e-13)
