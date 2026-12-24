import numpy as np
import pytest
from titan_dft.core import ansatz as A
from titan_dft.core.config import MU, GAMMA
from titan_dft.tests.conftest import feasible_random_c


def test_pw92_matches_libxc():
    from pyscf.dft import libxc
    rs = np.array([0.3, 1.0, 2.5, 6.0, 20.0])
    for z in (0.0, 0.4, 1.0):
        rho = 3 / (4 * np.pi * rs ** 3)
        ra, rb = rho * (1 + z) / 2, rho * (1 - z) / 2
        ref = libxc.eval_xc(",LDA_C_PW_MOD", (np.maximum(ra, 1e-300), np.maximum(rb, 1e-300)), spin=1)[0]
        assert np.allclose(A.eps_pw92(rs, z), ref, rtol=1e-8, atol=1e-12), z


def test_ueg_limit_and_fx():
    rho = np.array([0.01, 0.3, 2.0]); c = feasible_random_c()
    cx, cq = A.split(c)
    tu = 0.3 * (3 * np.pi ** 2) ** (2 / 3) * rho ** (5 / 3)
    e = 2 * A.ex_density(rho / 2, 0 * rho, tu / 2, cx)
    assert np.allclose(e, -A.CX * rho ** (4 / 3), rtol=1e-9)
    ec = A.corr_density(rho / 2, rho / 2, 0 * rho, tu, cq)
    assert np.allclose(ec / rho, A.eps_pw92((3 / (4 * np.pi * rho)) ** (1 / 3), 0.0), rtol=1e-9)


def test_gea_exchange_and_correlation():
    c = feasible_random_c(); cx, cq = A.split(c)
    p = np.array([1e-4, 1e-5]); q = p / (1 + p)
    assert np.allclose((A.fx(q, 0 * q, cx) - 1) / p, MU, rtol=2e-3)
    for rs, z in ((0.5, 0.0), (2.0, 0.0), (4.0, 0.5)):
        for t2 in (1e-4, 1e-5):
            rho = 3 / (4 * np.pi * rs ** 3); ra, rb = rho * (1 + z) / 2, rho * (1 - z) / 2
            phi = 0.5 * ((1 + z) ** (2 / 3) + (1 - z) ** (2 / 3))
            kf = (3 * np.pi ** 2 * rho) ** (1 / 3); ks2 = 4 * kf / np.pi
            sig = t2 * 4 * phi ** 2 * ks2 * rho ** 2
            ds = 0.5 * ((1 + z) ** (5 / 3) + (1 - z) ** (5 / 3))
            tau = 0.3 * (3 * np.pi ** 2) ** (2 / 3) * rho ** (5 / 3) * ds + sig / (8 * rho)
            e = A.corr_density(np.array([ra]), np.array([rb]), np.array([sig]), np.array([tau]), cq)[0]
            e0 = rho * A.eps_pw92(rs, z)
            beta = 0.066725 * (1 + 0.1 * rs) / (1 + 0.1778 * rs)
            assert abs((e - e0) / rho / (beta * phi ** 3 * t2) - 1) < 5e-3, (rs, z, t2)


def _hydrogenic_1s(z=1.0, n=40001, rmax=40.0):
    r = np.linspace(1e-6, rmax / z, n)
    rho = z ** 3 / np.pi * np.exp(-2 * z * r)
    sig = (2 * z * rho) ** 2
    return r, rho, sig, sig / (8 * rho)


def test_one_electron_correlation_exactly_zero():
    cx, cq = A.split(feasible_random_c(3, 0.3))
    r, rho, sig, tau = _hydrogenic_1s()
    e = A.corr_density(rho, 0 * rho + 1e-300, sig, tau, cq)
    assert np.max(np.abs(e)) < 1e-12 * np.max(rho)


def test_exchange_coordinate_scaling():
    cx, _ = A.split(feasible_random_c(5, 0.2))
    vals = []
    for z in (1.0, 3.0):
        r, rho, sig, tau = _hydrogenic_1s(z)
        vals.append(np.trapezoid(4 * np.pi * r ** 2 * A.ex_density(rho, sig, tau, cx), r))
    assert abs(vals[1] / vals[0] - 3.0) < 1e-6


def test_high_density_limit_is_finite():
    from titan_dft.core.constraints import feasible_start
    c = feasible_start()
    cx, cq = A.split(c)
    out = []
    for lam in (1e1, 1e2, 1e3, 1e4):
        r = np.linspace(1e-9, 40 / lam, 200001)
        zeta = 1.6875 * lam
        rho_s = zeta ** 3 / np.pi * np.exp(-2 * zeta * r)
        sig = (2 * zeta * rho_s) ** 2
        tau = sig / (8 * rho_s)
        e = A.corr_density(rho_s, rho_s, 4 * sig, 2 * tau, cq)
        out.append(np.trapezoid(4 * np.pi * r ** 2 * e, r))
    out = np.array(out)
    assert np.all(np.isfinite(out)) and out[-1] < 0
    assert abs(out[-1] - out[-2]) < 0.02 * abs(out[-1]), out


def test_alpha0_branch_matches_r2scan_at_s0():
    from pyscf.dft import libxc
    cq = np.zeros(A.NC)
    for rs in (0.5, 1.0, 3.0):
        rho = np.array([3 / (4 * np.pi * rs ** 3)]); sig = rho * 1e-12; tw = sig / (8 * rho)
        e = A.corr_density(rho / 2, rho / 2, sig, tw, cq, 1.0)[0] / rho[0]
        row = np.vstack([rho / 2, np.sqrt(sig) / 2, 0 * rho, 0 * rho, tw / 2])
        ref = libxc.eval_xc(",MGGA_C_R2SCAN", (row, row), spin=1)[0][0]
        assert abs(e - ref) < 2e-3 * abs(ref), (rs, e, ref)


def test_mix_weight_bounds_and_gea_safety():
    w = np.linspace(-1, 1, 201)
    F = A.mix(w)
    assert F.min() >= -1e-15 and F.max() <= 1 + 1e-15 and abs(A.mix(np.array(1.0)) - 1) < 1e-15 and A.mix(np.array(0.0)) == 0
    assert abs(A.mix(np.array(1e-3))) < 1e-6
