import numpy as np
from titan_dft.core import ansatz as A
from titan_dft.core import config as C
from titan_dft.core import constraints as K


def test_zero_vector_is_certified_feasible():
    res = K.certify_all(np.zeros(A.N))
    assert all(r["ok"] for r in res.values()), res


def test_detects_fc_negative_between_lattice_points():
    c = np.zeros(A.N)
    c[A.NX + A.CORR.index((0, 0, 0, 0))] = 1.5
    r = K.certify("c_up", c)
    assert not r["ok"] and r["witness"] is not None
    assert K.violations(c, "c_up", np.array([r["witness"]]), 0.0)[0] > 0


def test_detects_lo_violation_and_monotone():
    c = np.zeros(A.N); c[A.EX_P.index((1, 0))] = 3.0
    assert not K.certify("x_up", c)["ok"]
    c = np.zeros(A.N); c[A.NP_ + 0] = -0.5
    assert not K.certify("x_mon", c)["ok"]


def test_projected_vector_passes_lattice_and_certificate():
    c = K.feasible_start(seed=4, scale=0.4)
    for f in K.families():
        P = K.dense_points(f, np.random.default_rng(0))
        assert K.violations(c, f, P, 0.0).max() <= 1e-7, f
    assert all(r["ok"] for r in K.certify_all(c).values())
    assert np.linalg.norm(c) > 0.05


def test_lattice_leak_is_closed():
    c = np.zeros(A.N)
    ia, ib = A.CORR.index((0, 0, 0, 0)), A.CORR.index((1, 0, 0, 0))
    c[A.NX + ia], c[A.NX + ib] = 3.97, -3.0
    P = np.array([[y, 0, 0, 0] for y in np.linspace(0, 1, 5)])
    assert K.violations(c, "c_up", P, 0.0).max() <= 1e-12
    assert not K.certify("c_up", c)["ok"]
