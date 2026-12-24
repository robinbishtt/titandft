import numpy as np
from pyscf import gto, dft, scf
from titan_dft.core import ansatz as A


def _mol():
    return gto.M(atom="O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47", basis="def2-svp", verbose=0)


def test_tau_convention_is_half_sum_grad_psi_squared():
    mol = _mol()
    mf = scf.RHF(mol); mf.kernel()
    g = dft.Grids(mol); g.level = 2; g.build()
    ni = dft.numint.NumInt()
    ao = ni.eval_ao(mol, g.coords, deriv=1)
    occ = mf.mo_coeff[:, mf.mo_occ > 0]
    psi = ao[0] @ occ
    dpsi = np.einsum("xgm,mi->xgi", ao[1:4], occ)
    tau_manual = 2 * 0.5 * (dpsi ** 2).sum(axis=(0, 2))
    r = ni.eval_rho(mol, ao, mf.make_rdm1(), xctype="MGGA")
    assert np.allclose(r[-1], tau_manual, rtol=1e-10, atol=1e-12)
    rho, sig = r[0], (r[1:4] ** 2).sum(0)
    assert np.all(r[-1] >= sig / (8 * np.maximum(rho, 1e-300)) * (1 - 1e-9) - 1e-14)


def test_hydrogen_atom_is_iso_orbital():
    mol = gto.M(atom="H", spin=1, basis="def2-qzvpp", verbose=0)
    mf = scf.UHF(mol); mf.kernel()
    g = dft.Grids(mol); g.level = 3; g.build()
    ni = dft.numint.NumInt()
    ao = ni.eval_ao(mol, g.coords, deriv=1)
    r = ni.eval_rho(mol, ao, mf.make_rdm1()[0], xctype="MGGA")
    m = r[0] > 1e-8
    tw = (r[1:4] ** 2).sum(0) / (8 * r[0])
    assert np.max(np.abs(r[-1][m] - tw[m]) / (tw[m] + r[-1][m])) < 1e-9


def test_vxc_matrix_is_energy_derivative_rks_uks(gen):
    mod = gen["mod"]
    mol = _mol()
    rng = np.random.default_rng(0)
    hf = scf.RHF(mol); hf.kernel()
    d0 = hf.make_rdm1()
    mf = mod.apply(dft.RKS(mol)); mf.grids.level = 2; mf.grids.build()
    ni = mf._numint
    delta = rng.normal(size=d0.shape) * 0.01; delta = delta + delta.T
    h = 1e-4
    ep = ni.nr_rks(mol, mf.grids, mf.xc, d0 + h * delta)[1]
    em = ni.nr_rks(mol, mf.grids, mf.xc, d0 - h * delta)[1]
    v = ni.nr_rks(mol, mf.grids, mf.xc, d0)[2]
    assert abs((ep - em) / (2 * h) - np.einsum("ij,ij", v, delta)) < 1e-6 * max(1, abs(ep))
    da = d0 / 2 + 0.02 * np.diag(rng.random(d0.shape[0])); db = d0 / 2
    dm = np.array([da, db]); dl = np.array([delta, 0.5 * delta[::-1, ::-1].T + 0.5 * delta])
    ep = ni.nr_uks(mol, mf.grids, mf.xc, dm + h * dl)[1]
    em = ni.nr_uks(mol, mf.grids, mf.xc, dm - h * dl)[1]
    v = ni.nr_uks(mol, mf.grids, mf.xc, dm)[2]
    assert abs((ep - em) / (2 * h) - np.einsum("sij,sij", v, dl)) < 1e-6 * max(1, abs(ep))


def test_rks_equals_uks_for_closed_shell(gen):
    mod = gen["mod"]
    mol = _mol()
    hf = scf.RHF(mol); hf.kernel(); d0 = hf.make_rdm1()
    mf = mod.apply(dft.RKS(mol)); mf.grids.level = 2; mf.grids.build()
    ni = mf._numint
    n1, e1, v1 = ni.nr_rks(mol, mf.grids, mf.xc, d0)
    n2, e2, v2 = ni.nr_uks(mol, mf.grids, mf.xc, np.array([d0 / 2, d0 / 2]))
    assert abs(e1 - e2) < 1e-10 and np.allclose(v1, v2[0], atol=1e-9) and np.allclose(v2[0], v2[1], atol=1e-9)
