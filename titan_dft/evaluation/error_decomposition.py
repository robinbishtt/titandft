import os, sys, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from pyscf import gto, dft, scf, fci
from pyscf.dft import libxc
from titan_dft.core import ansatz as A
from titan_dft.core.config import CX
K = 627.5094740631


def load(path):
    m = json.load(open(path)); return np.array([m['coefficients'][n] for n in A.NAMES])


def libxc_rows(rho, sig, tau_spin_sum):
    g = np.sqrt(sig) / 2
    row = np.vstack([rho / 2, g, 0 * g, 0 * g, tau_spin_sum / 2])
    return (row, row)


def parts(c, rho, sig):
    tw = sig / (8 * rho)
    cx, cq = A.split(c)
    ra = rho / 2
    ex = 2 * A.ex_density(ra, sig / 4, tw / 2 * 1.0 / 1.0 * 0 + sig / (16 * rho), cx)
    ec = A.corr_density(ra, ra, sig, tw, cq, A.kap(c))
    return ex, ec


def r2scan_parts(rho, sig):
    tw = sig / (8 * rho)
    r = libxc_rows(rho, sig, tw)
    ex = libxc.eval_xc('MGGA_X_R2SCAN,', r, spin=1)[0] * rho
    ec = libxc.eval_xc(',MGGA_C_R2SCAN', r, spin=1)[0] * rho
    return ex, ec


def pbe_parts(rho, sig):
    r = np.vstack([rho / 2, np.sqrt(sig) / 2, 0 * rho, 0 * rho])
    return (libxc.eval_xc('GGA_X_PBE,', (r, r), spin=1)[0] * rho, libxc.eval_xc(',GGA_C_PBE', (r, r), spin=1)[0] * rho)


def system(atom):
    mol = gto.M(atom=atom, basis='def2-qzvpp', verbose=0)
    mf = scf.RHF(mol).run(); ci = fci.FCI(mf); e, v = ci.kernel()
    dm = mf.mo_coeff @ ci.make_rdm1(v, mol.nao, mol.nelec) @ mf.mo_coeff.T
    g = dft.Grids(mol); g.level = 5; g.build(); ni = dft.numint.NumInt()
    ao = ni.eval_ao(mol, g.coords, deriv=1); r = ni.eval_rho(mol, ao, dm, xctype='GGA')
    m = r[0] > 1e-10
    rho, sig, w = r[0][m], (r[1:4] ** 2).sum(0)[m], g.weights[m]
    J = 0.5 * np.einsum('ij,ji', scf.hf.RHF(mol).get_j(mol, dm), dm)
    TW = np.sum(w * sig / (8 * rho)); Ene = np.einsum('ij,ji', mol.intor('int1e_nuc'), dm)
    Exc = e - (TW + Ene + J + mol.energy_nuc()); Ex = -J / 2
    return rho, sig, w, Ex, Exc - Ex


if __name__ == '__main__':
    c = load(sys.argv[1])
    print("== error decomposition on FCI densities (mHa; model - exact), alpha = 0, zeta = 0")
    for name, atom in (("He", "He 0 0 0"), ("H2 0.74", "H 0 0 0; H 0 0 0.74"), ("H2 1.5", "H 0 0 0; H 0 0 1.5"), ("H2 2.5", "H 0 0 0; H 0 0 2.5")):
        rho, sig, w, Ex, Ec = system(atom)
        out = []
        for lab, fn in (("titan", lambda: parts(c, rho, sig)), ("r2SCAN", lambda: r2scan_parts(rho, sig)), ("PBE", lambda: pbe_parts(rho, sig))):
            ex, ec = fn(); out.append(f"{lab}: dEx {1e3*(np.sum(w*ex)-Ex):+7.2f} dEc {1e3*(np.sum(w*ec)-Ec):+7.2f} tot {1e3*(np.sum(w*(ex+ec))-Ex-Ec):+7.2f}")
        print(f"{name:8s} exact Ex {Ex:.4f} Ec {Ec:.4f} | " + " | ".join(out))
    print("\n== Fx(s, alpha=0): titan vs r2SCAN vs PBE (rho = 1, spin-unpolarised)")
    s = np.array([0.0001, .25, .5, 1, 1.5, 2, 3, 4, 5.0]); rho = np.ones_like(s)
    sig = 4 * (3 * np.pi ** 2) ** (2 / 3) * rho ** (8 / 3) * s ** 2
    ex_t, ec_t = parts(c, rho, sig); ex_r, ec_r = r2scan_parts(rho, sig); ex_p, ec_p = pbe_parts(rho, sig)
    f = lambda e: e / (-CX * rho ** (4 / 3))
    print("s      ", " ".join(f"{x:6.2f}" for x in s)); print("titan  ", " ".join(f"{x:6.3f}" for x in f(ex_t)))
    print("r2SCAN ", " ".join(f"{x:6.3f}" for x in f(ex_r))); print("PBE    ", " ".join(f"{x:6.3f}" for x in f(ex_p)))
    print("\n== Fc(rs, s, alpha=0, zeta=0) = e_c / (rho eps_PW92)")
    for rs in (0.3, 1.0, 2.0, 5.0):
        rho = np.full_like(s, 3 / (4 * np.pi * rs ** 3)); kf = (3 * np.pi ** 2 * rho) ** (1 / 3)
        sig = 4 * kf ** 2 * rho ** 2 * s ** 2
        e0 = A.eps_pw92(rs, 0.0) * rho
        et = parts(c, rho, sig)[1]; er = r2scan_parts(rho, sig)[1]; ep = pbe_parts(rho, sig)[1]
        print(f"rs={rs}: s  " + " ".join(f"{x:6.2f}" for x in s))
        print("   titan  " + " ".join(f"{x:6.3f}" for x in et / e0)); print("   r2SCAN " + " ".join(f"{x:6.3f}" for x in er / e0)); print("   PBE    " + " ".join(f"{x:6.3f}" for x in ep / e0))
