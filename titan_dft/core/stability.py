import numpy as np

SYSTEMS = (("Be", "Be", 0), ("Li", "Li", 1), ("LiH", "Li 0 0 0; H 0 0 1.5957", 0), ("O", "O", 2), ("H2O", "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", 0))


def scf_screen(c, work="/tmp/titan_screen", basis="def2-tzvp", grid=3, log=print):
    from pyscf import gto, dft
    from titan_dft.fitting import scf_refit
    plug = scf_refit.load_plugin(c, work)
    bad = []
    for name, atom, spin in SYSTEMS:
        mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
        mf = dft.UKS(mol) if spin else dft.RKS(mol)
        plug.apply(mf); mf.grids.level = grid; mf.conv_tol = 1e-8; mf.max_cycle = 100
        try:
            mf.kernel()
            ok = bool(mf.converged) and np.isfinite(mf.e_tot)
        except Exception:
            ok = False
        if not ok:
            bad.append(name)
    log(f"    SCF screen: {'PASS' if not bad else 'FAIL on ' + ', '.join(bad)}")
    return not bad
