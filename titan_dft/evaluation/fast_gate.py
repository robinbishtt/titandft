import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from pyscf import gto, dft, scf, fci
from titan_dft.fitting import scf_refit

REF = os.environ.get("GATE_REF", "/tmp/gate_ref.json")
RS = [0.6, 0.74, 1.0, 1.5, 2.5]
HE_EXACT = -2.90372437703


def _mf(mol, xc, plug=None, broken=False):
    mf = dft.UKS(mol) if (mol.spin or broken) else dft.RKS(mol)
    mf.grids.level = 4; mf.conv_tol = 1e-9; mf.max_cycle = 150
    if plug is not None: plug.apply(mf)
    else: mf.xc = xc
    if broken:
        dm = np.array(mf.get_init_guess()); sl = mol.aoslice_by_atom()
        dm[0][sl[1][2]:sl[1][3], :] = 0; dm[0][:, sl[1][2]:sl[1][3]] = 0
        dm[1][sl[0][2]:sl[0][3], :] = 0; dm[1][:, sl[0][2]:sl[0][3]] = 0
        mf.kernel(dm * 2)
    else:
        mf.kernel()
    if not mf.converged or not np.isfinite(mf.e_tot):
        raise RuntimeError(f"SCF not converged: {xc} {mol.atom_symbol(0)}")
    return mf.e_tot


def _suite(xc, plug=None):
    out = {}
    out["He"] = _mf(gto.M(atom="He", basis="def2-qzvpp", verbose=0), xc, plug)
    out["H"] = _mf(gto.M(atom="H", basis="def2-qzvpp", spin=1, verbose=0), xc, plug)
    out["H2"] = [_mf(gto.M(atom=f"H 0 0 0; H 0 0 {R}", basis="def2-qzvpp", verbose=0), xc, plug, broken=R > 1.2) for R in RS]
    return out


def references():
    if os.path.exists(REF):
        return json.load(open(REF))
    ref = {"pbe": _suite("pbe"), "r2scan": _suite("r2scan")}
    mh = gto.M(atom="H", basis="def2-qzvpp", spin=1, verbose=0)
    ref["H_exact"] = float(scf.UHF(mh).run().e_tot)
    ref["H2_fci"] = []
    for R in RS:
        mol = gto.M(atom=f"H 0 0 0; H 0 0 {R}", basis="def2-qzvpp", verbose=0)
        ref["H2_fci"].append(float(fci.FCI(scf.RHF(mol).run()).kernel()[0]))
    json.dump(ref, open(REF, "w"))
    return ref


def summarize(s, ref):
    h2 = (np.array(s["H2"]) - np.array(ref["H2_fci"])) * 1e3
    return dict(He=(s["He"] - HE_EXACT) * 1e3, H=(s["H"] - ref["H_exact"]) * 1e3, H2_MAE=float(np.mean(np.abs(h2))), H2_by_R=[round(float(x), 1) for x in h2])


def gate(c, work="/tmp/gate_plugin"):
    ref = references()
    plug = scf_refit.load_plugin(c, work)
    return summarize(_suite("titan", plug), ref)


def baseline():
    ref = references()
    return {k: summarize(ref[k], ref) for k in ("pbe", "r2scan")}


if __name__ == "__main__":
    t = time.time(); print(json.dumps(baseline(), indent=1), f"{time.time() - t:.0f}s")
