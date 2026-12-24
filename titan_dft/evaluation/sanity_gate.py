import argparse
import importlib.util
import json
import os
import sys
import time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pyscf import gto, dft, scf, fci, cc

K = 627.5094740631
RES = []


def report(name, status, detail):
    RES.append(dict(name=name, status=status, detail=detail))
    print(f"{status:5s} {name}: {detail}", flush=True)


def load(pdir):
    spec = importlib.util.spec_from_file_location("titan_pyscf", os.path.join(pdir, "titan_pyscf.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m, json.load(open(os.path.join(pdir, "titan_dft.json")))


def mol_of(atom, basis, spin=0, charge=0):
    return gto.M(atom=atom, basis=basis, spin=spin, charge=charge, verbose=0)


def mf_for(mol, xc, plug, grid, unrestricted=None):
    uks = bool(mol.spin) if unrestricted is None else unrestricted
    mf = dft.UKS(mol) if uks else dft.RKS(mol)
    mf.grids.level = grid; mf.conv_tol = 1e-9; mf.max_cycle = 150
    if xc == "titan": plug.apply(mf)
    else: mf.xc = xc
    return mf


class SCFNotConverged(RuntimeError):
    pass


def _check(mf, label):
    if not mf.converged or not np.isfinite(mf.e_tot):
        raise SCFNotConverged(label)


def energy(mol, xc, plug, grid=4, broken=False):
    mf = mf_for(mol, xc, plug, grid, True if broken else None)
    if broken:
        dm = np.array(mf.get_init_guess())
        sl = mol.aoslice_by_atom()
        dm[0][sl[1][2]:sl[1][3], :] = 0; dm[0][:, sl[1][2]:sl[1][3]] = 0
        dm[1][sl[0][2]:sl[0][3], :] = 0; dm[1][:, sl[0][2]:sl[0][3]] = 0
        mf.kernel(dm * 2)
    else:
        mf.kernel()
    _check(mf, f"{xc} {mol.atom_symbol(0)}...")
    return mf.e_tot, mf


FUNCS = ("pbe", "r2scan", "titan")


def run3(mol, plug, grid=4, broken=False):
    return {x: energy(mol, x, plug, grid, broken)[0] for x in FUNCS}


def rel(status_ok, status_warn):
    return "PASS" if status_ok else ("WARN" if status_warn else "FAIL")


def gate_h_he(plug, c):
    from titan_dft.core import ansatz as A
    mol = mol_of("H", "def2-qzvpp", 1)
    eh = scf.UHF(mol).run().e_tot
    e = run3(mol, plug)
    dE = (e["titan"] - eh) * 1e3
    mf = mf_for(mol, "titan", plug, 4); mf.kernel(); _check(mf, "titan H atom")
    ni = dft.numint.NumInt(); dm = mf.make_rdm1()
    ao = ni.eval_ao(mol, mf.grids.coords, deriv=1)
    r = ni.eval_rho(mol, ao, dm[0], xctype="MGGA", with_lapl=False); m = r[0] > 1e-10
    sig = (r[1:4] ** 2).sum(0)
    ec = (mf.grids.weights[m] * A.corr_density(r[0][m], 1e-300 + 0 * r[0][m], sig[m], r[4][m], A.split(c)[1], A.kap(c))).sum()
    report("H atom SCF energy", rel(abs(dE) < 0.3, abs(dE) < 1.0),
           f"titan {dE:+.3f} mHa from exact in basis (PBE {(e['pbe'] - eh) * 1e3:+.2f}, r2SCAN {(e['r2scan'] - eh) * 1e3:+.2f})")
    report("H atom E_c", rel(abs(ec) < 1e-9, abs(ec) < 1e-6), f"E_c = {ec:.2e} Ha (exact 0)")
    mol = mol_of("He", "def2-qzvpp")
    e = run3(mol, plug); ex = -2.90372437703
    err = {k: (v - ex) * 1e3 for k, v in e.items()}
    report("He total energy", rel(abs(err["titan"]) <= max(abs(err["r2scan"]), 2.0), abs(err["titan"]) <= max(abs(err["pbe"]), 3.0)),
           "errors mHa: " + ", ".join(f"{k} {v:+.2f}" for k, v in err.items()))


def gate_h2(plug, quick):
    Rs = [0.6, 0.74, 1.0, 1.5, 2.5] + ([] if quick else [5.0])
    err = {x: [] for x in FUNCS}
    for R in Rs:
        mol = mol_of(f"H 0 0 0; H 0 0 {R}", "def2-qzvpp")
        mf = scf.RHF(mol).run(); ef = fci.FCI(mf).kernel()[0]
        e = run3(mol, plug, broken=R > 1.2)
        for x in FUNCS: err[x].append((e[x] - ef) * 1e3)
    mae = {x: float(np.mean(np.abs(err[x]))) for x in FUNCS}
    report("H2 dissociation vs FCI", rel(mae["titan"] <= 1.5 * mae["r2scan"] + 1.0, mae["titan"] <= mae["pbe"] + 1.0),
           f"MAE mHa over R={Rs}: " + ", ".join(f"{k} {v:.2f}" for k, v in mae.items())
           + " | titan by R: " + ", ".join(f"{v:+.1f}" for v in err["titan"]))


def w4_ref(accdb, species, fallback):
    p = os.path.join(accdb or "", "Databases", "GMTKN", "GMTKN55", "DatasetEval_kcal.csv")
    if os.path.isfile(p):
        from titan_dft.data import accdb as ad
        for r in ad.read_eval_csv(p):
            if r["name"].startswith("W4-11") and [s for _, s in r["terms"]][0] == species:
                return r["ref"], "W4-11 (ACCDB)"
    return fallback, "approximate literature value"


def gate_tae(plug, accdb):
    atoms = {"H": ("H", 1), "O": ("O", 2), "F": ("F", 1)}
    mols = {"HF": ("H 0 0 0; F 0 0 0.9169", {"H": 1, "F": 1}, "W4-11_hf", 141.6),
            "H2O": ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", {"H": 2, "O": 1}, "W4-11_h2o", 232.2)}
    ea = {k: run3(mol_of(k, "def2-tzvpp", s), plug) for k, (_, s) in atoms.items()}
    for name, (geom, comp, sp, fb) in mols.items():
        em = run3(mol_of(geom, "def2-tzvpp"), plug)
        ref, src = w4_ref(accdb, sp, fb)
        err = {x: sum(n * ea[a][x] for a, n in comp.items()) * K - em[x] * K - ref for x in FUNCS}
        report(f"{name} atomization (diagnostic only, never used for tuning)",
               rel(abs(err["titan"]) <= max(abs(err["r2scan"]), 3.0), abs(err["titan"]) <= max(abs(err["pbe"]), 6.0)),
               f"error kcal/mol vs {src} {ref:.1f}: " + ", ".join(f"{k} {v:+.1f}" for k, v in err.items()))


def gate_bounds(c):
    from titan_dft.core import constraints as Kc
    cert = Kc.certify_all(c)
    ok = all(r["ok"] for r in cert.values())
    rng = np.random.default_rng(5)
    worst = max(float(Kc.violations(c, f, Kc.dense_points(f, rng, n=1000000), 0.0).max()) for f in Kc.families())
    report("certified Fx/Fc bounds", "PASS" if ok and worst <= 1e-7 else "FAIL",
           f"Bernstein certificates {', '.join(f + ':' + ('ok' if r['ok'] else 'FAIL') for f, r in cert.items())}; "
           f"worst dense violation {worst:.1e} (1e6 pts per family + 801x801 exchange lattice)")


def gate_speed(plug):
    mol = gto.M(atom="C 0 0 0; C 1.52 0 0; O 2.0 1.33 0; H -0.4 1 0; H -0.4 -0.5 0.9; H -0.4 -0.5 -0.9; H 1.9 -0.5 0.9; H 1.9 -0.5 -0.9; H 2.95 1.3 0",
                basis="def2-tzvpp", verbose=0)
    dm = scf.RHF(mol).run().make_rdm1()
    t = {}
    for x in ("r2scan", "titan"):
        mf = mf_for(mol, x, plug, 4); mf.grids.build()
        mf._numint.nr_rks(mol, mf.grids, mf.xc, dm)
        t0 = time.time()
        for _ in range(2): mf._numint.nr_rks(mol, mf.grids, mf.xc, dm)
        t[x] = (time.time() - t0) / 2
    ratio = t["titan"] / t["r2scan"]
    report("XC build time vs r2SCAN", "PASS" if ratio <= 1.3 else ("WARN" if ratio <= 1.6 else "FAIL"),
           f"ethanol def2-tzvpp grid 4: r2SCAN {t['r2scan']:.2f}s, titan {t['titan']:.2f}s, ratio {ratio:.2f} (limit 1.3)")


def gate_parity(plug):
    mol = mol_of("O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47", "def2-svp")
    a = energy(mol, "titan", plug, 3)[0]
    mf = mf_for(mol, "titan", plug, 3, True); mf.kernel()
    report("RKS equals UKS (closed shell)", "PASS" if abs(a - mf.e_tot) < 1e-7 else "FAIL", f"|dE| = {abs(a - mf.e_tot):.1e} Ha")


DIP = {"CO": ("C 0 0 0; O 0 0 1.128", 0.1098, 0, 0), "LiH": ("Li 0 0 0; H 0 0 1.5957", 5.882, 0, 0),
       "HF": ("H 0 0 0; F 0 0 0.9168", 1.826, 0, 0),
       "H2O": ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", 1.855, 0, 0),
       "NH3": ("N 0 0 0.1160; H 0 0.9377 -0.2707; H 0.8121 -0.4689 -0.2707; H -0.8121 -0.4689 -0.2707", 1.472, 0, 0)}


def gate_dipoles(plug):
    err = {x: {} for x in FUNCS}
    for n, (g, ref, s, q) in DIP.items():
        mol = mol_of(g, "aug-cc-pvtz", s, q)
        for x in FUNCS:
            mf = mf_for(mol, x, plug, 4); mf.kernel(); _check(mf, f"{x} {n}")
            err[x][n] = float(np.linalg.norm(mf.dip_moment(verbose=0, unit="Debye")) - ref)
    summ = "; ".join(f"{x}: " + " ".join(f"{n} {v:+.3f}" for n, v in err[x].items()) for x in FUNCS)
    report("dipole errors vs experiment (report only, D)", "INFO", summ + "  [experimental values include ~0.02 D vibrational effects]")


def gate_density(plug):
    out = {}
    for name, atom, spin in (("He", "He", 0), ("Be", "Be", 0)):
        mol = mol_of(atom, "cc-pvtz", spin)
        hf = scf.RHF(mol).run()
        if name == "He":
            ci = fci.FCI(hf); e, v = ci.kernel(); dm = hf.mo_coeff @ ci.make_rdm1(v, mol.nao, mol.nelec) @ hf.mo_coeff.T
        else:
            ccs = cc.CCSD(hf).run(); ccs.solve_lambda()
            dm = hf.mo_coeff @ ccs.make_rdm1() @ hf.mo_coeff.T
        g = dft.Grids(mol); g.level = 5; g.build(); ni = dft.numint.NumInt()
        ao = ni.eval_ao(mol, g.coords, deriv=0); ref = ni.eval_rho(mol, ao, dm, xctype="LDA")
        out[name] = {}
        for x in FUNCS:
            mf = mf_for(mol, x, plug, 5); mf.kernel(); _check(mf, f"{x} {name}")
            rho = ni.eval_rho(mol, ao, mf.make_rdm1(), xctype="LDA")
            out[name][x] = float(np.sum(g.weights * np.abs(rho - ref)))
    report("atomic density L1 error vs FCI/CCSD (report only)", "INFO",
           "; ".join(f"{n}: " + " ".join(f"{x} {v:.4f}" for x, v in d.items()) for n, d in out.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plugin", required=True); ap.add_argument("--accdb", default=None)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    plug, meta = load(a.plugin)
    from titan_dft.core import ansatz as A
    c = np.array([meta["coefficients"][n] for n in A.NAMES])
    t0 = time.time()
    def run(fn, *args):
        try:
            fn(*args)
        except SCFNotConverged as ex:
            report(fn.__name__, "FAIL", f"SCF did not converge ({ex}); numbers from unconverged runs are never reported")
    run(gate_bounds, c); run(gate_parity, plug); run(gate_h_he, plug, c); run(gate_h2, plug, a.quick); run(gate_speed, plug)
    if not a.quick:
        run(gate_tae, plug, a.accdb); run(gate_dipoles, plug); run(gate_density, plug)
    print(f"gate finished in {time.time() - t0:.0f}s")
    json.dump(RES, open(os.path.join(a.plugin, "gate_report.json"), "w"), indent=1)
    sys.exit(1 if any(r["status"] == "FAIL" for r in RES) else 0)


if __name__ == "__main__":
    main()
