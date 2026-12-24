import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from titan_dft.data import accdb, split_filter

SPECIES = {
    "s0_hcn": ("min", "H 0 0 -1.065; C 0 0 0; N 0 0 1.153"),
    "s0_hnc": ("min", "H 0 0 -0.99; N 0 0 0; C 0 0 1.169"),
    "s0_ts_hnc_hcn": ("ts", "C 0 0 0; N 0 0 1.18; H 1.15 0 0.75"),
    "s0_hnco": ("min", "H 0.95 0.35 0; N 0 0 0; C 0 0 1.21; O 0 0 2.37"),
    "s0_hocn": ("min", "H 0.95 0.2 0; O 0 0 0; C 0 0 1.27; N 0 0 2.43"),
    "s0_h2co": ("min", "C 0 0 0; O 0 0 1.205; H 0 0.94 -0.59; H 0 -0.94 -0.59"),
    "s0_hcoh": ("min", "C 0 0 0; O 0 0 1.32; H 0.95 0 -0.45; H -0.1 0.9 1.6"),
    "s0_ts_h2co_hcoh": ("ts", "C 0 0 0; O 0 0 1.25; H 0 0.95 -0.55; H 0.75 0.6 0.95"),
    "s0_hno": ("min", "N 0 0 0; O 1.21 0 0; H -0.35 0.95 0"),
    "s0_hon": ("min", "O 0 0 0; N 1.25 0 0; H -0.3 0.9 0"),
    "s0_ts_hno_hon": ("ts", "N 0 0 0; O 1.30 0 0; H 0.65 1.0 0"),
}
TIER_TQ = {"s0_hcn", "s0_hnc", "s0_ts_hnc_hcn", "s0_hno", "s0_hon", "s0_ts_hno_hon"}
REACTIONS = [("S0_iso_hcn_hnc", "isomer", [(-1, "s0_hcn"), (1, "s0_hnc")]),
             ("S0_iso_hnco_hocn", "isomer", [(-1, "s0_hnco"), (1, "s0_hocn")]),
             ("S0_iso_h2co_hcoh", "isomer", [(-1, "s0_h2co"), (1, "s0_hcoh")]),
             ("S0_bh_hnc_to_hcn", "barrier", [(-1, "s0_hnc"), (1, "s0_ts_hnc_hcn")]),
             ("S0_bh_hcn_to_hnc", "barrier", [(-1, "s0_hcn"), (1, "s0_ts_hnc_hcn")]),
             ("S0_bh_h2co_to_hcoh", "barrier", [(-1, "s0_h2co"), (1, "s0_ts_h2co_hcoh")]),
             ("S0_bh_hcoh_to_h2co", "barrier", [(-1, "s0_hcoh"), (1, "s0_ts_h2co_hcoh")]),
             ("S0_iso_hno_hon", "isomer", [(-1, "s0_hno"), (1, "s0_hon")]),
             ("S0_bh_hno_to_hon", "barrier", [(-1, "s0_hno"), (1, "s0_ts_hno_hon")]),
             ("S0_bh_hon_to_hno", "barrier", [(-1, "s0_hon"), (1, "s0_ts_hno_hon")])]
HA2KCAL = 627.5094740631


def parse(geom):
    return [(l.split()[0], [float(x) for x in l.split()[1:4]]) for l in geom.split(";")]


def optimize(name, kind, geom, outdir, log):
    from pyscf import gto, dft
    from pyscf.geomopt.geometric_solver import optimize as gopt
    mol = gto.M(atom=parse(geom), basis="def2-tzvp", verbose=0)
    mf = dft.RKS(mol); mf.xc = "b3lyp"; mf.grids.level = 3; mf.conv_tol = 1e-10
    kw = dict(transition=True, hessian=True) if kind == "ts" else {}
    t = time.time()
    m = gopt(mf, maxsteps=120, **kw)
    mf2 = dft.RKS(m); mf2.xc = "b3lyp"; mf2.grids.level = 3; mf2.conv_tol = 1e-10; mf2.kernel()
    if kind == "ts":
        from pyscf.hessian import thermo
        h = mf2.Hessian().kernel()
        nimag = int(np.sum(thermo.harmonic_analysis(m, h)["freq_wavenumber"].imag > 1.0))
        ok = nimag == 1
    else:
        nimag, ok = 0, True
    xyz = os.path.join(outdir, "geoms", name + ".xyz")
    os.makedirs(os.path.dirname(xyz), exist_ok=True)
    with open(xyz, "w") as f:
        f.write(f"{m.natm}\n0 1\n" + "\n".join(f"{m.atom_symbol(i)} " + " ".join(f"{x:.8f}" for x in m.atom_coord(i) * 0.52917721092) for i in range(m.natm)) + "\n")
    log(f"  {name}: {kind}, imaginary modes {nimag} -> {'ok' if ok else 'REJECT'} ({time.time() - t:.0f}s)")
    return ok


def ccsdt_cbs(sp, tier, log):
    from pyscf import gto, scf, cc
    lo, hi, xl, xh = ("cc-pvtz", "cc-pvqz", 3, 4) if tier == "TQ" else ("cc-pvdz", "cc-pvtz", 2, 3)
    out = {}
    for b in (lo, hi):
        mol = gto.M(atom=list(zip(sp["symbols"], sp["coords"].tolist())), basis=b, verbose=0)
        mf = scf.RHF(mol).run(); m = cc.CCSD(mf)
        m.frozen = sum(x != "H" for x in sp["symbols"])
        m.run(); out[b] = (mf.e_tot, m.e_corr + m.ccsd_t())
    return out[hi][0] + (xh ** 3 * out[hi][1] - xl ** 3 * out[lo][1]) / (xh ** 3 - xl ** 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accdb", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--step", default="all"); ap.add_argument("--budget-s", type=float, default=240)
    a = ap.parse_args()
    t0 = time.time(); log = lambda m: print(m, flush=True)
    os.makedirs(a.out, exist_ok=True)
    stat = os.path.join(a.out, "geom_status.json")
    status = json.load(open(stat)) if os.path.exists(stat) else {}
    if a.step in ("geoms", "all"):
        for n, (kind, g) in SPECIES.items():
            if n in status or time.time() - t0 > a.budget_s: continue
            try:
                status[n] = optimize(n, kind, g, a.out, log)
            except Exception as ex:
                status[n] = False; log(f"  {n}: optimisation failed: {str(ex)[:100]}")
            json.dump(status, open(stat, "w"))
    if a.step in ("filter", "energies", "all") and all(n in status for n in SPECIES):
        gm = split_filter.GMTKNIndex(os.path.join(a.accdb, "Databases", "GMTKN", "GMTKN55"), os.path.join(a.accdb, "Geometries"))
        store = accdb.GeomStore([os.path.join(a.out, "geoms")])
        cands = [dict(name=n, category=c, terms=t, ref=0.0, subset="stage0") for n, c, t in REACTIONS
                 if all(status.get(s) for _, s in t)]
        kept, rep = split_filter.filter_reactions(cands, store, gm)
        json.dump(rep, open(os.path.join(a.out, "stage0_overlap_report.json"), "w"), indent=1)
        log(f"overlap filter: {len(kept)}/{len(cands)} reactions survive; removed: {[(x['name'], x['rule']) for x in rep['removed']]}")
        if a.step in ("energies", "all"):
            ef = os.path.join(a.out, "energies.json")
            E = json.load(open(ef)) if os.path.exists(ef) else {}
            need = sorted({s for r in kept for _, s in r["terms"]})
            for s in need:
                if s in E or time.time() - t0 > a.budget_s: continue
                t = time.time(); E[s] = ccsdt_cbs(store.get(s), 'TQ' if s in TIER_TQ else 'DT', log); json.dump(E, open(ef, "w")); log(f"  CCSD(T)/CBS {s}: {E[s]:.6f} Ha ({time.time() - t:.0f}s)")
            if all(s in E for s in need):
                rx = [dict(name=r["name"], category=r["category"], subset="stage0", terms=r["terms"],
                           ref=sum(nu * E[s] for nu, s in r["terms"]) * HA2KCAL,
                           weight=1.0 if all(s in TIER_TQ for _, s in r["terms"]) else 0.4,
                           source="stage0 FC-CCSD(T)/CBS, B3LYP/def2-TZVP geometry, tier " + ("TQ" if all(s in TIER_TQ for _, s in r["terms"]) else "DT")) for r in kept]
                json.dump(rx, open(os.path.join(a.out, "extra_reactions.json"), "w"), indent=1)
                for r in rx: log(f"  {r['name']:22s} {r['ref']:8.2f} kcal/mol")
                log("wrote extra_reactions.json")


if __name__ == "__main__":
    main()
