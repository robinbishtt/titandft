import argparse, json, os, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accdb", default="/kaggle/working/ACCDB"); ap.add_argument("--work", default="/kaggle/working/titan_run")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--cache-budget-min", type=float, default=0, help="0 = no time limit (default). Only set this if you want to stop early.")
    ap.add_argument("--scf-refits", type=int, default=0)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--rebuild-pool", action="store_true")
    a = ap.parse_args()
    from titan_dft.core import config as C
    if a.smoke:
        C.BASIS, C.GRID_LEVEL, C.BOOTSTRAPS, C.SCP_ITERS = "def2-svp", 2, 4, 2
    t0 = time.time(); log = lambda m: print(f"[{(time.time() - t0) / 60:6.1f} min] {m}", flush=True)
    os.makedirs(a.work, exist_ok=True)
    if not os.path.isdir(os.path.join(a.accdb, "Databases")):
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/peverati/ACCDB", a.accdb])
    from titan_dft.core import ansatz as A
    from titan_dft.core import features
    from titan_dft.fitting import fit_qp
    from titan_dft.fitting import fit_stage
    from titan_dft.core import cache_densities as cd
    from titan_dft.core import export
    from titan_dft.fitting import scf_refit
    from titan_dft.data import reaction_pool, accdb

    rj = os.path.join(a.work, "reactions.json")
    if a.rebuild_pool or not os.path.exists(rj):
        log("stage 1: pool (S1 / R0*, EA13 validation-only, <=400 AOs)")
        reaction_pool.build(a.accdb, a.work)
    pool = json.load(open(rj)); rx = pool["reactions"]; nao = pool["nao"]
    if a.smoke:
        keep = []
        for cat in ("barrier", "isomer", "nci", "atomization", "ip", "ea"):
            sub = sorted([r for r in rx if r["category"] == cat and max(nao.get(s.split("@")[0], 999) for _, s in r["terms"]) <= 110], key=lambda r: len(r["terms"]))
            keep += [r for r in sub if r["split"] == "train"][:4] + [r for r in sub if r["split"] == "val"][:2]
        rx = keep
    H = dict(symbols=["H"], coords=np.zeros((1, 3)), charge=0, mult=2)
    rx = rx + [dict(name="H_atom_scf", terms=[(1.0, "H_norm")], ref=cd.hf_reference(H) * C.HA2KCAL, category="norm_H", subset="norm", split="train")]
    species = sorted({s for r in rx for _, s in r["terms"]})
    log(f"pool counts (train/val): " + ", ".join(f"{c} {sum(r['category'] == c and r['split'] == 'train' for r in rx)}/{sum(r['category'] == c and r['split'] == 'val' for r in rx)}" for c in ("barrier", "isomer", "nci", "atomization", "ip", "ea")) + f" | species {len(species)}")

    log("stage 2: r2SCAN densities")
    cdir = os.path.join(a.work, "cache_r2scan")
    left, fails = cd.cache_parallel(species, [os.path.join(a.accdb, "Geometries")], cdir, nao, a.jobs, a.cache_budget_min * 60 if a.cache_budget_min > 0 else float('inf'), log=log)
    if len(left) > len(fails):
        log("caching incomplete (budget reached): rerun the same command to continue"); sys.exit(3)
    cache = features.Cache(cdir, species, jobs=a.jobs)
    D = features.Design(cache, rx)
    e = (D.S @ np.array([cache.d[n]["e_tot"] for n in cache.names]) - D.ref) * C.HA2KCAL
    base = {str(k): dict(train=float(np.abs(e[(D.cat == k) & ~D.val]).mean()) if ((D.cat == k) & ~D.val).any() else None,
                         val=float(np.abs(e[(D.cat == k) & D.val]).mean()) if ((D.cat == k) & D.val).any() else None) for k in sorted(set(D.cat))}
    log(f"r2SCAN MAE train/val (kcal/mol): {base}; rows dropped (SCF failures): {D.dropped}")

    ck = os.path.join(a.work, "fit.npz")
    log("stage 3: constrained fit + pruning sweep (selection on validation only)")
    res = fit_stage.run_fit(D, log=log)
    np.savez(ck, c=res["c"], free=res["free"])
    json.dump(dict(table=res["table"], mae=res["mae"], r2scan=base, lam2=res["lam2"], lam1=res["lam1"], cert=res["cert"], at_bound=res["at_bound"],
                   duals=res["duals"]), open(os.path.join(a.work, "fit_report.json"), "w"), indent=1, default=float)
    log(f"fit: {int(res['free'].sum())} parameters, val WTMAD {res['val_wtmad']:.2f}, certificates {res['cert']}, coefficients at bound: {res['at_bound']}")
    if res["at_bound"] or not all(res["cert"].values()):
        raise SystemExit("FAIL: certificate or bound problem")
    c = res["c"]
    for k in range(1, a.scf_refits + 1):
        log(f"stage 4.{k}: SCF refit"); c, info = scf_refit.refit_round(c, res["free"], k, species, accdb.GeomStore(os.path.join(a.accdb, "Geometries"), extra={"H_norm": H}), rx, a.work, nao=nao, jobs=a.jobs, log=log, lam2=res["lam2"])

    log("stage 5: export plugin + C, then sanity gate")
    out = os.path.join(a.work, "titan_export")
    export.export(c, out, dict(fit_report=os.path.join(a.work, "fit_report.json"), r2scan_mae=base, basis=C.BASIS, grid=C.GRID_LEVEL,
                               support=[A.NAMES[i] for i in np.where(res["free"])[0]], bootstrap_certified=res["boot"]["certified_fraction"],
                               bootstrap_sd={n: float(x) for n, x in zip(A.NAMES, res["boot"]["sd"])},
                               pool_report_sha256=accdb.sha256_file(os.path.join(a.work, "pool_report.json"))), log=log)
    subprocess.check_call([sys.executable, os.path.join(HERE, "sanity_gate.py"), "--plugin", out, "--accdb", a.accdb] + (["--quick"] if a.smoke else []))
    cache.close(); log("done")


if __name__ == "__main__":
    main()
