import json, os, time
import numpy as np
from titan_dft.core import ansatz as A
from titan_dft.core import config as C
from titan_dft.core import constraints as K
from titan_dft.fitting import fit_qp
from titan_dft.fitting import scf_refit
from titan_dft.core import stability

CATS = ("barrier", "isomer", "nci", "atomization", "ip")


def wtmad(D, c, split="val"):
    e = np.abs(D.errors_kcal(c))
    sub = getattr(D, "subset", np.array([""] * len(e)))
    num = den = 0.0
    for k, sname in sorted(set(zip(D.cat, sub))):
        if k not in CATS:
            continue
        allm = (D.cat == k) & (sub == sname)
        m = allm & (D.val if split == "val" else ~D.val)
        if m.any():
            scale = 56.84 / max(np.abs(D.ref[allm]).mean() * C.HA2KCAL, 1e-6)
            num += m.sum() * scale * e[m].mean(); den += m.sum()
    return num / max(den, 1)


def clean_qp(obj, cs, c0, trust, lam1, free):
    for _ in range(25):
        c, duals = obj.qp(c0, trust, lam1, free, cs)
        if cs.clean(c):
            break
    return c, duals


def run_fit(D, log=print, lam2s=(0.01, 0.03, 0.1), lam1s=(0.0, 0.03)):
    for k in C.SWITCHES: C.SWITCHES[k] = True
    C.KAPPA_MIN = 0.8
    obj = fit_qp.Objective(D); cs = K.CutSet()
    c0 = np.zeros(A.N); c0[-1] = C.KAPPA_MIN
    obj.lam2 = 0.03
    log("  full fit (all 27 coefficients)")
    c1, f1, _ = fit_qp.solve_scp(obj, cs, c0, lam1=0.0, iters=C.SCP_ITERS, log=log)
    table, cands = [], []
    allfree = np.ones(A.N, bool)
    for lam2 in lam2s:
        for lam1 in lam1s:
            obj.lam2 = lam2
            c, _ = clean_qp(obj, cs, c1, 0.5, lam1, allfree)
            n = int((np.abs(c[:-1]) > 1e-3).sum()) + 1
            row = dict(lam2=lam2, lam1=lam1, nparam=n, val_wtmad=wtmad(D, c), train_wtmad=wtmad(D, c, "train"), mae=scf_refit.mae_split(D, c))
            table.append(row); log(f"  L2 {lam2:g} L1 {lam1:g}: {n:2d} params, WTMAD train {row['train_wtmad']:.2f} val {row['val_wtmad']:.2f}")
            cands.append(((round(row["val_wtmad"], 2), n), lam2, lam1, c))
    cands.sort(key=lambda t: t[0])
    best = None
    for key, lam2, lam1, c in cands:
        log(f"  candidate L2 {lam2:g} L1 {lam1:g} (val WTMAD {key[0]}, {key[1]} params): SCF stability screen")
        if stability.scf_screen(c, log=log):
            best = (key, lam2, lam1, c); break
    if best is None:
        raise SystemExit("FAIL: no candidate in the sweep converges in SCF; the correlation/exchange alpha-dependence is too steep")
    _, lam2, lam1, cb = best
    free = np.abs(cb) > 1e-3; free[-1] = True
    obj.lam2 = lam2
    log(f"  selected L2 {lam2:g}, L1 {lam1:g}: {int(free.sum())} active parameters; refit on that support")
    c, f, duals = fit_qp.solve_scp(obj, cs, cb * free, lam1=0.0, free=free, iters=4, trust=0.3, log=log)
    boot = fit_qp.bootstrap(obj, cs, c, free, log=log)
    cert = {k: bool(v["ok"]) for k, v in K.certify_all(c).items()}
    at_bound = [A.NAMES[i] for i in np.where(np.abs(c) >= C.COEF_BOUND - 1e-6)[0]]
    return dict(c=c, free=free, lam2=lam2, lam1=lam1, table=table, duals=duals, boot=boot, cert=cert, at_bound=at_bound,
                mae=scf_refit.mae_split(D, c), val_wtmad=wtmad(D, c), train_wtmad=wtmad(D, c, "train"))
