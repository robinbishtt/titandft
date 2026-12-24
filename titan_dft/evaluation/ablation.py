import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from titan_dft.core import config as C
from titan_dft.core import ansatz as A
from titan_dft.core import constraints as K
from titan_dft.core import features
from titan_dft.fitting import fit_qp
from titan_dft.fitting import scf_refit
from titan_dft.evaluation import fast_gate
from titan_dft.core import cache_densities as cd

OUT = "/tmp/ablation_results.json"
POOL = os.environ.get("POOL", "/tmp/titan_dft_pool")


def design():
    pool = json.load(open(f"{POOL}/reactions.json"))
    rx = pool["reactions"]
    H = dict(symbols=["H"], coords=np.zeros((1, 3)), charge=0, mult=2)
    rx.append(dict(name="H_atom_scf", terms=[(1.0, "H_norm")], ref=cd.hf_reference(H) * C.HA2KCAL, category="norm_H", subset="norm", split="train"))
    cache = features.Cache(f"{POOL}/cache_r2scan", sorted({s for r in rx for _, s in r["terms"]}))
    return features.Design(cache, rx)


VARIANTS = {
    "B": (False, True, 0.0, "clean pool, old ansatz, all constraints"),
    "C": (False, False, 0.0, "B with alpha-monotonicity off"),
    "D": (True, True, 0.0, "B + alpha=0 correlation branch, kappa free in [0,1]"),
    "E": (True, False, 0.0, "D with alpha-monotonicity off"),
    "F": (True, True, 0.8, "D with kappa forced into [0.8,1] (r2SCAN-like alpha=0 correlation)"),
    "G": (True, True, 0.4, "D with kappa forced into [0.4,1]"),
    "H": (True, True, 0.8, "F with the Fx(q,1)<=1.174 cap off"),
    "I": (True, False, 0.8, "F with monotonicity AND the cap off (capacity probe, no gate)"),
}


def fit(D, kappa, mono, kmin=0.0, iters=4, name_=""):
    for k in C.SWITCHES: C.SWITCHES[k] = True
    C.SWITCHES["monotone"] = mono
    C.SWITCHES["iso_cap"] = name_ not in ("H", "I")
    C.KAPPA_MIN = kmin
    obj = fit_qp.Objective(D)
    free = np.ones(A.N, bool); free[A.N - 1] = kappa
    cs = K.CutSet()
    c0 = np.zeros(A.N); c0[A.N - 1] = kmin
    c, f, duals = fit_qp.solve_scp(obj, cs, c0, lam1=1e-3, free=free, iters=iters, log=lambda m: None)
    cert = {k: bool(v["ok"]) for k, v in K.certify_all(c).items()}
    return c, f, duals, cert


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    D = None
    for name in sys.argv[1:]:
        t = time.time()
        if name == "A":
            m = json.load(open("/tmp/run_real/titan_export/titan_dft.json"))
            c = np.array([m["coefficients"].get(n, 0.0) for n in A.NAMES]); desc = "old fit (27 coef, EA in, 20 NCI rows)"; duals = {}; cert = {}
            D = D or design()
        else:
            D = D or design()
            kappa, mono, kmin, desc = VARIANTS[name]
            c, f, duals, cert = fit(D, kappa, mono, kmin, name_=name)
        mae = scf_refit.mae_split(D, c)
        g = fast_gate.gate(c) if name != "I" else dict(He=float('nan'), H=float('nan'), H2_MAE=float('nan'), H2_by_R=[])
        res[name] = dict(desc=desc, gate=g, mae=mae, kappa=float(A.kap(c)), mono_price=duals.get("x_mon"), cert=cert, coef={n: float(x) for n, x in zip(A.NAMES, c)}, secs=time.time() - t)
        json.dump(res, open(OUT, "w"), indent=1)
        print(name, desc, f"| He {g['He']:+.1f} H2 {g['H2_MAE']:.1f} H {g['H']:+.2f} | " + " ".join(f"{k} {v['train']:.1f}/{(v['val'] if v['val'] is not None else float('nan')):.1f}" for k, v in mae.items() if k in ('atomization', 'ip', 'nci')) + f" | kappa {A.kap(c):.2f} {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
