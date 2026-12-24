import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from titan_dft.core import config as C
from titan_dft.core import ansatz as A
from titan_dft.core import constraints as K
from titan_dft.fitting import fit_qp
from titan_dft.fitting import scf_refit
from titan_dft.evaluation import fast_gate
from titan_dft.scripts import build

OUT = "/tmp/sweep_results.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
D = build.design()
for spec in sys.argv[1:]:
    t = time.time(); lam2, kmin = (float(x) for x in spec.split(":"))
    for k in C.SWITCHES: C.SWITCHES[k] = True
    C.KAPPA_MIN = kmin
    obj = fit_qp.Objective(D); obj.lam2 = lam2
    c0 = np.zeros(A.N); c0[-1] = kmin
    c, f, duals = fit_qp.solve_scp(obj, K.CutSet(), c0, lam1=1e-3, iters=4, log=lambda m: None)
    cert = all(v["ok"] for v in K.certify_all(c).values())
    mae = scf_refit.mae_split(D, c); g = fast_gate.gate(c)
    res[spec] = dict(gate=g, mae=mae, cert=cert, nparam=int((np.abs(c) > 1e-3).sum()), kappa=float(A.kap(c)), coef={n: float(x) for n, x in zip(A.NAMES, c)})
    json.dump(res, open(OUT, "w"), indent=1)
    m = lambda k, s: (mae[k][s] if k in mae and mae[k][s] is not None else float("nan"))
    print(f"lam2 {lam2:g} kmin {kmin}: He {g['He']:+.1f} H2 {g['H2_MAE']:.1f} H {g['H']:+.2f} | atom {m('atomization','train'):.1f}/{m('atomization','val'):.1f} ip {m('ip','train'):.1f}/{m('ip','val'):.1f} barrier(train) {m('barrier','train'):.1f} ea(val) {m('ea','val'):.1f} nci(val) {m('nci','val'):.2f} | params {res[spec]['nparam']} cert {cert} {time.time()-t:.0f}s", flush=True)
