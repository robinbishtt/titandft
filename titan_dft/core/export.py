import ctypes
import json
import os
import subprocess
import numpy as np
from titan_dft.core import ansatz as A
from titan_dft.core import codegen
from titan_dft.core import constraints as K
from titan_dft.core import config as C


def export(c, outdir, info, log=print):
    os.makedirs(outdir, exist_ok=True)
    g = codegen.generate(c)
    py, cf = os.path.join(outdir, "titan_pyscf.py"), os.path.join(outdir, "titan_xc.c")
    open(py, "w").write(g["py"]); open(cf, "w").write(g["c"])
    so = os.path.join(outdir, "libtitan_dft.so")
    subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so, cf, "-lm"])
    parity = c_parity(py, so)
    cert = {f: dict(ok=bool(r["ok"]), lower_bound=r["lower"]) for f, r in K.certify_all(c).items()}
    meta = dict(coefficients={n: float(x) for n, x in zip(A.NAMES, c)}, coefficient_sha256=g["sha"],
                certificates=cert, c_vs_numpy_max_rel_diff=parity, constraint_switches=C.SWITCHES, **info)
    json.dump(meta, open(os.path.join(outdir, "titan_dft.json"), "w"), indent=1, default=float)
    log(f"exported {outdir}: certificates {all(v['ok'] for v in cert.values())}, C parity {parity:.2e}")
    return meta


def c_parity(py, so, n=500):
    import importlib.util
    spec = importlib.util.spec_from_file_location("t4", py)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    lib = ctypes.CDLL(so)
    rng = np.random.default_rng(0)
    r = 10 ** rng.uniform(-4, 0.3, n); g = rng.normal(size=(3, n)); g *= (r * 10 ** rng.uniform(-0.5, 0.5, n)) / np.linalg.norm(g, axis=0)
    t = (g ** 2).sum(0) / (8 * r) + 0.3 * (6 * np.pi ** 2 * r) ** (2 / 3) * r * rng.uniform(0.05, 2, n) * 0.5
    r0, s0, t0 = (np.ascontiguousarray(2 * r), np.ascontiguousarray(4 * (g ** 2).sum(0)), np.ascontiguousarray(2 * t))
    e, (vr, vs, _, vt), _, _ = m.eval_xc("", np.vstack([r0, 2 * g, t0]), spin=0)
    out = [np.zeros(n) for _ in range(4)]
    P = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    lib.titan_unpol(ctypes.c_int(n), P(r0), P(s0), P(t0), *[P(a) for a in out])
    return float(max(np.max(np.abs(a - b) / (np.abs(b) + 1e-12)) for a, b in zip(out, (e, vr, vs, vt))))
