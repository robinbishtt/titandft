import importlib.util
import os
import numpy as np
from titan_dft.core import cache_densities as cd
from titan_dft.core import codegen
from titan_dft.core import constraints as K
from titan_dft.core import ansatz as A
from titan_dft.core import config as C
from titan_dft.core import features
from titan_dft.fitting import fit_qp


def load_plugin(c, work):
    os.makedirs(work, exist_ok=True)
    g = codegen.generate(c)
    path = os.path.join(work, "titan_pyscf.py")
    open(path, "w").write(g["py"]); open(os.path.join(work, "titan_xc.c"), "w").write(g["c"])
    spec = importlib.util.spec_from_file_location("titan_iter", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def refit_round(c, free, k, species, geom, reactions, work, nao=None, jobs=1, soft_obj_kwargs=None, log=print,
                damping=0.5, trust=1.0, lam2=None):
    plugin = load_plugin(c, os.path.join(work, f"plugin_iter{k}"))
    cdir = os.path.join(work, f"cache_iter{k}")
    if jobs > 1 and nao is not None:
        left, failed = cd.cache_parallel(species, geom.dir, cdir, nao, jobs, float("inf"), log=log,
                                         plugin_path=os.path.join(work, f"plugin_iter{k}", "titan_pyscf.py"))
    else:
        failed = cd.cache_species(species, geom, cdir, plugin=plugin, log=log)
    cache = features.Cache(cdir, species, jobs=jobs)
    try:
        design = features.Design(cache, reactions)
        obj = fit_qp.Objective(design, **(soft_obj_kwargs or {}))
        if lam2 is not None:
            obj.lam2 = float(lam2)
        cs = K.CutSet()
        c_raw, f, duals = fit_qp.solve_scp(obj, cs, c, lam1=0.0, free=free, trust=0.3, log=log)
    finally:
        cache.close()
    step = np.clip(c_raw - c, -trust, trust)
    cn = c + damping * step
    if not np.all(np.isfinite(cn)):
        raise RuntimeError("SCF refit produced non-finite coefficients")
    if not all(v["ok"] for v in K.certify_all(cn).values()):
        cn = np.array(c, float); step *= 0.0
    log(f"  refit round {k}: raw shift {np.abs(c_raw - c).max():.3f}, applied shift {np.abs(step * damping).max():.3f} (damping {damping})")
    return cn, dict(objective=f, failed=failed, duals=duals, design=design,
                    mae=category_mae(design, cn), shift=float(np.abs(cn - c).max()), raw_shift=float(np.abs(c_raw - c).max()))


def category_mae(design, c):
    e = design.errors_kcal(c)
    return {str(k): float(np.abs(e[design.cat == k]).mean()) for k in sorted(set(design.cat))}


def mae_split(design, c):
    e = np.abs(design.errors_kcal(c))
    out = {}
    for k in sorted(set(design.cat)):
        m = design.cat == k
        out[str(k)] = dict(train=float(e[m & ~design.val].mean()) if (m & ~design.val).any() else None,
                           val=float(e[m & design.val].mean()) if (m & design.val).any() else None,
                           n_train=int((m & ~design.val).sum()), n_val=int((m & design.val).sum()))
    return out
