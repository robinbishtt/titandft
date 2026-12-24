import json
import os
import sys
import time
import numpy as np
from pyscf import gto, dft, scf
from titan_dft.core import config as C


def build_mol(sp, basis=None):
    basis = basis or C.BASIS
    return gto.M(atom=list(zip(sp["symbols"], sp["coords"].tolist())), basis=basis, spin=sp["mult"] - 1,
                 charge=sp["charge"], verbose=0)


def make_mf(mol, grid, plugin=None):
    mf = dft.UKS(mol) if mol.spin else dft.RKS(mol)
    if mol.nao > C.DF_ABOVE_NAO:
        mf = mf.density_fit()
    mf.grids.level = grid
    mf.conv_tol = 1e-9
    mf.max_cycle = 150
    if plugin is None:
        mf.xc = "r2scan"
    else:
        plugin.apply(mf)
    return mf


def solve(mf):
    mf.kernel()
    if not mf.converged:
        mf.level_shift = 0.3; mf.damp = 0.0
        mf.kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        mf = mf.newton(); mf.kernel()
    return mf


def fields(mol, grids, dms):
    ni = dft.numint.NumInt()
    n = len(grids.coords)
    out = [np.zeros((5, n)) for _ in dms]
    for p0 in range(0, n, 20000):
        ao = ni.eval_ao(mol, grids.coords[p0:p0 + 20000], deriv=1)
        for s, d in enumerate(dms):
            out[s][:, p0:p0 + 20000] = ni.eval_rho(mol, ao, d, xctype="MGGA", with_lapl=False)
    return out


def extract(mol, mf):
    dm = mf.make_rdm1()
    dms = [dm[0], dm[1]] if mol.spin else [dm / 2, dm / 2]
    f = fields(mol, mf.grids, dms[:2] if mol.spin else dms[:1])
    fa = f[0]; fb = f[1] if mol.spin else f[0]
    veff = mf.get_veff(mol, dm)
    exc = float(veff.exc)
    jk_k = scf.hf.RHF(mol).get_k(mol, dms[0]), (scf.hf.RHF(mol).get_k(mol, dms[1]) if mol.spin else None)
    exx = -0.5 * (np.einsum("ij,ji", dms[0], jk_k[0]) + np.einsum("ij,ji", dms[1], jk_k[1] if mol.spin else jk_k[0]))
    keep = (fa[0] + fb[0]) > C.CACHE_RHO_MIN
    d = dict(w=mf.grids.weights[keep], ra=fa[0][keep], saa=(fa[1:4] ** 2).sum(0)[keep], ta=fa[4][keep])
    if mol.spin:
        d.update(rb=fb[0][keep], sbb=(fb[1:4] ** 2).sum(0)[keep], tb=fb[4][keep],
                 sab=(fa[1:4] * fb[1:4]).sum(0)[keep])
    d.update(e_tot=float(mf.e_tot), exc=exc, e_nonxc=float(mf.e_tot) - exc, exx=float(exx),
             restricted=np.array(not mol.spin), nao=mol.nao, df=np.array(mol.nao > C.DF_ABOVE_NAO))
    return d


def cache_species(names, geom, cache_dir, plugin=None, grid=None, basis=None, log=print):
    grid, basis = grid or C.GRID_LEVEL, basis or C.BASIS
    os.makedirs(cache_dir, exist_ok=True)
    failed = []
    t0 = time.time()
    for i, n in enumerate(names):
        path = os.path.join(cache_dir, n.replace("/", "_") + ".npz")
        if os.path.exists(path):
            continue
        try:
            mol = build_mol(geom.get(n), "def2-tzvppd" if n.endswith("@pd") else basis)
            mf = solve(make_mf(mol, grid, plugin))
            if not mf.converged:
                raise RuntimeError("SCF did not converge")
            tmp = path[:-4] + f".tmp.{os.getpid()}.npz"
            np.savez_compressed(tmp, **extract(mol, mf))
            os.replace(tmp, path)
        except Exception as ex:
            failed.append((n, str(ex)[:80])); log(f"  FAILED {n}: {ex}")
        if (i + 1) % 10 == 0:
            log(f"  cached {i + 1}/{len(names)} species ({time.time() - t0:.0f}s)")
    json.dump(failed, open(os.path.join(cache_dir, "failed.json"), "w"))
    return failed


def hf_reference(sp, basis=None):
    basis = basis or C.BASIS
    mol = build_mol(sp, basis)
    return float(scf.UHF(mol).run().e_tot)


def _worker(a):
    n, geom_dirs, cache_dir, grid, deadline, plugin_path = a
    import time as _t
    if _t.time() > deadline:
        return n, "skipped", 0.0
    from pyscf import lib
    lib.num_threads(1)
    from titan_dft.data import accdb as _a
    H = dict(symbols=["H"], coords=np.zeros((1, 3)), charge=0, mult=2)
    geom = _a.GeomStore(geom_dirs, extra={"H_norm": H})
    t = _t.time()
    plugin = None
    if plugin_path:
        import importlib.util
        spec = importlib.util.spec_from_file_location("titan_iter", plugin_path)
        plugin = importlib.util.module_from_spec(spec); spec.loader.exec_module(plugin)
    failed = cache_species([n], geom, cache_dir, plugin=plugin, grid=grid, log=lambda m: None)
    return n, ("failed: " + failed[0][1] if failed else "ok"), _t.time() - t


def cache_parallel(names, geom_dirs, cache_dir, nao_map, jobs, budget_s, grid=None, log=print, plugin_path=None):
    grid = grid or C.GRID_LEVEL
    import multiprocessing as mp, time as _t
    todo = [n for n in names if not os.path.exists(os.path.join(cache_dir, n.replace("/", "_") + ".npz"))]
    todo.sort(key=lambda n: -nao_map.get(n.split("@")[0], 100))
    os.makedirs(cache_dir, exist_ok=True)
    deadline = _t.time() + budget_s
    log(f"  caching {len(todo)} species on {jobs} processes (" + ("no time limit" if budget_s == float("inf") else f"budget {budget_s / 60:.0f} min") + ")")
    done, fails, t0 = 0, [], _t.time()
    with mp.get_context("fork").Pool(jobs) as pool:
        for n, st, secs in pool.imap_unordered(_worker, [(n, geom_dirs, cache_dir, grid, deadline, plugin_path) for n in todo]):
            done += st == "ok"
            if st.startswith("failed"):
                fails.append((n, st))
            if (done + len(fails)) % 20 == 0:
                log(f"  {done} cached, {len(fails)} failed, {_t.time() - t0:.0f}s")
    left = [n for n in names if not os.path.exists(os.path.join(cache_dir, n.replace("/", "_") + ".npz"))]
    json.dump(fails, open(os.path.join(cache_dir, "failed.json"), "w"))
    log(f"  cache: {len(names) - len(left)}/{len(names)} species present, {len(fails)} failed, {len(left) - len(fails)} left for the next run")
    return left, fails
