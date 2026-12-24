import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from titan_dft.core import config as C
from titan_dft.core import features
from titan_dft.core import cache_densities as cd
from titan_dft.data import accdb, split_filter, sources
ACC, WORK = "ACCDB", "/tmp/basis_audit"
cands, geom = sources.harvest(ACC)
seen, ea = set(), []
for r in cands:
    if r["subset"] == "EA13" and r["name"] not in seen:
        seen.add(r["name"]); ea.append(r)
gm = split_filter.GMTKNIndex(ACC + "/Databases/GMTKN/GMTKN55", ACC + "/Geometries")
status = {}
for mode in ("S1", "R0", "R0*"):
    kept, _ = split_filter.filter_reactions(ea, geom, gm, mode=mode)
    for r in ea: status.setdefault(r["name"], {})[mode] = r["name"] in {k["name"] for k in kept}
rx = []
for r in ea:
    q = dict(r); q["terms"] = [(nu, s + "@pd") for nu, s in r["terms"]]; q["split"] = "val"; rx.append(q)
sp = sorted({s for r in rx for _, s in r["terms"]})
os.makedirs(WORK, exist_ok=True)
t = time.time(); fail = cd.cache_species(sp, geom, WORK + "/cache", grid=3, log=lambda m: None)
cache = features.Cache(WORK + "/cache", sp); D = features.Design(cache, rx)
e = (D.S @ np.array([cache.d[n]["e_tot"] for n in cache.names]) - D.ref) * C.HA2KCAL
print(f"EA13 unique rows {len(ea)}, evaluated {len(D.rx)}, failed species {fail}, {time.time()-t:.0f}s")
print(f"r2SCAN/def2-tzvppd EA MAE over all rows: {np.abs(e).mean():.2f} kcal/mol (max {np.abs(e).max():.1f})")
for r, x in zip(D.rx, e):
    names = [s.replace('@pd', '') for _, s in r["terms"]]
    st = status[r["name"]]
    print(f"  {r['name']:8s} ref {r['ref']:6.2f} err {x:+5.1f}  {names}  survive S1/R0/R0*: {st['S1']}/{st['R0']}/{st['R0*']}")
json.dump(dict(mae=float(np.abs(e).mean()), rows={r["name"]: float(x) for r, x in zip(D.rx, e)}, status=status), open(WORK + "/basis_audit.json", "w"), indent=1)
