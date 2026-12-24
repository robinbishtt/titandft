import json, os, shutil, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from titan_dft.core import config as C
from titan_dft.core import features
from titan_dft.core import cache_densities as cd
from titan_dft.data import accdb

POOL, S0, ACC = "/tmp/titan_dft_pool", "/tmp/stage0", "ACCDB"


def reactions():
    pool = json.load(open(f"{POOL}/reactions.json"))["reactions"]
    rx = [r for r in pool if r["category"] in ("atomization", "ip")]
    nci = [dict(r, split="val") for r in pool if r["category"] == "nci"][:40]
    rx += nci
    for r in json.load(open(f"{S0}/extra_reactions.json")):
        rx.append(dict(r, split="train"))
    for r in json.load(open(f"{POOL}/ea_reactions_pd.json")):
        if r["name"] in ("EA13_3", "EA13_5", "EA13_11"):
            rx.append(dict(r, split="val"))
    H = dict(symbols=["H"], coords=np.zeros((1, 3)), charge=0, mult=2)
    rx.append(dict(name="H_atom_scf", terms=[(1.0, "H_norm")], ref=cd.hf_reference(H) * C.HA2KCAL, category="norm_H", subset="norm", split="train"))
    return rx


def ensure_cache():
    cdir = f"{POOL}/cache_r2scan"
    for f in os.listdir(f"{POOL}/cache_ea_pd"):
        if f.endswith(".npz"): shutil.copy(f"{POOL}/cache_ea_pd/{f}", cdir)
    geom = accdb.GeomStore([f"{S0}/geoms", ACC + "/Geometries"])
    cd.cache_species(["s0_hon", "s0_ts_hno_hon"], geom, cdir, log=lambda m: None)
    return cdir


def design():
    rx = reactions(); cdir = ensure_cache()
    cache = features.Cache(cdir, sorted({s for r in rx for _, s in r["terms"]}))
    return features.Design(cache, rx)


if __name__ == "__main__":
    D = design()
    import collections
    print("rows:", {c: (int(((D.cat == c) & ~D.val).sum()), int(((D.cat == c) & D.val).sum())) for c in sorted(set(D.cat))}, "(train, val)")
    e = (D.S @ np.array([D.cache.d[n]["e_tot"] for n in D.cache.names]) - D.ref) * C.HA2KCAL
    print("r2SCAN MAE train/val:", {c: (round(float(np.abs(e[(D.cat == c) & ~D.val]).mean()), 2) if ((D.cat == c) & ~D.val).any() else None, round(float(np.abs(e[(D.cat == c) & D.val]).mean()), 2) if ((D.cat == c) & D.val).any() else None) for c in sorted(set(D.cat))})
    print("dropped:", D.dropped)
