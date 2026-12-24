import csv, glob, json, os, re, sys, collections
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from titan_dft.core import config as C
from titan_dft.data import accdb, split_filter, sources

ACC = sys.argv[1] if len(sys.argv) > 1 else "ACCDB"
MAX_ATOMS = 30
CAT = [("ea", r"^(MN_)?EA"), ("ip", r"^(MN_)?(IP|IE)"),
       ("barrier", r"(BH|DBH|HTBH|NHTBH|CRBH|BHPERI|BHDIV|BHROT|BH\d|TS)"),
       ("atomization", r"^(AE|TAE|HAT|W4|MGBE|ABDE|BDE|HNBrBDE|MN_AE|MN_MGBE|MN_ABDE|SN|AL2X|NGDWI|3dAEE)"),
       ("nci", r"^(A24|A21|HB|HSG|NBC|X40|XB|Bauza|CT|DS|HW|FmH2O|WATER|SW49|NCED|NCEC|NC15|3B|H2O|RG|PX13|S22|S66|HAL|IL|PNICO|AHB|CARBHB|Ar|Ne|He|DI)"),
       ("isomer", r"(ISO|Isomer|Isod|AlkIs|Pentane|CONF|Butanediol|Platonic|TAUT|Melatonin|BSR|DARC|RC21|RSE|ALKBDE|PA\d|SIE|Reaction|TAE)")]


def cat_of(sub, nterms):
    if nterms == 1: return "total_energy"
    for c, p in CAT:
        if re.search(p, sub, re.I): return c
    return "other"


geom = accdb.GeomStore(os.path.join(ACC, "Geometries"))
gm = split_filter.GMTKNIndex(os.path.join(ACC, "Databases", "GMTKN", "GMTKN55"), os.path.join(ACC, "Geometries"))
gm_names = {accdb.subset_of(r["name"]) for r in gm.reactions}
rows = []
for d in sorted(glob.glob(os.path.join(ACC, "Databases", "*"))):
    db = os.path.basename(d)
    if db in split_filter.BLACKLIST_DB: continue
    files = sorted(set(glob.glob(os.path.join(d, "DatasetEval*kcal*.csv"))) or set(glob.glob(os.path.join(d, "DatasetEval*.csv"))))
    for f in files:
        for r in accdb.read_eval_csv(f):
            r["source"], r["subset"] = db, accdb.subset_of(r["name"]); r["category"] = cat_of(r["subset"], len(r["terms"]))
            rows.append(r)
print("candidate reactions:", len(rows), "from", sorted({r["source"] for r in rows}))

def ok_species(s):
    if not os.path.isfile(geom.path(s)): return False
    sp = geom.get(s)
    return sp.get("explicit", True) and set(sp["symbols"]) <= C.ELEMENTS_OK and len(sp["symbols"]) <= MAX_ATOMS
okc = {}
screened = []
for r in rows:
    for _, s in r["terms"]:
        if s not in okc: okc[s] = ok_species(s)
    if all(okc[s] for _, s in r["terms"]): screened.append(r)
DERIVED = {"HTBH38", "NHTBH38", "BH76RC"}
banned = lambda sub: sub in gm_names or sub in DERIVED or any(sub.startswith(n) and len(sub) > len(n) for n in gm_names if len(n) >= 3)
named = [r for r in screened if not banned(r["subset"])]
s1_keep, rep1 = split_filter.filter_reactions(named, geom, gm, mode="S1")
r0_keep, rep0 = split_filter.filter_reactions(named, geom, gm, mode="R0")
rs_keep, reps = split_filter.filter_reactions(named, geom, gm, mode="R0*")
k1, k0, ks = {r["name"] for r in s1_keep}, {r["name"] for r in r0_keep}, {r["name"] for r in rs_keep}
tab = collections.defaultdict(lambda: dict(raw=0, screen=0, nameban=0, s1=0, r0=0, rs=0, refs=[], atoms=[], rs_refs=[], rs_bind=0))
for r in rows: tab[(r["category"], r["subset"])]["raw"] += 1
for r in screened:
    t = tab[(r["category"], r["subset"])]; t["screen"] += 1
    if banned(r["subset"]): t["nameban"] += 1
for r in named:
    t = tab[(r["category"], r["subset"])]
    t["s1"] += r["name"] in k1; t["r0"] += r["name"] in k0; t["rs"] += r["name"] in ks
    if r["name"] in ks:
        t["rs_refs"].append(abs(r["ref"])); t["rs_bind"] += (-25 <= r["ref"] <= -3)
    if r["name"] in k0:
        t["refs"].append(abs(r["ref"])); t["atoms"].append(max(len(geom.get(s)["symbols"]) for _, s in r["terms"]))
out = []
for (c, sub), t in sorted(tab.items()):
    out.append(dict(category=c, subset=sub, raw=t["raw"], screen_ok=t["screen"], name_banned=t["nameban"], S1=t["s1"], R0=t["r0"], R0star=t["rs"], binding_3_25=t["rs_bind"], mean_abs_ref_R0star=float(np.mean(t["rs_refs"])) if t["rs_refs"] else None,
                    mean_abs_ref=float(np.mean(t["refs"])) if t["refs"] else None, max_atoms=max(t["atoms"]) if t["atoms"] else None))
json.dump(out, open("/tmp/inventory.json", "w"), indent=1)
with open("/tmp/inventory.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print(f"{'category':12s}{'raw':>6s}{'size/elem ok':>13s}{'name-banned':>12s}{'S1':>6s}{'R0':>6s}{'R0*':>6s}")
for c in ("barrier", "isomer", "atomization", "nci", "ip", "ea"):
    rr = [o for o in out if o["category"] == c]
    print(f"{c:12s}{sum(o['raw'] for o in rr):6d}{sum(o['screen_ok'] for o in rr):13d}{sum(o['name_banned'] for o in rr):12d}{sum(o['S1'] for o in rr):6d}{sum(o['R0'] for o in rr):6d}{sum(o['R0star'] for o in rr):6d}")
print("\nsubsets (R0* survivors > 0): category subset raw ok S1 R0 R0* | mean|ref| (R0*) | rows with 3<=binding<=25 | max atoms")
for o in out:
    if o["R0star"] > 0 and o["category"] in ("barrier", "isomer", "atomization", "nci", "ip", "ea"):
        print(f"  {o['category']:11s}{o['subset']:15s}{o['raw']:5d}{o['screen_ok']:5d}{o['S1']:5d}{o['R0']:5d}{o['R0star']:5d} | {o['mean_abs_ref_R0star']:8.1f} | {o['binding_3_25']:4d} | {o['max_atoms']}")
print("NCI rows with 3 <= binding <= 25 kcal/mol under R0*:", sum(o["binding_3_25"] for o in out if o["category"] == "nci"))

import pickle
pickle.dump(dict(named=named, k1=k1, k0=k0, ks=ks), open("/tmp/inv_cache.pkl", "wb"))
