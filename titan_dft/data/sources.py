import json
import os
import re
import sys
import random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from titan_dft.core import config as C
from titan_dft.data import accdb, split_filter

SOURCES = [("MGCDB84", "DatasetEval_kcal.csv"), ("W4-17", "DatasetEval.W4-17_kcal.csv"),
           ("Minnesota", "DatasetEval_kcal.csv")]
CAT_RULES = [("ea", r"^(MN_)?EA"), ("ip", r"^(MN_)?(IP|IE$)"),
             ("barrier", r"(BH|DBH|HTBH|NHTBH|CRBH|BHPERI|BHDIV|BHROT)"),
             ("atomization", r"^(AE|TAE|HAT|W4|MGBE|ABDE|BDE|HNBrBDE|MN_AE|MN_MGBE|MN_ABDE)"),
             ("nci", r"^(A24|A21|HB|HSG|NBC|X40|XB|Bauza|CT|DS|HW|FmH2O|WATER|SW49|NCED|NCEC|NC15|3B|H2O|RG|PX13|S22|S66)"),
             ("isomer", r"(ISO|Isomer|Isod|AlkIs|Pentane|CONF|Butanediol|Platonic|TAUT|Melatonin)")]
CAT_TARGET = dict(atomization=60, ip=15, nci=100, barrier=20, isomer=25)


def categorize(subset):
    for cat, pat in CAT_RULES:
        if re.search(pat, subset, re.I):
            return cat
    return "other"


def harvest(accdb_root):
    geom = accdb.GeomStore(os.path.join(accdb_root, "Geometries"))
    cands = []
    for db, fn in SOURCES:
        p = os.path.join(accdb_root, "Databases", db, fn)
        if not os.path.isfile(p):
            continue
        for r in accdb.read_eval_csv(p):
            r["source"], r["subset"] = db, accdb.subset_of(r["name"])
            r["category"] = "total_energy" if len(r["terms"]) == 1 else categorize(r["subset"])
            cands.append(r)
    return cands, geom


def _species_ok(s, geom):
    from pyscf import gto
    if not os.path.isfile(geom.path(s)):
        return False
    sp = geom.get(s)
    if not sp.get("explicit", True):
        return False
    if not set(sp["symbols"]) <= C.ELEMENTS_OK or len(sp["symbols"]) > 12:
        return False
    try:
        mol = gto.M(atom=list(zip(sp["symbols"], sp["coords"].tolist())), basis=C.BASIS, spin=sp["mult"] - 1,
                    charge=sp["charge"], verbose=0)
    except Exception:
        return False
    sp["nao"] = mol.nao
    return mol.nao <= C.MAX_NAO


def screen_species(cands, geom):
    ok = {}
    out = []
    for r in cands:
        for _, s in r["terms"]:
            if s not in ok:
                ok[s] = _species_ok(s, geom)
        if all(ok[s] for _, s in r["terms"]):
            out.append(r)
    return out


def select(kept, geom, targets=CAT_TARGET, seed=C.RNG_SEED):
    rng = random.Random(seed)
    queues = {}
    for cat in targets:
        by_sub = {}
        for r in kept:
            if r["category"] == cat:
                by_sub.setdefault(r["subset"], []).append(r)
        for v in by_sub.values():
            rng.shuffle(v)
            v.sort(key=lambda r: sum(geom.get(s)["nao"] for _, s in r["terms"]))
        order = []
        while any(by_sub.values()):
            for sub in sorted(by_sub):
                if by_sub[sub]:
                    order.append(by_sub[sub].pop(0))
        queues[cat] = order
    chosen, species, n = [], set(), {c: 0 for c in targets}
    progress = True
    while progress:
        progress = False
        for cat, tgt in targets.items():
            while n[cat] < tgt and queues[cat]:
                r = queues[cat].pop(0)
                new = {s for _, s in r["terms"]} - species
                if len(species) + len(new) > C.MAX_SPECIES:
                    continue
                chosen.append(r); species |= {s for _, s in r["terms"]}; n[cat] += 1
                progress = True
                break
    return chosen, sorted(species)


def assign_split(chosen, geom, frac=C.VAL_FRACTION, seed=C.RNG_SEED):
    parent = {}
    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for r in chosen:
        poly = [s for _, s in r["terms"] if len(geom.get(s)["symbols"]) > 1]
        find(r["name"])
        for s in poly:
            parent[find(r["name"])] = find("sp:" + s)
    groups = {}
    for r in chosen:
        groups.setdefault(find(r["name"]), []).append(r)
    rng = random.Random(seed)
    for cat in CAT_TARGET:
        gl = [g for g in groups.values() if g[0]["category"] == cat]
        rng.shuffle(gl)
        total = sum(len(g) for g in gl); nval = 0
        for g in gl:
            val = nval < frac * total
            for r in g:
                r["split"] = "val" if val else "train"
            nval += len(g) if val else 0
    return chosen


def diagnose(accdb_root):
    gm = split_filter.GMTKNIndex(os.path.join(accdb_root, "Databases", "GMTKN", "GMTKN55"), os.path.join(accdb_root, "Geometries"))
    cands, geom = harvest(accdb_root)
    screened = screen_species(cands, geom)
    kept, rep = split_filter.filter_reactions(screened, geom, gm)
    out = {}
    for cat in ("barrier", "isomer", "ip", "ea", "atomization", "nci"):
        raw = [r for r in cands if r["category"] == cat]
        scr = [r for r in screened if r["category"] == cat]
        kp = [r for r in kept if r["category"] == cat]
        subs = {}
        for r in raw:
            d = subs.setdefault(r["subset"], dict(raw=0, passed_screen=0, kept=0)); d["raw"] += 1
        for r in scr: subs[r["subset"]]["passed_screen"] += 1
        for r in kp: subs[r["subset"]]["kept"] += 1
        out[cat] = dict(raw=len(raw), passed_size_element_screen=len(scr), survived_overlap_filter=len(kp), subsets=subs)
    return out


def build_pool(accdb_root, out_dir, strict_atoms=False, extra_json=None):
    os.makedirs(out_dir, exist_ok=True)
    gm_dir = os.path.join(accdb_root, "Databases", "GMTKN", "GMTKN55")
    gm = split_filter.GMTKNIndex(gm_dir, os.path.join(accdb_root, "Geometries"))
    cands, geom = harvest(accdb_root)
    if extra_json:
        for r in json.load(open(extra_json)):
            r["terms"] = [tuple(t) for t in r["terms"]]; r["subset"] = r.get("subset", "extra")
            cands.append(r)
    cands = screen_species(cands, geom)
    kept, rep = split_filter.filter_reactions(cands, geom, gm, strict_atoms=strict_atoms)
    excluded = {c: sum(1 for r in kept if r["category"] == c) for c in C.EXCLUDE_CATS}
    json.dump([r for r in kept if r["category"] == "ea"], open(os.path.join(out_dir, "ea_candidates.json"), "w"), indent=1)
    kept = [r for r in kept if r["category"] != "other" and r["category"] not in C.EXCLUDE_CATS]
    pool_counts = {c: sum(1 for r in kept if r["category"] == c) for c in CAT_TARGET}
    chosen, species = select(kept, geom)
    assign_split(chosen, geom)
    split_filter.assert_disjoint(chosen, gm, strict_atoms=strict_atoms)
    sel_counts = {c: sum(1 for r in chosen if r["category"] == c) for c in CAT_TARGET}
    rep.update(excluded_categories=excluded, surviving_per_category=pool_counts, selected_per_category=sel_counts, n_species=len(species),
               underpopulated=[c for c, n in sel_counts.items() if n < CAT_TARGET[c]],
               accdb_files_sha256={f"{db}/{fn}": accdb.sha256_file(os.path.join(accdb_root, "Databases", db, fn))
                                   for db, fn in SOURCES if os.path.isfile(os.path.join(accdb_root, "Databases", db, fn))})
    json.dump(rep, open(os.path.join(out_dir, "overlap_report.json"), "w"), indent=1)
    json.dump(dict(reactions=chosen, species=species), open(os.path.join(out_dir, "reactions.json"), "w"), indent=1)
    print("surviving after strict filter:", pool_counts)
    print("selected for training       :", sel_counts, "species:", len(species))
    if rep["underpopulated"]:
        print("UNDER-POPULATED categories (Stage 0 fallback needed):", rep["underpopulated"])
    return chosen, species, rep
