import collections, glob, json, os, re, sys, random
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from titan_dft.core import config as C
from titan_dft.data import accdb, split_filter

MAX_ATOMS, MAX_NAO, MAX_SPECIES = 30, 400, 900
CAT = [("ea", r"^(MN_)?EA"), ("ip", r"^(MN_)?(IP|IE)"),
       ("barrier", r"(BH|DBH|HTBH|NHTBH|CRBH|BHPERI|BHDIV|BHROT|BH\d|TS)"),
       ("atomization", r"^(AE|TAE|HAT|W4|MGBE|ABDE|BDE|HNBrBDE|MN_AE|MN_MGBE|MN_ABDE|SN|AL2X|NGDWI|3dAEE)"),
       ("nci", r"^(A24|A21|HB|HSG|NBC|X40|XB|Bauza|CT|DS|HW|FmH2O|WATER|SW49|NCED|NCEC|NC15|3B|H2O|RG|PX13|S22|S66|HAL|IL|PNICO|AHB|CARBHB|Ar|Ne|He|DIE)"),
       ("isomer", r"(ISO|Isomer|Isod|AlkIs|Pentane|CONF|Butanediol|Platonic|TAUT|Melatonin|BSR|DARC|RC21|RSE|ALKBDE|PA\d|SIE|Reaction|TAE)")]
RULE = dict(barrier="S1", atomization="S1", ip="S1", nci="R0*", isomer="R0*")
EXCLUDE_SUBSETS = {"PlatonicTAE6", "W4-17-RE"}
DERIVED_BANNED = {"HTBH38", "NHTBH38", "BH76RC"}
WINDOW = dict(nci=lambda r: -25 <= r["ref"] <= -3, barrier=lambda r: r["ref"] >= 3, isomer=lambda r: abs(r["ref"]) >= 1,
              atomization=lambda r: abs(r["ref"]) >= 20, ip=lambda r: True)


def cat_of(sub, nterms):
    if nterms == 1:
        return "total_energy"
    for c, p in CAT:
        if re.search(p, sub, re.I):
            return c
    return "other"


def harvest_all(acc):
    geom = accdb.GeomStore(os.path.join(acc, "Geometries"))
    rows, seen = [], set()
    for d in sorted(glob.glob(os.path.join(acc, "Databases", "*"))):
        db = os.path.basename(d)
        if db in split_filter.BLACKLIST_DB:
            continue
        files = sorted(glob.glob(os.path.join(d, "DatasetEval*kcal*.csv"))) or sorted(glob.glob(os.path.join(d, "DatasetEval*.csv")))
        for f in files:
            if "-RE" in os.path.basename(f):
                continue
            for r in accdb.read_eval_csv(f):
                r["source"], r["subset"] = db, accdb.subset_of(r["name"])
                r["category"] = cat_of(r["subset"], len(r["terms"]))
                if r["category"] in ("other", "total_energy") or r["subset"] in EXCLUDE_SUBSETS:
                    continue
                rows.append(r)
    return rows, geom


def _species_ok(s, geom, nao_cache):
    if not os.path.isfile(geom.path(s)):
        return False
    sp = geom.get(s)
    if not sp.get("explicit", True) or not set(sp["symbols"]) <= C.ELEMENTS_OK or len(sp["symbols"]) > MAX_ATOMS:
        return False
    if s not in nao_cache:
        from pyscf import gto
        try:
            nao_cache[s] = gto.M(atom=list(zip(sp["symbols"], sp["coords"].tolist())), basis=C.BASIS, spin=sp["mult"] - 1,
                                 charge=sp["charge"], verbose=0).nao
        except Exception:
            nao_cache[s] = 10 ** 9
    return nao_cache[s] <= MAX_NAO


def _dedupe(rows, geom):
    out, seen = [], set()
    for r in rows:
        k = (r["subset"], round(r["ref"], 6), tuple(sorted((round(nu, 3),) + accdb.key(geom.get(s))
                                                       for nu, s in r["terms"] if os.path.isfile(geom.path(s)))))
        if k not in seen:
            seen.add(k); out.append(r)
    return out


def assign_split(rows, geom, frac=C.VAL_FRACTION, seed=C.RNG_SEED):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for r in rows:
        poly = [s for _, s in r["terms"] if len(geom.get(s)["symbols"]) > 1]
        for s in poly[1:]:
            union(poly[0], s)
    groups = {}
    for r in rows:
        big = max((s for _, s in r["terms"]), key=lambda s: (len(geom.get(s)["symbols"]), s))
        comp = find(big) if len(geom.get(big)["symbols"]) > 1 else big
        groups.setdefault(comp, []).append(r)
    rng = random.Random(seed)
    comps = list(groups); rng.shuffle(comps)
    nval = 0; target = frac * len(rows)
    for c in comps:
        val = nval < target
        for r in groups[c]:
            r["split"] = "val" if val else "train"
        nval += len(groups[c]) if val else 0


def build(acc, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    gm = split_filter.GMTKNIndex(os.path.join(acc, "Databases", "GMTKN", "GMTKN55"), os.path.join(acc, "Geometries"))
    gm_names = {accdb.subset_of(r["name"]) for r in gm.reactions}
    banned = lambda s: s in gm_names or s in DERIVED_BANNED or any(s.startswith(n) and len(s) > len(n) for n in gm_names if len(n) >= 3)
    rows, geom = harvest_all(acc)
    rows = _dedupe(rows, geom)
    nao = {}
    rows = [r for r in rows if all(_species_ok(s, geom, nao) for _, s in r["terms"])]
    ea = [r for r in rows if r["category"] == "ea"]
    rep = dict(counts={}, gmtkn_csv_sha256=gm.sha, rules=RULE, s1_tolerance=C.S1_RMSD, max_nao=MAX_NAO, max_atoms=MAX_ATOMS,
               name_banned=sorted({r["subset"] for r in rows if banned(r["subset"])}))
    chosen = []
    for cat, mode in RULE.items():
        cand = [r for r in rows if r["category"] == cat and not banned(r["subset"])]
        kept, rr = split_filter.filter_reactions(cand, geom, gm, mode=mode)
        real = [r for r in kept if WINDOW[cat](r)]
        rep["counts"][cat] = dict(rule=mode, candidates=len(cand), survive_overlap=len(kept), real_window=len(real),
                                  by_subset=dict(collections.Counter(r["subset"] for r in real)),
                                  mean_abs_ref=float(np.mean([abs(r["ref"]) for r in real])) if real else None)
        chosen += real
    assign_split(chosen, geom)
    for r in ea:
        q = dict(r); q["terms"] = [(nu, s + "@pd") for nu, s in r["terms"]]; q["split"] = "val"; q["category"] = "ea"; chosen.append(q)
    rep["counts"]["ea"] = dict(rule="validation only (EA13 overlaps GMTKN55 G21EA)", rows=len(ea))
    species = sorted({s for r in chosen for _, s in r["terms"]})
    for r in chosen:
        if r["category"] in ("barrier", "atomization", "ip"):
            for nu, s in r["terms"]:
                sp = geom.get(s)
                assert len(sp["symbols"]) == 1 or gm.match(sp) is None, ("S1 violation", r["name"], s)
        elif r["category"] in ("nci", "isomer"):
            assert any(len(geom.get(s)["symbols"]) > 0 and gm.match(geom.get(s)) is None for _, s in r["terms"]), ("R0* violation", r["name"])
    for cat in ("barrier", "isomer", "nci", "atomization", "ip", "ea"):
        sub = [r for r in chosen if r["category"] == cat]
        rep["counts"][cat].update(train=sum(r["split"] == "train" for r in sub), val=sum(r["split"] == "val" for r in sub))
    naos = [nao[s.split("@")[0]] for s in species if s.split("@")[0] in nao]
    rep.update(n_species=len(species), nao_quantiles=np.percentile(naos, [50, 75, 90, 100]).tolist(), cost_proxy_sum_nao3=float(np.sum(np.array(naos, float) ** 3)),
               csv_sha256={os.path.relpath(f, acc): accdb.sha256_file(f) for f in glob.glob(os.path.join(acc, "Databases", "*", "DatasetEval*.csv"))})
    json.dump(dict(reactions=chosen, species=species, nao={k: int(v) for k, v in nao.items()}), open(os.path.join(out_dir, "reactions.json"), "w"))
    json.dump(rep, open(os.path.join(out_dir, "pool_report.json"), "w"), indent=1)
    print("category     rule   candidates  survive  real-window  train/val   mean|ref|")
    for cat in ("barrier", "isomer", "nci", "atomization", "ip"):
        c = rep["counts"][cat]
        print(f"{cat:12s} {c['rule']:5s} {c['candidates']:9d} {c['survive_overlap']:8d} {c['real_window']:11d}  {c['train']:4d}/{c['val']:<4d}  {c['mean_abs_ref']:.1f}")
    print(f"ea (validation only): {rep['counts']['ea']['rows']} rows | species {len(species)} | nao quantiles (50/75/90/100): {rep['nao_quantiles']}")
    return chosen, species, rep
