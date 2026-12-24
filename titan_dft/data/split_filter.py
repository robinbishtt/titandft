import json
import os
import sys
from collections import defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from titan_dft.core import config as C
from titan_dft.data import accdb

BLACKLIST_DB = {"GMTKN", "GMTKN55"}


class GMTKNIndex:
    def __init__(self, gmtkn_dir, geom_dir):
        csv_path = os.path.join(gmtkn_dir, "DatasetEval_kcal.csv")
        if not os.path.isfile(csv_path) or not os.path.isdir(geom_dir):
            raise FileNotFoundError(f"GMTKN55 reference not found ({csv_path}, {geom_dir}); refusing to continue.")
        self.reactions = accdb.read_eval_csv(csv_path)
        if len(self.reactions) < 1400:
            raise RuntimeError(f"only {len(self.reactions)} GMTKN55 reactions parsed, expected 1500")
        self.store = accdb.GeomStore(geom_dir)
        self.by_key = defaultdict(list)
        names = {s for r in self.reactions for _, s in r["terms"]}
        self.missing = []
        for n in sorted(names):
            if not os.path.isfile(self.store.path(n)):
                self.missing.append(n); continue
            sp = self.store.get(n)
            self.by_key[sp["key"][:2]].append((n, sp["sig"]))
        if self.missing:
            raise RuntimeError(f"{len(self.missing)} GMTKN55 species geometries missing (e.g. {self.missing[:5]}); "
                               "refusing a fail-open leak check on an incomplete ACCDB clone")
        self.rx_sets = defaultdict(list)
        self.rx_species = defaultdict(list)
        for r in self.reactions:
            self.rx_sets[frozenset((round(nu, 6), s) for nu, s in r["terms"])].append(r["name"])
            self.rx_species[frozenset(s for _, s in r["terms"])].append(r["name"])
        self.sha = accdb.sha256_file(csv_path)

    def match(self, sp, tol=C.S1_RMSD):
        for n, sig in self.by_key.get(sp["key"][:2], []):
            if accdb.same_geometry(sp["sig"], sig, tol):
                return n
        return None


def filter_reactions(cands, store, gm, strict_atoms=False, tol=C.S1_RMSD, mode="S1"):
    kept, removed = [], []
    for r in cands:
        why, ok = None, True
        match_ids = []
        for nu, s in r["terms"]:
            sp = store.get(s)
            m = gm.match(sp, tol)
            natoms = len(sp["symbols"])
            if mode == "S1" and m is not None and (natoms > 1 or strict_atoms):
                why = dict(rule="S1", species=s, gmtkn=m); ok = False; break
            match_ids.append((round(nu, 6), m if m is not None else ("new", s)))
        if ok and mode == "R0*" and all(not isinstance(m, tuple) for _, m in match_ids):
            why = dict(rule="R0*", gmtkn="every species already in GMTKN55"); ok = False
        if ok:
            hit = gm.rx_sets.get(frozenset(match_ids)) or (gm.rx_species.get(frozenset(m for _, m in match_ids))
                                                           if all(not isinstance(m, tuple) for _, m in match_ids) else None)
            if hit:
                why = dict(rule="R0", gmtkn=hit[:3]); ok = False
        (kept if ok else removed).append(r if ok else dict(name=r["name"], subset=r["subset"], **why))
    rep = dict(n_candidates=len(cands), n_kept=len(kept), n_removed=len(removed),
               removed_by_rule={k: sum(1 for x in removed if x["rule"] == k) for k in ("R0", "R0*", "S1")},
               gmtkn_reactions=len(gm.reactions), gmtkn_species_missing_geometry=len(gm.missing),
               gmtkn_csv_sha256=gm.sha, s1_tolerance_angstrom=tol, strict_atoms=strict_atoms,
               removed=removed)
    return kept, rep


def assert_disjoint(final, gm, tol=C.S1_RMSD, strict_atoms=False):
    for r in final:
        for nu, s in r["terms"]:
            sp = gm_store(gm).get(s)
            if len(sp["symbols"]) > 1 or strict_atoms:
                assert gm.match(sp, tol) is None, (r["name"], s)


def gm_store(gm):
    return gm.store
