import csv
import hashlib
import os
from collections import Counter
import numpy as np


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def read_eval_csv(path):
    out = []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            row = [x.strip() for x in row if x.strip() != ""]
            if len(row) < 4 or (len(row) - 2) % 2:
                continue
            try:
                terms = [(float(row[i]), row[i + 1]) for i in range(1, len(row) - 1, 2)]
                out.append(dict(name=row[0], terms=terms, ref=float(row[-1])))
            except ValueError:
                continue
    return out


def subset_of(name):
    return name.rsplit("_", 1)[0] if "_" in name else name


def read_xyz(path):
    with open(path) as f:
        lines = [l.rstrip("\n") for l in f]
    n = int(lines[0].split()[0])
    meta = lines[1].split()
    explicit = len(meta) >= 2 and meta[0].lstrip("+-").isdigit() and meta[1].isdigit()
    charge, mult = (int(meta[0]), int(meta[1])) if explicit else (0, 1)
    sym, xyz = [], []
    for l in lines[2:2 + n]:
        p = l.split()
        sym.append(p[0].capitalize()); xyz.append([float(x) for x in p[1:4]])
    return dict(symbols=sym, coords=np.array(xyz), charge=charge, mult=mult, explicit=explicit)


def formula(symbols):
    c = Counter(symbols)
    return "".join(f"{e}{c[e] if c[e] > 1 else ''}" for e in sorted(c))


def key(sp):
    return (formula(sp["symbols"]), sp["charge"], sp["mult"])


def signature(sp):
    X, sym = sp["coords"], np.array(sp["symbols"])
    out = {}
    for i in range(len(X)):
        for j in range(i + 1, len(X)):
            k = "-".join(sorted((sym[i], sym[j])))
            out.setdefault(k, []).append(float(np.linalg.norm(X[i] - X[j])))
    return {k: np.sort(v) for k, v in out.items()}


def same_geometry(a, b, tol):
    if a.keys() != b.keys():
        return False
    return all(len(a[k]) == len(b[k]) and (len(a[k]) == 0 or float(np.max(np.abs(a[k] - b[k]))) <= tol) for k in a)


_OVR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "metadata_overrides.json")


def _apply_override(name, sp):
    import json
    from pyscf.data import elements
    ovr = json.load(open(_OVR)) if os.path.exists(_OVR) else {}
    base = name.split("@")[0]
    if sp["explicit"] or base not in ovr:
        return sp
    q, m = ovr[base]
    nel = sum(elements.charge(s) for s in sp["symbols"]) - q
    if (nel - (m - 1)) % 2 or m - 1 > nel:
        raise ValueError(f"override for {name}: {nel} electrons incompatible with multiplicity {m}")
    sp.update(charge=q, mult=m, explicit=True, from_override=True)
    return sp


class GeomStore:
    def __init__(self, geom_dir, extra=None):
        self.dir, self.cache = ([geom_dir] if isinstance(geom_dir, str) else list(geom_dir)), {}
        for n, sp in (extra or {}).items():
            sp = dict(sp); sp["key"], sp["sig"] = key(sp), signature(sp); self.cache[n] = sp

    def path(self, name):
        name = name.split("@")[0]
        for d in self.dir:
            p = os.path.join(d, name + ".xyz")
            if os.path.isfile(p):
                return p
        return os.path.join(self.dir[0], name + ".xyz")

    def get(self, name):
        if name not in self.cache and "@" in name and name.split("@")[0] in self.cache:
            self.cache[name] = self.cache[name.split("@")[0]]
        if name not in self.cache:
            sp = _apply_override(name, read_xyz(self.path(name)))
            sp["key"], sp["sig"] = key(sp), signature(sp)
            self.cache[name] = sp
        return self.cache[name]
