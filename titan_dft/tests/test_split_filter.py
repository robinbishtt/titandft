import os
import numpy as np
import pytest
from titan_dft.data import accdb, split_filter

H2O = [("O", 0, 0, 0.1173), ("H", 0, 0.7572, -0.4692), ("H", 0, -0.7572, -0.4692)]


def _xyz(path, atoms, charge=0, mult=1):
    with open(path, "w") as f:
        f.write(f"{len(atoms)}\n{charge} {mult}\n" + "\n".join(f"{s} {x} {y} {z}" for s, x, y, z in atoms) + "\n")


@pytest.fixture()
def world(tmp_path):
    g = tmp_path / "Geometries"; g.mkdir()
    gm = tmp_path / "GMTKN55"; gm.mkdir()
    _xyz(g / "gm_h2o.xyz", H2O)
    _xyz(g / "gm_h.xyz", [("H", 0, 0, 0)], 0, 2)
    _xyz(g / "gm_cl.xyz", [("Cl", 0, 0, 0)], 0, 2)
    _xyz(g / "gm_clp.xyz", [("Cl", 0, 0, 0)], 1, 1)
    _xyz(g / "c_h2o_same.xyz", [(s, x + 5, y, z) for s, x, y, z in H2O])
    _xyz(g / "c_h2o_stretched.xyz", [("O", 0, 0, 0.1173), ("H", 0, 1.1, -0.4692), ("H", 0, -1.1, -0.4692)])
    _xyz(g / "c_h.xyz", [("H", 1, 1, 1)], 0, 2)
    rows = ["T_1,-1,gm_h2o,1,gm_h,5.0", "T_2,-1,gm_cl,1,gm_clp,12.0"]
    rows += [f"F_{i},-1,filler_{i},1,filler_{i + 1},1.0" for i in range(1500)]
    for i in range(1501):
        _xyz(g / f"filler_{i}.xyz", [("H", 0, 0, i * 0.01)], 0, 2)
    (gm / "DatasetEval_kcal.csv").write_text("\r\n".join(rows) + "\r\n")
    idx = split_filter.GMTKNIndex(str(gm), str(g))
    return idx, accdb.GeomStore(str(g))


def _r(name, terms):
    return dict(name=name, terms=terms, ref=1.0, subset="x", category="nci")


def test_s1_and_r0_and_atoms(world):
    idx, store = world
    cands = [_r("same_molecule", [(-1, "c_h2o_same"), (1, "c_h")]),
             _r("stretched_ok", [(-1, "c_h2o_stretched"), (1, "c_h")]),
             _r("atom_only_identical", [(-1, "gm_cl"), (1, "gm_clp")]),
             _r("atom_only_new", [(-1, "gm_h"), (1, "gm_cl")])]
    kept, rep = split_filter.filter_reactions(cands, store, idx)
    names = {r["name"] for r in kept}
    assert names == {"stretched_ok", "atom_only_new"}, rep["removed"]
    rules = {x["name"]: x["rule"] for x in rep["removed"]}
    assert rules["same_molecule"] == "S1" and rules["atom_only_identical"] == "R0"
    split_filter.assert_disjoint(kept, idx)


def test_strict_atoms_removes_every_gmtkn_atom(world):
    idx, store = world
    kept, _ = split_filter.filter_reactions([_r("stretched", [(-1, "c_h2o_stretched"), (1, "c_h")])], store, idx, strict_atoms=True)
    assert kept == []


def test_fails_closed_without_reference(tmp_path):
    with pytest.raises(FileNotFoundError):
        split_filter.GMTKNIndex(str(tmp_path / "nope"), str(tmp_path))


def test_real_accdb_if_present():
    root = os.environ.get("ACCDB", "ACCDB")
    gm = os.path.join(root, "Databases", "GMTKN", "GMTKN55")
    if not os.path.isdir(gm):
        pytest.skip("ACCDB not cloned")
    idx = split_filter.GMTKNIndex(gm, os.path.join(root, "Geometries"))
    assert len(idx.reactions) > 1400 and len(idx.by_key) > 1000
    some = [r for r in idx.reactions if r["name"].startswith("W4-11")][:20]
    store = idx.store
    kept, rep = split_filter.filter_reactions([dict(r, subset="W4-11", category="atomization") for r in some], store, idx)
    assert rep["n_kept"] == 0


def test_r0star_needs_a_novel_species(world):
    idx, store = world
    known_only = _r("all_known", [(-1, "gm_h2o"), (1, "gm_h")])
    complex_novel = _r("novel_partner", [(-1, "c_h2o_stretched"), (1, "gm_h")])
    kept, rep = split_filter.filter_reactions([known_only, complex_novel], store, idx, mode="R0*")
    assert {r["name"] for r in kept} == {"novel_partner"}
    kept, _ = split_filter.filter_reactions([known_only, complex_novel], store, idx, mode="S1")
    assert kept == [] or {r["name"] for r in kept} <= {"novel_partner"}
