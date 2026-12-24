import types
import numpy as np
from titan_dft.core import config as C
from titan_dft.fitting import fit_qp, fit_stage
from titan_dft.evaluation import sanity_gate


def _design(rows):
    return types.SimpleNamespace(
        ref=np.array([r[2] for r in rows]) / C.HA2KCAL, cat=np.array([r[0] for r in rows]), subset=np.array([r[1] for r in rows]),
        val=np.array([False] * len(rows)), cache=types.SimpleNamespace(names=[]))


def test_isomer_subsets_are_scaled_individually():
    rows = [("isomer", "CYCONF", 2.0)] * 10 + [("isomer", "Pentane14", 6.6)] * 10 + [("isomer", "PlatonicID6", 120.0)] * 2 + [("isomer", "PlatonicTAE6", 1024.0)] * 2
    D = _design(rows)
    obj = fit_qp.Objective(D)
    sc = {s: obj.scale[D.subset == s][0] for s in set(D.subset)}
    cat_mean = np.mean([abs(r[2]) for r in rows])
    assert sc["CYCONF"] > 20 and sc["CYCONF"] > 40 * (56.84 / cat_mean)
    assert sc["PlatonicID6"] < 0.6 and sc["PlatonicTAE6"] <= 0.06
    assert abs(sc["CYCONF"] - 56.84 / 2.0) < 1e-9


def test_cage_rows_down_weighted_and_wtmad_is_per_subset():
    rows = [("isomer", "CYCONF", 2.0)] * 4 + [("isomer", "PlatonicID6", 120.0)] * 4
    D = _design(rows)
    obj = fit_qp.Objective(D)
    w = {s: obj.wt[D.subset == s][0] for s in set(D.subset)}
    assert abs(w["PlatonicID6"] / w["CYCONF"] - 0.3) < 1e-9
    D.val = np.array([True] * 8)
    D.errors_kcal = lambda c: np.array([1.0] * 4 + [10.0] * 4)
    D.cat = np.array(["isomer"] * 8)
    v = fit_stage.wtmad(D, None)
    assert abs(v - (4 * 28.42 * 1.0 + 4 * (56.84 / 120.0) * 10.0) / 8) < 1e-9


def test_gate_refuses_unconverged_scf():
    class MF:
        converged = False
        e_tot = -13.9
    try:
        sanity_gate._check(MF(), "titan Be")
    except sanity_gate.SCFNotConverged:
        return
    raise AssertionError("gate accepted an unconverged SCF")
