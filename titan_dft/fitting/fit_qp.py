import numpy as np
import cvxpy as cp
from titan_dft.core import ansatz as A
from titan_dft.core import config as C
from titan_dft.core import constraints as K, norms
from titan_dft.core.config import HA2KCAL


class Objective:
    def __init__(self, design, soft_norms=None, exx_weight=C.EXX_WEIGHT, seed=0):
        self.D = design
        train = ~design.val
        self.cats = sorted({c for c in set(design.cat) if (train & (design.cat == c)).any()})
        self.scale = np.ones(len(design.ref))
        self.wt = np.zeros(len(design.ref))
        sub = getattr(design, "subset", np.array([""] * len(design.ref)))
        for s in sorted(set(zip(design.cat, sub))):
            m = (design.cat == s[0]) & (sub == s[1]) & train
            if not m.any() or s[0] == "norm_H":
                continue
            mean_abs = np.mean(np.abs(design.ref[m])) * HA2KCAL
            self.scale[(design.cat == s[0]) & (sub == s[1])] = float(np.clip(56.84 / max(mean_abs, 1e-6), 0.05, 30.0))
        ncat = max(len(self.cats), 1)
        for c in self.cats:
            m = (design.cat == c) & train
            self.wt[m] = (C.H_NORM_WEIGHT if c == "norm_H" else C.CAT_BOOST.get(c, 1.0)) / m.sum() / ncat
        for s, w in C.SUBSET_WEIGHT.items():
            self.wt[(sub == s) & train] *= w
        self.soft = []
        for k in (soft_norms if soft_norms is not None else norms.SOFT):
            x0, X, mj = norms.hydrogenic(k)
            self.soft.append((X, mj - x0))
        S = getattr(design, "S", None)
        names = list(design.cache.names)
        if S is None:
            self.exx_mask = np.ones(len(names), bool)
        else:
            used = (np.abs(S[train]).sum(0) > 0)
            self.exx_mask = np.array([i < S.shape[1] and used[i] for i in range(len(names))], bool)
            if not self.exx_mask.any():
                self.exx_mask = np.ones(len(names), bool)
        self.exx_w = exx_weight / max(int(self.exx_mask.sum()), 1)
        self.exx_tol = 0.005
        self.lam2 = 1e-4
        self.mask = np.ones(len(design.ref), bool)
        self.rowW = np.ones(len(design.ref))

    def value(self, c, parts=False):
        cx, cq = A.split(c)
        e = self.D.errors_kcal(c) * self.scale / C.HUBER_KCAL
        L = np.sum(self.wt * self.rowW * _huber(e))
        s = sum(C.SOFT_NORM_WEIGHT / len(self.soft) * _huber(((X @ cx - b) * HA2KCAL) / C.SOFT_NORM_TOL_KCAL).item() for X, b in self.soft) if self.soft else 0.0
        x = self.D.exchange_species_error(cx)[self.exx_mask] / (self.exx_tol * np.abs(self.D.exxabs()[self.exx_mask]))
        Lx = self.exx_w * np.sum(_huber(x))
        return (L, s, Lx) if parts else L + s + Lx

    def total(self, c, lam1):
        return self.value(c) + lam1 * np.abs(c).sum() + self.lam2 * float(c @ c)

    def qp(self, c0, trust, lam1, free, cs, margin=C.CUT_MARGIN, rows=None):
        lam2 = self.lam2
        D = self.D
        cx0, cq0 = A.split(c0)
        dEc0, dJ, _ = D.correlation(cq0, A.kap(c0))
        x = cp.Variable(A.N)
        cx, cq, ct = x[:A.NX], x[A.NX:A.NX + A.NC], x[A.NX:]
        pred = D.En + D.dX0 + D.dX @ cx + dEc0 + dJ @ (ct - c0[A.NX:])
        err = cp.multiply((pred - D.ref) * HA2KCAL, self.scale / C.HUBER_KCAL)
        w = self.wt * self.rowW
        obj = cp.sum(cp.multiply(w, cp.huber(err, 1.0)))
        for X, b in self.soft:
            obj += C.SOFT_NORM_WEIGHT / len(self.soft) * cp.huber((X @ cx - b) * HA2KCAL / C.SOFT_NORM_TOL_KCAL, 1.0)
        EX = self.D.exchange_matrix()[self.exx_mask]
        exx_tr = D.exx[self.exx_mask]
        xerr = cp.multiply(EX[:, 0] + EX[:, 1:] @ cx - exx_tr, 1.0 / (self.exx_tol * np.abs(exx_tr)))
        obj += self.exx_w * cp.sum(cp.huber(xerr, 1.0))
        obj += lam1 * cp.norm1(x) + lam2 * cp.sum_squares(x)
        M, b, lab = cs.all_rows(margin)
        cons = [M @ x <= b, cp.abs(x) <= C.COEF_BOUND, cp.abs(ct - c0[A.NX:]) <= trust, x[A.N - 1] >= C.KAPPA_MIN, x[A.N - 1] <= 1]
        Aeq, beq = norms.equalities()
        cons.append(Aeq @ x == beq)
        if (~free).any():
            cons.append(x[np.where(~free)[0]] == 0)
        pr = cp.Problem(cp.Minimize(obj), cons)
        _solve(pr)
        if x.value is None:
            raise RuntimeError("QP infeasible or failed: " + pr.status)
        duals = {}
        d = np.maximum(cons[0].dual_value, 0)
        for f in np.unique(lab):
            duals[f] = float(d[lab == f].sum())
        return np.array(x.value), duals


def _solve(pr):
    last = None
    for solver, kw in ((cp.CLARABEL, dict(max_iter=400)),
                       (cp.CLARABEL, dict(max_iter=800, tol_gap_abs=1e-6, tol_gap_rel=1e-6, tol_feas=1e-7)),
                       (cp.SCS, dict(eps=1e-7, max_iters=200000))):
        try:
            pr.solve(solver=solver, **kw)
            if pr.status in ("optimal", "optimal_inaccurate"):
                return
        except cp.error.SolverError as ex:
            last = ex
    raise RuntimeError(f"all QP solvers failed ({last}); status {pr.status}")


def _huber(z):
    z = np.abs(z)
    return np.where(z <= 1, z * z, 2 * z - 1)


def solve_scp(obj, cs, c0, lam1=0.0, free=None, iters=C.SCP_ITERS, trust=C.TRUST, log=print):
    free = np.ones(A.N, bool) if free is None else free
    c, f = np.array(c0, float), obj.total(c0, lam1)
    duals = {}
    Aeq, beq = norms.equalities()
    projected = bool(np.abs(Aeq @ c - beq).max() < 1e-8)
    for it in range(iters):
        for _ in range(25):
            cn, duals = obj.qp(c, trust, lam1, free, cs)
            if cs.clean(cn):
                break
        fn = obj.total(cn, lam1)
        log(f"    scp {it}: objective {f:.5f} -> {fn:.5f} trust {trust:.3f}")
        if fn < f - 1e-9 or not projected:
            projected = True
            gain = abs(f - fn)
            c, f = cn, fn
            trust = min(trust * 1.5, 2.0)
            if gain < 1e-6 * max(f, 1):
                break
        else:
            trust *= 0.4
            if trust < 1e-3:
                break
    return c, f, duals


def select_support(obj, cs, c_lin, lams=(1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1), folds=4, seed=0, log=print):
    rng = np.random.default_rng(seed)
    R = len(obj.D.ref)
    fold = rng.permutation(R) % folds
    base = obj.rowW.copy()
    res = {}
    for lam in lams:
        errs = []
        for k in range(folds):
            obj.rowW = np.where(fold == k, 0.0, base)
            c, _ = obj.qp(c_lin, 0.5, lam, np.ones(A.N, bool), cs)
            e = obj.D.errors_kcal(c) * obj.scale / C.HUBER_KCAL
            h = np.where(fold == k, obj.wt * _huber(e), 0.0).sum() / max((fold == k).sum() / R, 1e-9)
            errs.append(h)
        res[lam] = (np.mean(errs), np.std(errs) / np.sqrt(folds))
        log(f"    L1 lambda {lam:g}: cv {res[lam][0]:.4f} +/- {res[lam][1]:.4f}")
    obj.rowW = base
    best = min(res, key=lambda l: res[l][0])
    thr = res[best][0] + res[best][1]
    lam = max(l for l in lams if res[l][0] <= thr)
    c, _ = obj.qp(c_lin, 0.5, lam, np.ones(A.N, bool), cs)
    free = np.abs(c) > 1e-3
    return free, lam, res


def bootstrap(obj, cs, c, free, B=C.BOOTSTRAPS, seed=0, log=print):
    rng = np.random.default_rng(seed)
    base = obj.rowW.copy()
    outs, certified = [], 0
    for b in range(B):
        w = np.zeros(len(base))
        for cat in obj.cats:
            idx = np.where(obj.D.cat == cat)[0]
            pick = rng.choice(idx, size=len(idx), replace=True)
            np.add.at(w, pick, 1.0)
        obj.rowW = w
        for _ in range(25):
            cb, _ = obj.qp(c, 0.2, 0.0, free, cs)
            if cs.clean(cb):
                break
        outs.append(cb)
        certified += all(r["ok"] for r in K.certify_all(cb).values())
    obj.rowW = base
    outs = np.array(outs)
    sign_ok = np.mean(np.sign(outs) == np.sign(c)[None, :], axis=0)
    return dict(mean=outs.mean(0), sd=outs.std(0), sign_agreement=sign_ok, certified_fraction=certified / B)
