import os
import numpy as np
from titan_dft.core import ansatz as A
from titan_dft.core.config import RHO_MIN, HA2KCAL


_G = {}


def _corr_one(a):
    n, cq, kappa = a
    return n, _G["c"]._corr_species(n, cq, kappa)


class Cache:
    def __init__(self, cache_dir, names, jobs=1):
        self.names = [n for n in names if os.path.exists(self._p(cache_dir, n))]
        self.dir = cache_dir
        self.d = {}
        for n in list(self.names):
            try:
                with np.load(self._p(cache_dir, n)) as z:
                    self.d[n] = {k: z[k] for k in z.files}
            except Exception:
                self.names.remove(n)
        self._ex = None
        self.jobs, self._pool = jobs, None
        if jobs > 1:
            import multiprocessing as mp
            _G["c"] = self
            self._pool = mp.get_context("fork").Pool(jobs)

    def close(self):
        if self._pool is not None:
            self._pool.close(); self._pool = None

    @staticmethod
    def _p(d, n):
        return os.path.join(d, n.replace("/", "_") + ".npz")

    def spins(self, n):
        z = self.d[n]
        if bool(z["restricted"]):
            return (z["ra"], z["saa"], z["ta"]), (z["ra"], z["saa"], z["ta"]), z["saa"] * 0 + z["saa"], True
        return (z["ra"], z["saa"], z["ta"]), (z["rb"], z["sbb"], z["tb"]), z["sab"], False

    def exchange(self):
        if self._ex is None:
            self._ex = {}
            for n in self.names:
                z = self.d[n]
                a, b, _, restricted = self.spins(n)
                tot = np.zeros(1 + A.NX)
                for ch, (r, s, t) in enumerate((a, b)):
                    if restricted and ch == 1:
                        tot = tot + tot_a
                        break
                    m = r > RHO_MIN
                    F = A.ex_features(r[m], s[m], t[m])
                    tot_a = (z["w"][m, None] * F).sum(0)
                    tot = tot + tot_a
                self._ex[n] = tot
        return self._ex

    def _corr_species(self, n, cq, kappa):
        z = self.d[n]
        a, b, sab, restricted = self.spins(n)
        ra, rb = a[0], b[0]
        sig = a[1] + 2 * sab + b[1] if not restricted else 4 * a[1]
        tau = a[2] + b[2]
        m = (ra + rb) > RHO_MIN
        e, J = A.corr_value_jac(np.maximum(ra[m], 1e-12), np.maximum(rb[m], 1e-12), sig[m], tau[m], cq, kappa)
        return (z["w"][m] * e).sum(), (z["w"][m, None] * J).sum(0)

    def correlation(self, cq, kappa=0.0):
        if self._pool is not None:
            return dict(self._pool.map(_corr_one, [(n, cq, kappa) for n in self.names], chunksize=4))
        return {n: self._corr_species(n, cq, kappa) for n in self.names}


class Design:
    def __init__(self, cache, reactions, species_ref=None):
        self.cache = cache
        have = set(cache.names)
        self.rx = [r for r in reactions if all(s in have for _, s in r["terms"])]
        self.dropped = [r["name"] for r in reactions if r not in self.rx]
        idx = {n: i for i, n in enumerate(cache.names)}
        self.S = np.zeros((len(self.rx), len(cache.names)))
        for i, r in enumerate(self.rx):
            for nu, s in r["terms"]:
                self.S[i, idx[s]] += nu
        self.ref = np.array([r["ref"] for r in self.rx]) / HA2KCAL
        self.cat = np.array([r["category"] for r in self.rx])
        self.subset = np.array([r.get("subset", "") for r in self.rx])
        self.val = np.array([r.get("split", "train") == "val" for r in self.rx])
        self.En = self.S @ np.array([cache.d[n]["e_nonxc"] for n in cache.names])
        ex = cache.exchange()
        EX = np.array([ex[n] for n in cache.names])
        self.dX0, self.dX = self.S @ EX[:, 0], self.S @ EX[:, 1:]
        self.exx = np.array([cache.d[n]["exx"] for n in cache.names])
        self.idx = idx

    def correlation(self, cq, kappa=0.0):
        c = self.cache.correlation(cq, kappa)
        Ec = np.array([c[n][0] for n in self.cache.names])
        J = np.array([c[n][1] for n in self.cache.names])
        return self.S @ Ec, self.S @ J, Ec

    def predict(self, c):
        cx, cq = A.split(c)
        dEc, _, _ = self.correlation(cq, A.kap(c))
        return self.En + self.dX0 + self.dX @ cx + dEc

    def errors_kcal(self, c):
        return (self.predict(c) - self.ref) * HA2KCAL

    def exchange_species_error(self, cx):
        ex = self.cache.exchange()
        EX = np.array([ex[n] for n in self.cache.names])
        return EX[:, 0] + EX[:, 1:] @ cx - self.exx


def _exchange_matrix(self):
    ex = self.cache.exchange()
    return np.array([ex[n] for n in self.cache.names])


def _exxabs(self):
    return np.abs(self.exx)


Design.exchange_matrix = _exchange_matrix
Design.exxabs = _exxabs
