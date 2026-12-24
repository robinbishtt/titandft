import os, sys, json, hashlib, importlib.util, ctypes, subprocess
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
import pytest
from titan_dft.core import ansatz as A, codegen

CACHE = os.environ.get("TITAN_TEST_CACHE", "/tmp/titan_cache")


def feasible_random_c(seed=0, scale=0.05):
    return np.random.default_rng(seed).normal(size=A.N) * scale


@pytest.fixture(scope="session")
def gen():
    c = feasible_random_c()
    sha = hashlib.sha256(json.dumps([float(x) for x in c]).encode()).hexdigest()[:16]
    d = os.path.join(CACHE, sha)
    os.makedirs(d, exist_ok=True)
    py, cf, so = (os.path.join(d, n) for n in ("titan_pyscf.py", "titan_xc.c", "libtitan_dft.so"))
    if not os.path.exists(so):
        g = codegen.generate(c)
        open(py, "w").write(g["py"]); open(cf, "w").write(g["c"])
        subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so, cf, "-lm"])
    spec = importlib.util.spec_from_file_location("titan_gen", py)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return dict(c=c, mod=mod, lib=ctypes.CDLL(so))
