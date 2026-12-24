import numpy as np

CX = 0.75 * (3.0 / np.pi) ** (1.0 / 3.0)
K3 = 3.0 * np.pi ** 2
GAMMA = (1.0 - np.log(2.0)) / np.pi ** 2
MU = 10.0 / 81.0
ETA = 1e-3
ALPHA_SHIFT = 0.02
DELTA = 1e-3
HA2KCAL = 627.5094740631
RHO_MIN = 1e-10

LO_X = 1.638
ISO_CAP = 1.174
FX_FLOOR = 0.02
G_FLOOR = 0.05
SWITCHES = dict(lo=True, iso_cap=True, monotone=True, fx_floor=True, g_floor=True, g_ceiling=True)
CUT_MARGIN = 2e-4

COEF_BOUND = 20.0
HUBER_KCAL = 3.0
BOOTSTRAPS = 10
SCP_ITERS = 6
SCF_REFIT_ITERS = 2
TRUST = 0.5

ELEMENTS_OK = set("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar".split())
S1_RMSD = 0.15
ATOMS_EXEMPT = True
MAX_NAO = 160
BASIS = "def2-tzvpp"
GRID_LEVEL = 3
MAX_SPECIES = 320
RNG_SEED = 20260607

SOFT_NORM_WEIGHT = 1.0
SOFT_NORM_TOL_KCAL = 1.0
EXX_WEIGHT = 0.05
CAT_BOOST = {"atomization": 5.0}
H_NORM_WEIGHT = 1.0

EXCLUDE_CATS = {"ea", "total_energy"}
VAL_FRACTION = 0.25
USE_KAPPA = True
KAPPA_MIN = 0.0
DF_ABOVE_NAO = 10 ** 9
CACHE_RHO_MIN = 1e-9
SUBSET_WEIGHT = {"PlatonicIG6": 0.3, "PlatonicHD6": 0.3, "PlatonicID6": 0.3}
CORR_W_TERMS = False
