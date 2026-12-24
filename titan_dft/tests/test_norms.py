import numpy as np
from titan_dft.core import ansatz as A, norms


def test_hartree_energies_match_known_values():
    for k, ref in (("1s", 5 / 16), ("2s", 77 / 1024)):
        _, _, mj = norms.hydrogenic(k)
        assert abs(-mj - ref) < 2e-6, (k, -mj, ref)


def test_feasibility_of_hydrogenic_equalities_with_constraints():
    import cvxpy as cp
    from titan_dft.core import constraints as K
    Aeq, beq = norms.equalities()
    cs = K.CutSet()
    x = cp.Variable(A.N)
    for _ in range(6):
        M, b, _l = cs.all_rows()
        t = cp.Variable()
        pr = cp.Problem(cp.Minimize(t + 1e-6 * cp.sum_squares(x)), [M @ x <= b, cp.abs(Aeq @ x - beq) <= t])
        pr.solve(solver=cp.CLARABEL)
        if cs.propose(np.array(x.value)) < 1e-7:
            break
    print("max equality residual (Ha):", t.value)
    assert t.value < 1e-5
