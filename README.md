# TITAN DFT

TITAN DFT is a certified semilocal meta-GGA exchange-correlation functional and
reproducible CPU-only fitting/evaluation toolkit. The analytic exchange and
correlation ansatz is constrained by exact Bernstein polynomial certificates
(Lieb-Oxford, iso-orbital cap, uniform electron gas, slowly-varying gradient
expansion, monotonicity and density floors) and fitted on leak-free ACCDB
reaction energies plus exact one-electron appropriate norms.

## Layout

- `titan_dft/core/` — ansatz, symbolic code generation, constraints, norms, configuration
- `titan_dft/data/` — ACCDB readers, subset overlap filtering, reaction pool construction
- `titan_dft/fitting/` — sequential convex fit, pruning, SCF refit
- `titan_dft/evaluation/` — sanity gate, ablations, error decomposition
- `titan_dft/scripts/` — dataset preparation and benchmark runner
- `titan_dft/tests/` — unit and integration tests

## Requirements

Python 3.12 with `numpy`, `scipy`, `sympy`, `cvxpy`, `pytest`, `pyscf`, and `gcc`
(for compiling the generated C kernel).

## Tests

```bash
python -m pytest titan_dft/tests -q
```

## License

See `LICENSE`.
