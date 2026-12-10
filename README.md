# Quantum Fourier transform over the symmetric group

This package estimates logical gates and qubits for the circuit in *An efficient quantum Fourier transform over the symmetric group*, using Qualtran. Inputs are permutations in coset-digit encoding. The estimator supports group sizes from 2 through 10¹².

**To reproduce the manuscript, use the Git tag `v1.0.0`.** Development continues on `main`. The [frozen estimates](snqft/data/paper-v1.json) record the exact counts behind the five manuscript rows and additional comparison sizes.

## Run an estimate

From a checkout with Python 3.13:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -c requirements.lock -e '.[test]'
python -c "from snqft.costs import estimate; r = estimate(1000, 1e-3); print(r['toffoli_class'], r['fixed_rotations'], r['qubits'])"
```

At the manuscript baseline this prints `51009247007 102191 56189`. The three numbers count Toffoli-class gates, fixed-angle rotations and logical qubits. Fixed rotations are counted before synthesis. The cost model and its assumptions are detailed in the [implementation notes](docs/implementation.md).

## Reproduce or improve the estimates

```bash
python -m snqft.report --out build/report
python -m snqft.compare                        # all five manuscript sizes
python -m snqft.compare --n 16 1000 --json     # matched small and large examples
python -m pytest -m 'not slow'
python -m snqft.verify_transform               # every input permutation through S5
```

The report written by the first command includes the cost breakdown and precision budget. The comparison shows the paper value, current value and change under the same size, accuracy and Young-angle variant. At n = 1,000 the Young rotations account for about 84% of the baseline Toffoli-class count. At n = 16 the arithmetic that computes Grow's angles accounts for about 75%.

See the [validation notes](docs/validation.md) for the scope of each check, [CONTRIBUTING.md](CONTRIBUTING.md) for a worked contribution path, and [CITATION.cff](CITATION.cff) for citation metadata.

Released under the [MIT License](LICENSE).
