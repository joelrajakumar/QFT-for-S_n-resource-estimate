# Contributing

Issues and pull requests are welcome. For an incorrect estimate, include the commit, group size, epsilon, Young-angle variant and observed output. For a proposed optimization, include the command that reproduces the change and its mathematical or circuit-level justification.

## Example contribution — a cheaper Young-angle circuit

1. Implement an `AngleVariant` following the contract in [angles.py](snqft/angles.py). The existing `Hybrid` implementation shows how to expose the integer model, the reversible program and any table to the verifier. A new variant needs its own name and a justified error bound in units of one angle-register step.
2. Register the instance in `angles.VARIANTS`. Start with a small case, for example `python -m snqft.verify --n 16 --angle my_variant --out build/verify`, substituting the registered name. Check the table, compiled circuit, uncompute and numerical error where applicable.
3. Compare your variant and the default at the same input using `estimate(1000, 1e-3, angle='my_variant')` and `estimate(1000, 1e-3, angle='hybrid')`. Report the precision each variant requires, the Toffoli-class count, qubits and fixed rotations. The `snqft.compare` command compares versions for variants already present in the paper snapshot.
4. Run `python -m pytest`. Put new mathematical or circuit checks under `tests/correctness/`. For intentional resource changes update the affected rows of `tests/resource_regression/current.json` and explain their deltas in the pull request. The manuscript snapshot and release tag stay fixed.

## Reproducing and citing releases

Use `git switch --detach v1.0.0` in a fresh clone to reproduce the manuscript. Use `git switch main` to resume development. Record the commit, epsilon, variant and package versions with any new results. Use a new version and tag for later releases. For a public archival release, link the repository in Zenodo before publishing its GitHub release, then cite the DOI assigned to that specific version in the paper.
