# Checking the transform

| Command from the checkout root | What it checks |
|---|---|
| `python -m snqft.verify_transform --out build/report/finite_transform.json` | All columns of the finite-angle transform model against independent irrep matrices at n = 2, 3, 4, 5 and epsilon = 0.001. |
| `python -m snqft.simulate --out build/report` | The ideal-angle construction on all columns and finite-angle errors of individual levels. |
| `python -m snqft.verify --n 1000 --out build/report` | Integer angles, compiled arithmetic and reversibility at the requested widths. |
| `python -m snqft.verify_grow --n 16 --processes 1 --out build/report/grow_gate_checks.json` | Grow's counted gate lists on the inputs that occur. |
| `python -m benchmarks.grow.model_on_all_shapes 16 15 --out build/report/model_all_shapes_n16.json` | Grow's integer model against the [independent reference](../benchmarks/grow/grow_reference.py) on partitions through 15 boxes. The [bound](grow-angle-bound.md) gives the underlying error argument. |
| `python -m pytest -m slow` | Extended Grow reference, arithmetic and circuit checks, including reduced-width exhaustive tests. |

## The finite-angle check

The checker runs all n! columns at the width selected by `Params.build(n, eps)`. Young rotations use the default hybrid integer function. For the content differences encountered through S5, the relevant nontrivial entries come from the 16-entry table, rounded to b bits. Grow computes its angles with finite-width arithmetic. Fixed Mix rotations use numerical trigonometric values. The check operates on the defining actions of the circuit blocks, including the shape update. Gate-level arithmetic and the large-content series path have separate tests.

After each level, the checker propagates the valid, clean output coherently. It retains a matrix for amplitudes that first leave that space at each level. The norm of the clean error plus the sum of the spectral norms of those matrices bounds the end-to-end error for any norm-preserving continuation of the leaked amplitudes. This is the reported `reuse_upper_bound`. The `recorded_error` is the error when first departures remain in orthogonal records. Comparing the Gram matrix with the identity checks that this accounting preserves norm on the input space. A control test reduces the word to eight bits at S5 and checks that the recorded error exceeds 0.001.

## Reusing generated records

Generated JSON has a companion `.meta.json` with the producer, run parameters, source digest, available Git revision, dependency versions and payload checksum. A plain report computes fresh resource estimates. Add `--include-validation` to import available compatible records from its output directory. Regenerate the records after changing the implementation or environment.
