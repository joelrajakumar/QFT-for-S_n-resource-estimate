"""All-column finite-angle check. Run from a checkout of snqft-resources.

python -m snqft.verify_transform

At each level keep the full amplitudes from snqft.simulate.level. Propagate
the valid clean output through the next level with all interference intact.
Keep a separate matrix for each first departure from the clean valid space.
These matrices give an end-to-end error bound for any norm-preserving
continuation of the leaked components, including coherent workspace reuse.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import factorial
import numpy as np
from snqft.params import Params
from snqft.simulate import addable, level, reference_column, tableaux


def basis_columns(n):
    return list(product(*(range(m) for m in range(2, n + 1))))


def spectral_norm(matrix):
    return np.linalg.norm(matrix, ord=2) if matrix.size else 0.0


def check(n, eps=1e-3, bits=None):
    if not 2 <= n <= 5:
        raise ValueError("all-column check supports sizes 2 through 5")
    p = Params.build(n, eps)
    b = p.b if bits is None else bits
    digits = basis_columns(n)
    dimension = factorial(n)
    identity = np.eye(dimension)

    @lru_cache(maxsize=None)
    def transition(m, shape, left, digit):
        tab = tuple(n + c for c in left[1:]) + (0,)
        return level({(tab, digit, 0, 0): 1.0}, m, n, shape, b, angle=p.angle)

    # Columns label the original input permutations. The key keeps the future
    # digits, both tableaux and the retained shape. The first box has content 0.
    clean = {(ds, (0,), (0,), (1,)): identity[i] for i, ds in enumerate(digits)}
    rejected = []
    for m in range(2, n + 1):
        next_clean = defaultdict(lambda: np.zeros(dimension, dtype=complex))
        failed = defaultdict(lambda: np.zeros(dimension, dtype=complex))
        for (future, left, right, shape), row in clean.items():
            successors = dict(addable(shape))
            for (tab, d, f, a), amplitude in transition(m, shape, left, future[0]).items():
                content = a - n
                left_out = (0,) + tuple(x - n for x in tab)
                new_shape = successors.get(content)
                if d == 0 and f == 0 and new_shape is not None and left_out in tableaux(m)[new_shape]:
                    key = (future[1:], left_out, right + (content,), new_shape)
                    next_clean[key] += amplitude * row
                else:
                    # Retain full raw labels before shape completion. A unitary
                    # completion preserves the Gram matrix of these components.
                    key = (future[1:], right, shape, tab, d, f, a)
                    failed[key] += amplitude * row
        clean = next_clean
        rejected.append(np.asarray(list(failed.values())).reshape(-1, dimension))

    targets = [reference_column(n, ds) for ds in digits]
    labels = sorted(targets[0])
    assert len(labels) == dimension
    assert {(left, right, shape) for _, left, right, shape in clean}.issubset(labels)
    reference = np.array([[col[label] for col in targets] for label in labels])
    result = np.stack([clean.get(((), *label), np.zeros(dimension)) for label in labels])
    clean_error = result - reference
    leakage = np.vstack(rejected)
    full = np.vstack([result, leakage])
    gram_defect = spectral_norm(full.conj().T @ full - identity)
    assert gram_defect < 1e-11
    # Exact for retaining orthogonal first-leakage records. For the in-place
    # layout, continuations of distinct rejected terms can interfere. Bound
    # that case too, using the norms of their complete column matrices.
    recorded_error = spectral_norm(np.vstack([clean_error, leakage]))
    reuse_bound = spectral_norm(clean_error) + sum(map(spectral_norm, rejected))
    if bits is None:
        assert reuse_bound < eps
    return dict(n=n, b=b, columns=dimension, clean_error=float(spectral_norm(clean_error)),
                leakage=float(spectral_norm(leakage)), recorded_error=float(recorded_error),
                reuse_upper_bound=float(reuse_bound), gram_defect=float(gram_defect))


if __name__ == '__main__':
    import argparse
    import json
    from pathlib import Path

    from .provenance import write_record

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--n', type=int, choices=range(2, 6), nargs='+', default=[2, 3, 4, 5])
    parser.add_argument('--eps', type=float, default=1e-3)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    rows = [check(n, args.eps) for n in args.n]
    print(json.dumps(rows, indent=2))
    if args.out:
        write_record(args.out, rows, 'snqft.verify_transform', dict(n=args.n, eps=args.eps))
