"""Simulation of the construction for small n: the check of the algorithm itself.

    python -m snqft.simulate [--n 2 3 4 5] [--out build/report]      (n = 6 takes about ten minutes)

Applies Grow, Move, Mix and the amplification rounds of every level to sparse
states in the encoding of Appendix B (contents for P, a flag and the content
register of the new entry for the tests), and compares every column of the
result with F_n built independently from Young's orthogonal form (Eq. 2.5 and
2.12). The Fourier matrix is never used to build the transform.

This is a model of the construction, not a simulation of the Qualtran circuit:
it applies each operation by its defining action. The link to the circuit is
made per operation in the tests (the Young rotation in
tests/correctness/test_young_rotation.py). With `b` given, the rotations use the same
integer angle functions as the circuit (the Young angle variant's `model`, see
`snqft.angles`, and `snqft.grow.model` at the sizes `grow.widths(n, b)`), which is how the
finite-precision error of a level is measured. The update of Q and of the
shape at the end of a level is applied directly, not simulated.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import factorial, sqrt, sin, cos, pi, asin
import numpy as np
from qualtran.bloqs.state_preparation import PrepareUniformSuperposition
from . import angles
from . import grow
from .schedule import k_amp, mix_angle, uniform_phase


def addable(shape):
    result = []
    for row in range(len(shape) + 1):
        col = shape[row] if row < len(shape) else 0
        if row == 0 or shape[row - 1] > col:
            new = list(shape)
            if row == len(new):
                new.append(1)
            else:
                new[row] += 1
            result.append((col - row, tuple(new)))
    return sorted(result)


def corners(shape):
    xs = [c for c, _ in addable(shape)]
    ys = sorted(shape[i] - 1 - i for i in range(len(shape)) if i == len(shape) - 1 or shape[i] > shape[i + 1])
    return xs, ys


@lru_cache(maxsize=None)
def tableaux(n):
    if n == 1:
        return {(1,): [(0,)]}
    out = defaultdict(list)
    for shape, tabs in tableaux(n - 1).items():
        for c, new in addable(shape):
            out[new].extend(t + (c,) for t in tabs)
    return dict(out)


@lru_cache(maxsize=None)
def uniform_matrix(m):
    return PrepareUniformSuperposition(m).tensor_contract()


def accumulate(state, action):
    out = defaultdict(complex)
    for key, amp in state.items():
        for new, coeff in action(key):
            if coeff != 0:
                out[new] += amp * coeff
    return {key: amp for key, amp in out.items() if abs(amp) > 1e-15}


def growth_data(shape, n, b=None):
    xs, ys = corners(shape)
    if b is None:
        from fractions import Fraction

        weights = []
        for i, x in enumerate(xs):
            p = Fraction(1)
            others = xs[:i] + xs[i + 1 :]
            for y, z in zip(ys, others):
                p *= Fraction(abs(x - y), abs(x - z))
            weights.append(float(p))
        return [x + n for x in xs], [
            2 * asin(sqrt(min(1, p / sum(weights[i:])))) for i, p in enumerate(weights)
        ]
    codes = [x + n for x in xs]
    g = grow.GrowWidths.of(n, b, (2 * n).bit_length())
    angles = grow.model(
        codes, [y + n for y in ys], [1] * len(xs), [1] * len(ys), w=g.w, b=b, F=g.F, fs=g.fs, fz=g.fz
    )
    return codes, [4 * pi * a / 2**b for a in angles]


def young_coefficients(delta, b=None, angle=angles.DEFAULT):
    """R(sigma_i)|P> = diag |P> + off |sigma_i P> for the content difference delta = c(i+1) - c(i).

    Eq. (2.12): diag = 1/delta and off = sqrt(1 - 1/delta^2). With b given,
    the angle arcsin(1/|delta|) is the b-bit value that the circuit computes
    (the integer model of the angle variant `angle`).
    tests/correctness/test_young_rotation.py checks that the Young rotation of the circuit
    has exactly these coefficients.
    """
    r = abs(delta)
    t = asin(1 / r) if b is None else 2 * pi * angles.get(angle).model(r, b) / 2**b
    return sin(t) * (1 if delta > 0 else -1), (0.0 if r == 1 else cos(t))


def attempt(state, m, n, shape, b=None, inverse=False, angle=angles.DEFAULT):
    xs, angles = growth_data(shape, n, b)

    def grow(st, adj):
        def copy(key):
            tab, d, f, a = key
            return [((tab, d, f, a ^ tab[-1]), 1)]

        if adj:
            st = accumulate(st, copy)
        for x, phi in (list(zip(xs, angles))[::-1] if adj else zip(xs, angles)):
            phi = -phi if adj else phi
            c, s = cos(phi / 2), sin(phi / 2)
            if abs(c) < 1e-15:
                c = 0.0
            if abs(s) < 1e-15:
                s = 0.0

            def action(key):
                tab, d, f, a = key
                if tab[-1] == 0:
                    return [(key, c), ((tab[:-1] + (x,), d, f, a), s)]
                if tab[-1] == x:
                    return [(key, c), ((tab[:-1] + (0,), d, f, a), -s)]
                return [(key, 1)]

            st = accumulate(st, action)
        return st if adj else accumulate(st, copy)

    def move(st, adj):
        for i in (range(1, m) if adj else reversed(range(1, m))):

            def action(key):
                tab, d, f, a = key
                if d + 1 > i:
                    return [(key, 1)]
                if i == 1:
                    return [(key, -1 if tab[0] == n - 1 else 1)]
                x, y = tab[i - 2 : i]
                delta = y - x
                if not delta:
                    raise ValueError('duplicate adjacent content outside simulator domain')
                diag, off = young_coefficients(delta, b, angle)
                swapped = tab[: i - 2] + (y, x) + tab[i:]
                return [(key, diag), ((swapped, d, f, a), off)]

            st = accumulate(st, action)
        return st

    def mix(st, adj):
        alpha = mix_angle(m)
        c, s = cos(alpha / 2), sin(alpha / 2)
        flag = np.array([[c, s], [-s, c]])
        digit = uniform_matrix(m).conj().T * np.exp(1j * uniform_phase(m))
        if adj:
            flag = flag.conj().T
            digit = digit.conj().T

        def action(key):
            tab, d, f, a = key
            return [((tab, j, g, a), digit[j, d] * flag[g, f]) for j in range(len(digit)) for g in range(2)]

        return accumulate(st, action)

    if inverse:
        return grow(move(mix(state, True), True), True)
    return mix(move(grow(state, False), False), False)


def level(state, m, n, shape, b=None, angle=angles.DEFAULT):
    st = attempt(state, m, n, shape, b, angle=angle)
    for _ in range(k_amp(m)):
        st = {key: (-amp if key[1] == 0 and key[2] == 0 else amp) for key, amp in st.items()}
        st = attempt(st, m, n, shape, b, True, angle=angle)
        st = {key: (-amp if key[2] == 0 and key[0][-1] == 0 else amp) for key, amp in st.items()}
        st = attempt(st, m, n, shape, b, angle=angle)
        st = {key: -amp for key, amp in st.items()}
    return st


def transform(n, digits):
    """Ideal construction, with norm/ancilla checks at every induction level."""
    st = {((0,), (0,), (1,)): 1 + 0j}
    for m, digit in enumerate(digits, 2):
        out = defaultdict(complex)
        for (P, Q, shape), amp in st.items():
            initial = {(tuple(n + c for c in P[1:]) + (0,), digit, 0, 0): amp}
            evolved = level(initial, m, n, shape)
            transitions = dict(addable(shape))
            for (tab, d, f, a), value in evolved.items():
                if d or f or a - n not in transitions:
                    if abs(value) > 2e-12:
                        raise AssertionError(('unclean level', m, tab, d, f, a, value))
                    continue
                Pnew = (0,) + tuple(c - n for c in tab)
                out[(Pnew, Q + (a - n,), transitions[a - n])] += value
        st = out
    return st


def reference_column(n, digits):
    """Independent full-irrep matrix product, without growth or amplification."""
    result = {}
    for shape, tabs in tableaux(n).items():
        dim = len(tabs)
        indices = {t: i for i, t in enumerate(tabs)}
        rho = np.eye(dim)
        sigmas = {}
        for i in range(1, n):
            mat = np.zeros((dim, dim))
            for j, t in enumerate(tabs):
                delta = t[i] - t[i - 1]
                mat[j, j] = 1 / delta
                if abs(delta) > 1:
                    u = t[: i - 1] + (t[i], t[i - 1]) + t[i + 1 :]
                    mat[indices[u], j] = sqrt(1 - 1 / delta**2)
            sigmas[i] = mat
        for m, d in enumerate(digits, 2):
            for i in reversed(range(d + 1, m)):
                rho = sigmas[i] @ rho
        for i, P in enumerate(tabs):
            for j, Q in enumerate(tabs):
                result[(P, Q, shape)] = sqrt(dim / factorial(n)) * rho[i, j]
    return result


def level_error(m, shape, b, n=4, angle=angles.DEFAULT):
    pairs = []
    allkeys = set()
    goodkeys = set()
    for tab, d in product(tableaux(m - 1)[shape], range(m)):
        initial = {(tuple(n + c for c in tab[1:]) + (0,), d, 0, 0): 1.0}
        exact = level(initial, m, n, shape)
        approx = level(initial, m, n, shape, b, angle)
        pairs.append((exact, approx))
        allkeys.update(exact)
        allkeys.update(approx)
        goodkeys.update(exact)
    keys = sorted(allkeys)
    delta = np.array([[a.get(k, 0) - e.get(k, 0) for e, a in pairs] for k in keys])
    leak = np.array([[a.get(k, 0) for e, a in pairs] for k in keys if k not in goodkeys])
    return np.linalg.norm(delta, 2), np.linalg.norm(leak, 2) if len(leak) else 0.0


def validation_summary(ns=(2, 3, 4, 5)):
    result = {'ideal_transforms': [], 'finite_precision_levels': []}
    for n in ns:
        actual = []
        expected = []
        for digits in product(*(range(m) for m in range(2, n + 1))):
            got = transform(n, digits)
            want = reference_column(n, digits)
            keys = sorted(want)
            actual.append([got.get(k, 0) for k in keys])
            expected.append([want[k] for k in keys])
        a = np.array(actual).T
        e = np.array(expected).T
        result['ideal_transforms'].append(
            dict(
                n=n,
                columns=len(actual),
                max_entry_error=float(np.max(np.abs(a - e))),
                operator_error=float(np.linalg.norm(a - e, 2)),
                unitarity_error=float(np.linalg.norm(a.conj().T @ a - np.eye(len(actual)), 2)),
            )
        )
    for m in (2, 3, 4):
        for shape in tableaux(m - 1):
            row = dict(m=m, shape=shape)
            for b in (8, 16):
                error, leak = level_error(m, shape, b)
                row[str(b)] = dict(F=grow.widths(4, b)['F'], operator_error=float(error), leakage_amplitude=float(leak))
            result['finite_precision_levels'].append(row)
    return result


if __name__ == '__main__':
    import argparse, json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--n', type=int, nargs='+', default=[2, 3, 4, 5])
    parser.add_argument('--out', type=Path, default=Path('build/report'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from .provenance import write_record
    write_record(args.out / 'simulation.json', validation_summary(tuple(args.n)), 'snqft.simulate', dict(n=args.n))
