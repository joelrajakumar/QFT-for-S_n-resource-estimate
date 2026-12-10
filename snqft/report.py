"""The numbers of the paper, regenerated: `python -m snqft.report [--out build/report]`.

Writes `table2.md` and `table2.json`. With --include-validation, if `verification.json`
(written by `python -m snqft.verify`) or `simulation.json` (written by
`python -m snqft.simulate`) is present in the output directory, its results
are included, and so are the records of Grow's checks (`model_all_shapes_n*.json`
from `benchmarks/grow/model_on_all_shapes.py`, `grow_gate_checks.json`
from `python -m snqft.verify_grow`). Every row names the circuit that computes
the angle of a Young rotation (`snqft.angles`): the default (a 16-entry table
for r < 16, the series in 1/r above) and the arithmetic-only one.
"""

import argparse
import json
import math
import re
import platform
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

from . import angles
from .costs import estimate
from .params import FIXED_SHARE
from .provenance import read_record, write_record

#: The rows of Table 2 of the paper.
TABLE2_N = (10**2, 10**3, 10**4, 10**5, 10**6)
TABLE2_EPS = 1e-3
#: Sizes of practical interest.
SMALL_N = (16, 32, 64, 100, 300, 1000)
#: Further sizes and accuracies, for orientation.
OTHER = ((8, 1e-3), (10**6, 1e-6), (10**6, 1e-9), (10**6, 1e-12), (10**9, 1e-3), (10**12, 1e-3))
#: The arithmetic-only variant reported alongside the default.
ARITHMETIC_ONLY = 'cordic'



def sci(x, digits: int = 3) -> str:
    """Three significant figures, as in the paper: 2.03e7. Small integers are printed exactly."""
    if isinstance(x, int) and abs(x) < 10**4:
        return str(x)
    mantissa, exponent = f'{Decimal(x):.{digits - 1}e}'.split('e')
    return f'{mantissa}e{int(exponent)}'


def size(n: int) -> str:
    """10^6 for powers of ten, the integer otherwise."""
    k = len(str(n)) - 1
    return f'10^{k}' if k >= 2 and n == 10 ** k else str(n)


def table2_row(r) -> tuple:
    """One row of Table 2, formatted as in the paper."""
    return (size(r['n']), str(r['b']), sci(r['N_rot']), sci(r['C_rot']), sci(r['toffoli_class']),
            sci(r['fixed_rotations']), sci(r['qubits']))  # fmt: skip


HEAD = ('n', 'b', 'N_rot', 'C_rot', 'Toffoli-class', 'fixed rotations', 'qubits')


def _table(header, rows) -> str:
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows]
    return '\n'.join(out) + '\n'


def describe(name: str) -> str:
    v = angles.get(name)
    kind = 'arithmetic only' if v.arithmetic_only else '16-entry table for r < 16, series in 1/r above'
    return f'`{name}` ({kind}; claimed error {v.error_bound} units of 2^-b)'


def grow_checks(verification, model_records, gate_records) -> str:
    """The checks of Grow's angles: the function, the gate lists, the accuracy on shapes."""
    out = [
        "Angles of Grow. The function is fixed by benchmarks/grow/grow_reference.py and its "
        'error, at most E_GROW = 0.67 units of 2^-b on every shape, is proved in docs/grow-angle-bound.md. The '
        "circuit is checked to compute that function: the package's integer model against the "
        'reference on every shape (`model_on_all_shapes.py`), and the counted gate lists on the '
        'inputs that occur (`python -m snqft.verify_grow`); at reduced sizes the whole circuit on '
        'every register value (`pytest tests/correctness/test_grow_reference.py`).\n'
    ]
    if model_records:
        out.append(_table(
            ('n', 'b', 'coverage', 'shapes', 'differences', 'sha256 of all angles', 'seconds'),
            [(size(m['n']), m['b'], m['coverage'], f"{m['shapes']:,}", m['differences'],
              m['sha256_of_all_angles'][:16] + '...', m['seconds']) for m in model_records],
        ))  # fmt: skip
    if gate_records:
        out.append(_table(
            ('n', 'coverage', 'program inputs that occur (distinct ones run)', 'mismatches', 'scratch not returned', 'inputs changed', 'seconds'),
            [(size(g['n']), g['coverage'],
              f"{sum(e['occurrences'] for e in g['evaluations'].values()):,} "
              f"({sum(e['evaluated'] for e in g['evaluations'].values()):,})",
              sum(g['mismatches'].values()), g['scratch_not_returned'], g['inputs_changed'], g['seconds'])
             for g in gate_records],
        ))  # fmt: skip
    grow = [v for v in verification if v['check'] == "Grow's angles" and v['eps'] == TABLE2_EPS]
    progs = {v['n']: v for v in verification if v['check'] == "circuits of Grow's arithmetic"}
    if grow:
        out.append('Accuracy against exact arithmetic (a consequence of the lemma, checked here as well):\n')
        out.append(_table(
            ('n', 'shapes checked', 'largest error (units of 2^-b)', 'bound', 'programs vs models, 512 random inputs each'),
            [(size(v['n']), f"{v['shapes']:,}", f"{max(v['error_max_small_shapes'], v['error_max_large_shapes']):.5f}",
              v.get('bound', 0.67),
              'all agree' if v['n'] in progs and not any(progs[v['n']]['circuit_mismatches'].values())
              else 'see verification.json') for v in grow],
        ))  # fmt: skip
    return '\n'.join(out)


def to_markdown(rows, alt, small, other, verification=(), simulation=None, model_records=(), gate_records=()) -> str:
    out = ['# Resources of the quantum Fourier transform over S_n\n']
    out.append(
        f"Generated by `python -m snqft.report` with qualtran {version('qualtran')} and Python "
        f"{platform.python_version()}. Gate and qubit counts are Qualtran's (`QECGatesCost`, "
        '`QubitCount`).\n\n'
        'Conventions. *Toffoli-class* = Toffoli + temporary AND + controlled swap, each counted as '
        'one; the measurement-based inverse of a temporary AND is free. Qualtran counts the '
        'approximate controlled swaps of a lookup (`QROAMClean`) as 4 T gates each; they are '
        'converted back at 4 T per Toffoli-class gate. As a CCZ count, the Toffoli-class count is '
        'the number of CCZ states; as a T count, 4 T per Toffoli-class gate plus the 2 T gates of '
        'preparing and unpreparing the phase-gradient state. Rotations by fixed angles are counted '
        'separately and not converted into T gates. Clifford gates are reported for the angle of a '
        'Young rotation only. Depth is not reported. The input is the permutation given by its '
        'coset digits. Qubit counts are upper bounds for this implementation: in the compiled '
        'arithmetic every AND result keeps its qubit until it is uncomputed, and a XOR or NOT '
        'result takes over the qubit of an operand that is not read again.\n'
    )

    variant = rows[0]['angle']
    out.append(f'## Table 2 of the paper (eps = {TABLE2_EPS:g})\n')
    out.append(f'Angle of a Young rotation: {describe(variant)}.\n')
    out.append(_table(HEAD, [table2_row(r) for r in rows]))
    out.append(
        'b: bits of a computed rotation angle. N_rot: Young rotations. C_rot: Toffoli-class gates '
        'of one Young rotation, including the update of its control. Exact integers are in '
        '`table2.json`.\n'
    )
    if alt:
        out.append(f'The same with the arithmetic-only angle, {describe(alt[0]["angle"])}:\n')
        out.append(_table(HEAD, [table2_row(r) for r in alt]))

    out.append('## The gate count as N_rot * C_rot + C_rest (Theorem 4.3)\n')
    out.append(_table(
        ('n', 'angle', 'N_rot * C_rot', 'C_rest', 'C_rest / n^2', 'share of the Young rotations',
         'C_angle', 'C_unangle'),
        [(size(r['n']), r['angle'], sci(r['N_rot'] * r['C_rot']), sci(r['C_rest']),
          sci(r['C_rest'] / r['n'] ** 2), f"{100 * r['young_share']:.4f}%", r['C_angle'], r['C_unangle'])
         for r in rows + alt],
    ))  # fmt: skip
    out.append(
        'C_rest / n^2 grows only polylogarithmically (Lemma B.1). C_angle is the cost of computing '
        'the angle of a Young rotation, C_unangle of uncomputing it; a Young rotation does each '
        'once, so C_rot = C_angle + C_unangle + O(b + log n).\n'
    )
    parts = [k for k in rows[-1]['C_rest_by_part'] if any(r['C_rest_by_part'][k] for r in rows)]
    out.append(f'C_rest by part, in percent of the total Toffoli-class count (angle `{variant}`):\n')
    out.append(_table(
        ['n'] + parts,
        [[size(r['n'])] + [f"{100 * r['C_rest_by_part'][k] / r['toffoli_class']:.2g}" for k in parts] for r in rows],
    ))  # fmt: skip

    out.append('## The angle of a Young rotation: tables, Clifford and T gates\n')
    out.append(_table(
        ('n', 'angle', 'b', 'table entries', 'C_angle + C_unangle', 'their Clifford gates',
         'their T gates (in Toffoli-class at 4 T each)'),
        [(size(r['n']), r['angle'], r['b'], f"{r['table_entries']:,}" if r['table_entries'] else '-',
          r['C_angle'] + r['C_unangle'], sci(r['angle_cliffords']), r['angle_t']) for r in rows + alt],
    ))  # fmt: skip
    out.append(
        'The default angle is read from a 16-entry table for r < 16 and otherwise computed from '
        'ceil(b / 8) terms of the series of arcsin in 1/r, at every n; C_rot is within 1% of '
        'w b^2 / 8 + 4b + 8w, w = floor(log2 n) + 2 (tests/correctness/test_grow.py). The table is the same '
        'at every n, so each Young rotation takes polylog(n / eps) gates of every kind (Theorem 1.1).\n'
    )

    out.append('## Qubits\n')
    out.append(_table(
        ('n', 'total', 'two tableaux', 'shape', 'workspace', 'total / (n log2 n)', 'peak during',
         "scratch of Grow's angle program"),
        [(size(r['n']), sci(r['qubits']), sci(r['qubits_tableaux']), sci(r['qubits_shape']),
          sci(r['qubits_workspace']), f"{r['qubits'] / (r['n'] * math.log2(r['n'])):.3f}",
          r['qubit_peak_phase'], sci(r['grow_angle_program_scratch'])) for r in small + rows[1:]],
    ))  # fmt: skip
    out.append(
        'The tableaux use n (floor(log2 n) + 2) + (n - 1) ceil(log2 u) qubits, with u the largest '
        "number of removable boxes. At every size the peak falls while Grow's angles are computed: "
        'the level\'s registers, the S weights and S angles of Grow, S chain or tail words, and '
        'one call of the angle program (two square roots and the arctangent iteration), whose '
        'scratch is the last column. For n <= 10^4 that scratch is the largest part of the '
        'workspace; for n >= 10^6 the tableaux are most of the total. For n > 64 the total is the '
        'peak of the last level.\n'
    )

    out.append('## Error budget\n')
    out.append(_table(
        ('n', 'angle', 'b', 'Young rotations', 'error bound (units)', 'Grow rotations',
         'error bound (units)', 'their share of eps', 'fixed rotations', 'tolerance for each'),
        [(size(r['n']), r['angle'], r['b'], sci(r['N_rot']), r['young_error_bound'],
          sci(r['computed_angle_rotations'] - r['N_rot']), r['grow_error_bound'],
          f"{r['computed_angle_share']:.3f}", sci(r['fixed_rotations']), sci(r['fixed_rotation_tolerance']))
         for r in rows + alt],
    ))  # fmt: skip
    out.append(
        'A rotation whose angle is off by e units of 2^-b turns is off by at most 2 pi e / 2^b in '
        'operator norm. b is the least number of bits for which the rotations by computed angles, '
        "each at the error bound of its source (the Young angle variant's, enforced by `python -m "
        "snqft.verify`; Grow's, E_GROW = 0.67, proved in docs/grow-angle-bound.md for the "
        "function the circuit computes), use at most "
        f'{1 - FIXED_SHARE:g} of eps. The remaining {FIXED_SHARE:g} eps is for synthesizing the '
        'fixed-angle rotations, including the up to 2b rotations of the phase-gradient state that '
        'Qualtran counts as Clifford, each to the listed tolerance.\n'
    )
    young = [v for v in verification if v['check'] == 'young rotation angle' and v['eps'] == TABLE2_EPS]
    if young:
        out.append('Angles of the Young rotations, checked by `python -m snqft.verify`:\n')
        out.append(_table(
            ('n', 'angle', 'inputs checked', 'coverage', 'circuit vs model', 'scratch returned',
             'table entries / lookups', 'largest error (units of 2^-b)', 'bound', 'share of eps'),
            [(size(v['n']), v.get('angle', ''), f"{v['inputs']:,}", v['coverage'],
              'all agree' if v['circuit_mismatches'] == 0 else f"{v['circuit_mismatches']} bits differ",
              'yes' if not v.get('scratch_not_returned') else f"{v['scratch_not_returned']} bits not",
              (f"{v['table_entries']:,} / " + ('all agree' if not v.get('lookup_mismatches') else
               f"{v['lookup_mismatches']} differ")) if v.get('table_entries') else '-',
              f"{max(-v['error_min'], v['error_max']):.5f}", v.get('error_bound', ''),
              f"{v['share_of_eps']:.3f}") for v in young],
        ))  # fmt: skip
    out.append(grow_checks(verification, model_records, gate_records))

    if simulation:
        out.append('## The construction for small n\n')
        out.append(
            'Every column of the simulated transform (`python -m snqft.simulate`, ideal rotation '
            'angles) against F_n built from the irreducible representations:\n'
        )
        out.append(_table(
            ('n', 'columns (n!)', 'largest entry error', 'operator-norm error'),
            [(r['n'], r['columns'], f"{r['max_entry_error']:.1e}", f"{r['operator_error']:.1e}")
             for r in simulation['ideal_transforms']],
        ))  # fmt: skip

    out.append(f'## Sizes of practical interest (eps = {TABLE2_EPS:g})\n')
    out.append(_table(
        HEAD + ('angle', 'share of the Young rotations', "computing Grow's angles"),
        [table2_row(r) + (r['angle'], f"{100 * r['young_share']:.1f}%", f"{100 * r['growth_angles_share']:.1f}%")
         for r in small],
    ))  # fmt: skip
    out.append(
        "The last column is the computation of Grow's angles over all levels, in percent of the "
        'total.\n'
    )

    out.append('## Other sizes and accuracies\n')
    out.append(_table(
        ('n', 'eps') + HEAD[1:] + ('angle',),
        [(table2_row(r)[0], f"{r['eps']:g}") + table2_row(r)[1:] + (r['angle'],) for r in other],
    ))  # fmt: skip
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default='build/report')
    ap.add_argument('--include-validation', action='store_true',
                    help='include compatible validation records present in the output directory')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [estimate(n, TABLE2_EPS) for n in TABLE2_N]
    alt = [estimate(n, TABLE2_EPS, ARITHMETIC_ONLY) for n in TABLE2_N] if angles.DEFAULT != ARITHMETIC_ONLY else []
    small = [estimate(n, TABLE2_EPS) for n in SMALL_N]
    other = [estimate(n, eps) for n, eps in OTHER]
    inputs = {}
    def evidence(path, producer, default):
        if not args.include_validation or not path.exists():
            return default
        result, meta = read_record(path, producer)
        inputs[path.name] = meta
        return result

    verification = evidence(out / 'verification.json', 'snqft.verify', ())
    simulation = evidence(out / 'simulation.json', 'snqft.simulate', None)
    finite = evidence(out / 'finite_transform.json', 'snqft.verify_transform', ())
    gate_records = evidence(out / 'grow_gate_checks.json', 'snqft.verify_grow', ())
    model_records = []
    if args.include_validation:
        for path in sorted(out.glob('model_all_shapes_n*.json')):
            if re.fullmatch(r'model_all_shapes_n[0-9]+\.json', path.name):
                model_records.append(evidence(path, 'benchmarks.grow.model_on_all_shapes', None))
    parameters = dict(n=list(TABLE2_N), eps=TABLE2_EPS, angle=angles.DEFAULT, alternate=ARITHMETIC_ONLY,
                      small=list(SMALL_N), other=list(OTHER), validation=inputs)
    write_record(out / 'table2.json', dict(table2=rows, arithmetic_only=alt, small=small, other=other),
                 'snqft.report', parameters)
    markdown = to_markdown(rows, alt, small, other, verification, simulation, model_records, gate_records)
    if finite:
        markdown += '\n## All-column finite-angle check\n\n'
        markdown += _table(('n', 'bits', 'columns', 'recorded error', 'workspace-reuse upper bound'),
                           [(r['n'], r['b'], r['columns'], r['recorded_error'], r['reuse_upper_bound'])
                            for r in finite])
    (out / 'table2.md').write_text(markdown + '\nRun parameters and software versions are in `table2.meta.json`.\n')
    print(_table(HEAD, [table2_row(r) for r in rows]))


if __name__ == '__main__':
    main()
