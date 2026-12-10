"""Compare resource estimates against the manuscript release at matched inputs."""

import argparse
import json
from pathlib import Path

from .costs import estimate

BASELINE = Path(__file__).with_name('data') / 'paper-v1.json'
FIELDS = ('b', 'N_rot', 'C_rot', 'toffoli_class', 'qubits', 'fixed_rotations',
          'young_toffoli_class', 'C_rest', 'young_share', 'growth_angles_share')


def metrics(row):
    return {key: (row['N_rot'] * row['C_rot'] if key == 'young_toffoli_class' else row[key])
            for key in FIELDS}


def compare(rows):
    comparisons = []
    for row in rows:
        current = estimate(row['n'], row['eps'], row['angle'])
        paper = metrics(row)
        live = metrics(current)
        comparisons.append(dict(n=row['n'], eps=row['eps'], angle=row['angle'], paper=paper,
                                current=live, delta={k: live[k] - paper[k] for k in FIELDS}))
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', nargs='+', type=int, help='sizes in the baseline (default: the manuscript rows)')
    parser.add_argument('--eps', type=float, default=1e-3)
    parser.add_argument('--angle', default='hybrid')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    baseline = json.loads(BASELINE.read_text())
    sizes = args.n or baseline['manuscript_n']
    available = {r['n']: r for r in baseline['rows'] if r['eps'] == args.eps and r['angle'] == args.angle}
    missing = sorted(set(sizes) - available.keys())
    if missing:
        parser.error(f'no v1.0.0 baseline for n={missing}, eps={args.eps}, angle={args.angle}')
    results = compare([available[n] for n in sizes])
    if args.json:
        print(json.dumps(results, indent=2))
        return
    for row in results:
        print(f"n={row['n']}   eps={row['eps']}   angle={row['angle']}")
        print(f"{'metric':20} {'paper v1.0.0':>38} {'current':>38} {'current - paper':>38}")
        for key in FIELDS:
            values = [row[section][key] for section in ('paper', 'current', 'delta')]
            formatted = [f'{v:.4%}' if key.endswith('_share') else f'{v:,}' for v in values]
            print(f'{key:20} ' + ' '.join(f'{v:>38}' for v in formatted))


if __name__ == '__main__':
    main()
