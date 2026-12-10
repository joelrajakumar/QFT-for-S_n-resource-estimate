"""Checks of the arithmetic at the sizes of the paper's table.

    python -m snqft.verify [--n 1e3 1e4 1e6 1e9 1e12] [--eps 1e-3] [--angle cordic ...] [--out build/report]

The angle of a Young rotation is a function of one integer, the difference r of
two contents, held in a w-bit register. It can therefore be checked for EVERY
value of the register, for every angle variant of `snqft.angles`, through the
variant's contract alone:

  A. the variant's integer model against arcsin(1/r)/(2 pi) computed to high
     precision, within the variant's claimed error bound;
  B. the compiled circuit's gate list (the gates that are counted), run
     forward on the program's inputs against the model, and then backward,
     with every scratch bit required to return to zero;
  C. every entry of the variant's lookup table, if any, against the reference
     rounded to nearest, and the lookup bloq inside the circuit on every
     address, with its adjoint.

B evaluates the gate list on thousands of inputs at once, one bit of a Python
integer per input, so 2^21 inputs at 64 bits take about a minute. For
n > 10^6 the register is too large to enumerate here and a sample is checked.

The angles of Grow depend on the whole shape and cannot be enumerated. Their
function is fixed by benchmarks/grow/grow_reference.py and its accuracy
proved in lemma.md; that the circuit computes it is checked by
`tests/correctness/test_grow_reference.py` and `snqft.verify_grow` (the gate lists on the inputs
that occur). This module adds the three compiled programs of Grow (step, sum,
angle) on random inputs at full width, and the computed angles against exact
rational arithmetic on every shape with up to 30 boxes and on a set of large
shapes, against the bound E_GROW of the lemma.

All errors are reported in units of 2^-b turns. A rotation whose angle
register is off by e units differs from the ideal rotation by 2 pi e / 2^b in
operator norm.
"""

import argparse
import json
import math
import os
import random
import time
from fractions import Fraction
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp
import numpy as np

from . import angles
from . import fixedpoint as fp
from .params import GROW_ERROR_BOUND, Params
from .reversible import ONE, ZERO, ArithmeticOracle, compile_program, specs
from .schedule import grow_slots, n_rot, register_rotation_count, u_max

CHUNK = 4096  # inputs evaluated together when enumerating the Young register
EXHAUSTIVE_MAX_W = 22  # enumerate registers of up to this many bits
SAMPLE_PREFIX_BITS = 20  # above that, a sample that contains every r < 2^20
GROW_KINDS = ('grow_step', 'sum', 'grow_angle')

# ------------------------------------------------- many inputs at once


def planes(values, nbits):
    """Bit-planes of a sequence of non-negative integers.

    Plane k is a Python integer whose bit j is bit k of values[j].
    """
    count = len(values)
    limbs = []
    for i in range((nbits + 63) // 64):
        if isinstance(values, np.ndarray):
            limbs.append(values if i == 0 else np.zeros(count, dtype=np.uint64))
        else:
            limbs.append(np.array([(v >> (64 * i)) & 0xFFFFFFFFFFFFFFFF for v in values], dtype=np.uint64))
    out = []
    for k in range(nbits):
        bits = ((limbs[k // 64] >> np.uint64(k % 64)) & np.uint64(1)).astype(np.uint8)
        out.append(int.from_bytes(np.packbits(bits, bitorder='little').tobytes(), 'little'))
    return out


def run_program(program, in_planes, mask):
    """Evaluate a straight-line XOR/AND/NOT program on all inputs held in the planes."""
    vals = list(in_planes)
    for op, a in program.ops:
        if op == 'xor':
            vals.append(vals[a[0]] ^ vals[a[1]])
        elif op == 'and':
            vals.append(vals[a[0]] & vals[a[1]])
        else:
            vals.append(mask ^ vals[a[0]])
    return [vals[x] if x >= 0 else (mask if x == ONE else 0) for x in program.output]


def semantics(kind, w, b, values):
    """The integer function that `ArithmeticOracle(kind, w, b)` is specified to compute."""
    names = [name for name, _ in specs(kind, w, b)[0]]
    return ArithmeticOracle(kind, w, b).on_classical_vals(**dict(zip(names, values)), out=0)['out']


@lru_cache(maxsize=4)
def _program(kind, w, b):
    return compile_program(kind, w, b)


def program_mismatches(kind, w, b, inputs):
    """Output bits on which the compiled circuit and the integer algorithm differ.

    `inputs` is a list of tuples, one value per input register.
    """
    program = _program(kind, w, b)
    widths, out_bits = program.widths, specs(kind, w, b)[1]
    mask = (1 << len(inputs)) - 1
    in_planes = []
    for i, width in enumerate(widths):
        in_planes += planes([x[i] for x in inputs], width)
    got = run_program(program, in_planes, mask)
    want = planes([semantics(kind, w, b, x) for x in inputs], out_bits)
    bad = 0
    for g, x in zip(got, want):
        bad |= g ^ x
    return bin(bad).count('1')


# ------------------------------------------------- the angle of a Young rotation


def angle_reference_error(r, t, b):
    """t - 2^b arcsin(1/r)/(2 pi): the error of the b-bit angle t, in units of 2^-b turns."""
    with mp.workprec(b + 48):
        return float(t - mp.asin(mp.mpf(1) / r) / (2 * mp.pi) * mp.mpf(2) ** b)


young_reference_error = angle_reference_error


def gate_list_errors(program):
    """Gates of `program.gates()` that break the stated form (`reversible` module docstring).

    'and', 'xor' and 'not' must target a fresh zero: a wire after the inputs
    that no earlier gate wrote; 'cx' and 'x' must target a scratch wire that an
    earlier gate wrote (they overwrite it in place). Every control must be an
    input, a constant, or an earlier target, and not the gate's own target;
    'and' and 'xor' take two controls, 'not' and 'cx' one, 'x' none. The checks
    below rely on this form.
    """
    nin = sum(program.widths)
    arity = {'and': 2, 'xor': 2, 'not': 1, 'cx': 1, 'x': 0}
    defined = set(range(nin)) | {ZERO, ONE}
    bad = 0
    for gate in program.gates():
        op, target, ctrls = gate[0], gate[1], gate[2:]
        fresh = target not in defined
        if (
            arity.get(op) != len(ctrls)
            or target < nin
            or fresh != (op in ('and', 'xor', 'not'))
            or target in ctrls
            or any(c not in defined for c in ctrls)
        ):
            bad += 1
        defined.add(target)
    return bad


def _apply(gates, vals, mask):
    """XOR each gate's value, recomputed from its controls, into its target (in list order)."""
    for g in gates:
        op = g[0]
        if op == 'and':
            vals[g[1]] ^= vals[g[2]] & vals[g[3]]
        elif op == 'xor':
            vals[g[1]] ^= vals[g[2]] ^ vals[g[3]]
        elif op == 'not':
            vals[g[1]] ^= mask ^ vals[g[2]]
        elif op == 'cx':
            vals[g[1]] ^= vals[g[2]]
        elif op == 'x':
            vals[g[1]] ^= mask
        else:
            raise ValueError(f'unknown gate {op!r}')


def run_gates(program, in_planes, mask):
    """Run the gate list of `program` forward and then backward on bit planes, one plane per wire.

    Forward: every gate XORs its value into its target, as the temporary AND,
    CNOTs and X of `reversible.apply_gate` do: a fresh zero for and/xor/not,
    the overwritten operand for cx/x. The output is read from the output
    wires after the forward pass. Backward: the gate list in reverse, each
    gate applied again, which is what the measurement-based AND^dagger and the
    CNOTs of `reversible.unapply_gate` require to leave a zero. Returns
    (output planes, scratch bits not returned to zero, input bits changed).
    The gate list is read once per pass, so a backward pass that differs from
    the forward one is seen.
    """
    nin = sum(program.widths)
    vals = {ZERO: 0, ONE: mask}
    vals.update(enumerate(in_planes))
    forward = program.gates()
    output = program.wire_output()
    for g in forward:  # wires start at zero; a control never written reads as zero
        for x in g[1:]:
            vals.setdefault(x, 0)
    for x in output:
        vals.setdefault(x, 0)
    _apply(forward, vals, mask)
    out = [vals[x] for x in output]
    backward = program.gates()
    for g in backward:
        for x in g[1:]:
            vals.setdefault(x, 0)
    _apply(reversed(backward), vals, mask)
    scratch = sum(v.bit_count() for x, v in vals.items() if x >= nin)
    changed = sum((vals[i] ^ p).bit_count() for i, p in enumerate(in_planes))
    return out, scratch, changed


def _differing_bits(got, want):
    """Bits on which two lists of planes differ (the shorter one padded with zeros)."""
    size = max(len(got), len(want))
    got, want = list(got) + [0] * (size - len(got)), list(want) + [0] * (size - len(want))
    return sum((g ^ x).bit_count() for g, x in zip(got, want))


def angle_chunk(args):
    """Checks A and B (and the table input) for the register values base .. base + count - 1."""
    variant, w, b, base, count = args
    values = range(base, base + count)
    model = [variant.model(r, b) for r in values]
    res = dict(lo=0.0, hi=0.0, worst_abs=-1.0, worst_r=None, model_at_zero=None, model_out_of_range=0)
    for r, t in zip(values, model):
        if not 0 <= t < 1 << b:
            res['model_out_of_range'] += 1
        if r == 0:  # not a difference of two distinct contents; the angle must be 0
            res['model_at_zero'] = t
            continue
        e = angle_reference_error(r, t, b)
        res['lo'], res['hi'] = min(res['lo'], e), max(res['hi'], e)
        if abs(e) > res['worst_abs']:
            res['worst_abs'], res['worst_r'] = abs(e), r
    res.update(circuit_mismatches=0, scratch_not_returned=0, inputs_changed=0, input_overflow=0, table_input_mismatches=0)
    program = variant.program(w, b)
    table = variant.table(w, b)
    if program is None:
        return res
    inputs = [tuple(variant.program_inputs(r, w, b)) for r in values]
    if table is not None:
        low = len(table) - 1
        res['table_input_mismatches'] = sum(table[r & low] not in x for r, x in zip(values, inputs))
    widths = program.widths
    in_planes = []
    for i, width in enumerate(widths):
        column = [x[i] for x in inputs]
        res['input_overflow'] += sum(not 0 <= v < 1 << width for v in column)
        in_planes += planes([v & ((1 << width) - 1) for v in column], width)
    mask = (1 << count) - 1
    got, scratch, changed = run_gates(program, in_planes, mask)
    res['circuit_mismatches'] = _differing_bits(got, planes([t & ((1 << b) - 1) for t in model], b))
    res['circuit_mismatches'] += sum(t >> b != 0 for t in model)  # an angle the b-bit output cannot hold
    res['scratch_not_returned'] = scratch
    res['inputs_changed'] = changed
    return res


def find_lookup(bloq, depth=4):
    """The first QROM/QROAM-type bloq in the decomposition of `bloq` (breadth first), or None."""
    level = [bloq]
    for _ in range(depth):
        nxt = []
        for parent in level:
            try:
                cbloq = parent.decompose_bloq()
            except Exception:  # an atomic bloq, or one without a decomposition
                continue
            for inst in cbloq.bloq_instances:
                if type(inst.bloq).__name__.startswith(('QROAM', 'QROM')):
                    return inst.bloq
                nxt.append(inst.bloq)
        level = nxt
    return None


def lookup_chunk(args):
    """Lookup mismatches at the given addresses: see `check_table`."""
    lookup, addresses, entries = args
    lefts = [reg.name for reg in lookup.signature.lefts()]
    rights = [reg.name for reg in lookup.signature.rights()]
    targets = [
        (reg.name, reg.bitsize)
        for reg in lookup.signature.rights()
        if reg.name not in lefts and not reg.name.startswith('junk') and not reg.shape
    ]
    if len(lefts) != 1 or not targets:
        return len(addresses)
    (sel,) = lefts
    undo = lookup.adjoint()
    bad = 0
    for a, want in zip(addresses, entries):
        try:
            out = dict(zip(rights, lookup.call_classically(**{sel: a})))
            got, shift = 0, 0
            for name, bits in targets:  # in signature order, least significant first
                got |= int(out[name]) << shift
                shift += bits
            ok = int(out[sel]) == a and got == want
            ok = ok and tuple(int(x) for x in undo.call_classically(**out)) == (a,)
        except ValueError:  # e.g. the adjoint finds a register that is not returned to zero
            ok = False
        bad += not ok
    return bad


def check_table(variant, w, b, pool=None):
    """Check C: every table entry against the reference, and the lookup bloq's classical action.

    Returns (entries, largest |error| of an entry at an address >= 1, entries
    out of range (address 0 not holding 0, or not a b-bit integer), lookup
    mismatches). A lookup mismatch is an address at which the lookup bloq found
    in `variant.bloq(w, b)` does not return (address, table[address], junk),
    or its adjoint does not take that back to the address alone; a missing or
    malformed lookup bloq counts every address. A lookup whose target is split
    into several registers (target0_, target1_, ...) is read with the first
    register least significant, the order in which QROAMClean takes its data.
    """
    table = variant.table(w, b)
    size = len(table)
    if size & (size - 1) or size > 1 << w:
        raise ValueError(f'table of {size} entries: not 2^k with k <= w = {w}')
    out_of_range = int(table[0] != 0) + sum(not 0 <= int(t) < 1 << b for t in table)
    worst = max((abs(angle_reference_error(a, int(t), b)) for a, t in enumerate(table) if a), default=0.0)
    lookup = find_lookup(variant.bloq(w, b))
    if lookup is None:
        return size, worst, out_of_range, size
    step = 128
    jobs = [(lookup, range(a, min(size, a + step)), [int(t) for t in table[a : a + step]]) for a in range(0, size, step)]
    bad = sum(pool.map(lookup_chunk, jobs) if pool is not None and len(jobs) > 1 else map(lookup_chunk, jobs))
    return size, worst, out_of_range, bad


def check_bloq(variant, w, b, rs):
    """Classical action of `variant.bloq(w, b)` and its adjoint at the register values rs.

    The bloq-level classical simulation (each sub-bloq's own classical action)
    must give (r, model(r, b), junk), and the adjoint must take that back to r.
    Returns the number of values at which either fails.
    """
    bloq = variant.bloq(w, b)
    undo = bloq.adjoint()
    names = [reg.name for reg in bloq.signature.rights()]
    bad = 0
    for r in rs:
        try:
            out = dict(zip(names, bloq.call_classically(r=r)))
            ok = int(out['r']) == r and int(out['angle']) == variant.model(r, b)
            ok = ok and tuple(int(x) for x in undo.call_classically(**out)) == (r,)
        except ValueError:
            ok = False
        bad += not ok
    return bad


def sample_bases(n, w, samples, seed=0):
    """Chunk starts for a sample: every r < 2^20, both ends, the largest valid differences, powers of two, random."""
    size = 1 << w
    last = size - CHUNK
    bases = {0, last, ((n - 1) // CHUNK) * CHUNK, ((2 * n - 2) // CHUNK) * CHUNK}
    bases |= set(range(0, min(size, 1 << SAMPLE_PREFIX_BITS), CHUNK))  # every r < 2^20
    bases |= {min(last, (1 << k) // CHUNK * CHUNK) for k in range(12, w)}
    bases |= {max(0, (1 << k) // CHUNK * CHUNK - CHUNK) for k in range(13, w + 1)}
    rng = random.Random(seed)
    while len(bases) < samples + (1 << SAMPLE_PREFIX_BITS) // CHUNK:
        bases.add(rng.randrange(0, size // CHUNK) * CHUNK)
    return sorted(bases)


def verify_angle(n, eps, angle=None, samples=96, processes=None):
    """Checks A, B and C of the angle variant `angle` (a name or an `AngleVariant`) at (n, eps).

    b and w are those of `Params.build(n, eps, angle)` for a registered variant
    (the default variant's for an unregistered one, as in the tests' fakes).
    budget_share_of_eps is the share of eps the budget allows the Young angles
    at the claimed error bound; share_of_eps is the share at the measured error.

    Every value of the w-bit register if w <= EXHAUSTIVE_MAX_W, a sample of
    chunks (`sample_bases`) otherwise. Only the contract of `snqft.angles` is
    used: model, error_bound, program, table, program_inputs, bloq.

      A. model(r, b) against 2^b arcsin(1/r)/(2 pi) to high precision; model(0, b) = 0.
      B. the program's gate list run forward on program_inputs(r, w, b), its
         output against model(r, b); then backward, every scratch bit back to 0
         and every input unchanged.
      C. every table entry against the reference rounded to nearest, and the
         lookup bloq inside bloq(w, b) on every address, with its adjoint.
    Also the bloq's own classical action at a few register values (D).
    """
    variant = angle if isinstance(angle, angles.AngleVariant) else angles.get(angle or angles.DEFAULT)
    registered = angles.VARIANTS.get(variant.name) is variant
    p = Params.build(n, eps, angle=variant.name) if registered else Params.build(n, eps)
    w, b = p.w, p.b
    count = min(CHUNK, 1 << w)
    exhaustive = w <= EXHAUSTIVE_MAX_W
    bases = list(range(0, 1 << w, count)) if exhaustive else sample_bases(n, w, samples)
    jobs = [(variant, w, b, base, count) for base in bases]
    t0 = time.time()
    processes = processes or os.cpu_count() or 1
    table = variant.table(w, b)
    pool = Pool(processes) if processes > 1 and (len(jobs) >= 4 or table is not None) else None
    try:
        if pool is None:
            results = [angle_chunk(j) for j in jobs]
        else:
            results = pool.map(angle_chunk, jobs, chunksize=max(1, min(4, len(jobs) // (4 * processes))))
        if table is not None:
            entries, table_error, table_out_of_range, lookup_mismatches = check_table(variant, w, b, pool)
        else:
            entries, table_error, table_out_of_range, lookup_mismatches = 0, None, 0, 0
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    lo = min(r['lo'] for r in results)
    hi = max(r['hi'] for r in results)
    worst = max(-lo, hi)
    worst_r = max(results, key=lambda r: r['worst_abs'])['worst_r']
    k = (len(table) - 1).bit_length() if table is not None else 0
    rs = sorted({0, 1, 2, 3, (1 << w) - 1, min((1 << w) - 1, 2 * n - 2), worst_r or 1}
                | ({(1 << k) - 1, min((1 << w) - 1, 1 << k)} if table is not None else set()))  # fmt: skip
    delta = 2 * math.pi * worst / 2**b
    model_at_zero = next(r['model_at_zero'] for r in results if r['model_at_zero'] is not None)
    return dict(
        check='young rotation angle',
        angle=variant.name,
        arithmetic_only=variant.arithmetic_only,
        n=n,
        eps=eps,
        w=w,
        b=b,
        coverage='every register value' if exhaustive else f'every r < 2^{SAMPLE_PREFIX_BITS} and a sample above',
        inputs=len(jobs) * count,
        register_values=1 << w,
        gate_level=variant.program(w, b) is not None,
        gate_list_errors=gate_list_errors(variant.program(w, b)) if variant.program(w, b) is not None else 0,
        circuit_mismatches=sum(r['circuit_mismatches'] for r in results),
        scratch_not_returned=sum(r['scratch_not_returned'] for r in results),
        inputs_changed=sum(r['inputs_changed'] for r in results),
        input_overflow=sum(r['input_overflow'] for r in results),
        table_input_mismatches=sum(r['table_input_mismatches'] for r in results),
        model_at_zero=model_at_zero,
        model_out_of_range=sum(r['model_out_of_range'] for r in results),
        error_min=lo,
        error_max=hi,
        error_bound=variant.error_bound,
        within_bound=bool(worst <= variant.error_bound),
        worst_r=worst_r,
        table_entries=entries,
        table_error_max=table_error,
        table_out_of_range=table_out_of_range,
        lookup_mismatches=lookup_mismatches,
        bloq_values_checked=len(rs),
        bloq_mismatches=check_bloq(variant, w, b, rs),
        rotation_error=delta,
        share_of_eps=n_rot(n) * delta / eps,
        budget_share_of_eps=n_rot(n) * 2 * math.pi * variant.error_bound / 2**b / eps,
        seconds=round(time.time() - t0, 1),
    )


verify_young = verify_angle


# ------------------------------------------------- the arithmetic of Grow


def _random_inputs(kind, w, b, samples, rng, word):
    widths = [width for _, width in specs(kind, w, b)[0]]
    one = 1 << (word - 1)
    out = [tuple(0 for _ in widths), tuple((1 << x) - 1 for x in widths)]
    while len(out) < samples:
        if len(out) % 2:
            out.append(tuple(rng.getrandbits(width) for width in widths))  # any bit pattern
        else:
            out.append(tuple(rng.randint(0, min(one, (1 << width) - 1)) for width in widths))  # weights <= 2^F
    return out


def verify_grow_programs(n, eps, samples=512, seed=0):
    """Compiled programs of Grow's arithmetic against their integer models, at full width, random inputs."""
    from . import grow

    p = Params.build(n, eps)
    rng = random.Random(seed)
    t0 = time.time()
    mismatches = {}
    for oracle in grow.oracles(p.grow):
        name = oracle.kind.split('_')[0] + '_' + oracle.kind.split('_')[1] if oracle.kind != 'sum' else 'sum'
        inputs = _random_inputs(oracle.kind, oracle.w, oracle.b, samples, rng, p.grow.word)
        mismatches[name] = program_mismatches(oracle.kind, oracle.w, oracle.b, inputs)
        _program.cache_clear()
    return dict(
        check="circuits of Grow's arithmetic",
        n=n,
        eps=eps,
        w=p.w,
        b=p.b,
        F=p.F,
        fs=p.fs,
        fz=p.fz,
        coverage='random and boundary inputs',
        inputs_per_circuit=samples,
        circuit_mismatches=mismatches,
        seconds=round(time.time() - t0, 1),
    )


def partitions(k, largest=None):
    """All partitions of k, as non-increasing tuples."""
    if k == 0:
        yield ()
        return
    for first in range(min(k, largest or k), 0, -1):
        for rest in partitions(k - first, first):
            yield (first,) + rest


def corners(shape):
    """Contents of the addable and of the removable boxes, each in increasing order."""
    rows = len(shape)
    add = [shape[i] - i for i in range(rows) if i == 0 or shape[i - 1] > shape[i]] + [-rows]
    rem = [shape[i] - 1 - i for i in range(rows) if i == rows - 1 or shape[i] > shape[i + 1]]
    return sorted(add), sorted(rem)


def exact_growth_probabilities(xs, ys):
    """q_i = p_i / (p_i + p_{i+1} + ...), with p_i the growth weights (exact rationals).

    p_i = prod_j |x_i - y_j| / prod_{j != i} |x_i - x_j| is the probability
    d_{lambda + a_i} / (m d_lambda) of Eq. (3.2) for the addable box of content x_i.
    """
    weights = []
    for i, x in enumerate(xs):
        num = math.prod(abs(x - y) for y in ys)
        den = math.prod(abs(x - z) for j, z in enumerate(xs) if j != i)
        weights.append(Fraction(num, den))
    assert sum(weights) == 1
    tail, out = Fraction(0), []
    for wgt in reversed(weights):
        tail += wgt
        out.append(wgt / tail)
    return out[::-1]


def block_corners(blocks):
    """Corners of the shape with m_i rows of length a_i, for blocks [(a_1, m_1), ...], a_1 > a_2 > ...

    Lets shapes with ~n boxes be described without listing their rows.
    """
    add, rem, rows = [blocks[0][0]], [], 0
    for i, (a, m) in enumerate(blocks):
        rows += m
        rem.append(a - rows)
        add.append((blocks[i + 1][0] if i + 1 < len(blocks) else 0) - rows)
    return sorted(add), sorted(rem)


def grow_error(xs, ys, p, slots=None):
    """Largest error of the b-bit Grow angles for the corners (xs, ys), in units of 2^-b turns."""
    S = slots or len(xs)
    pad = S - len(xs)
    from . import grow

    g = p.grow
    angles = grow.model(
        [x + p.n for x in xs] + [0] * pad,
        [y + p.n for y in ys] + [0] * pad,
        [1] * len(xs) + [0] * pad,
        [1] * len(ys) + [0] * pad,
        w=g.w, b=g.b, F=g.F, fs=g.fs, fz=g.fz,
    )
    assert all(a == 0 for a in angles[len(xs) :])
    worst = 0.0
    with mp.workprec(p.b + 64):
        scale = mp.mpf(2) ** p.b
        for a, q in zip(angles, exact_growth_probabilities(xs, ys)):
            exact = mp.asin(mp.sqrt(mp.mpf(q.numerator) / q.denominator)) / (2 * mp.pi) * scale
            worst = max(worst, abs(float(a - exact)))
    return worst


def large_shapes(n, max_corners=120):
    """Block descriptions of shapes with at most n - 1 boxes that stress the arithmetic.

    Staircases have the most corners; hooks, rows and columns have the largest
    contents (up to n - 2 in absolute value); the rest mix both.
    """
    N = n - 1
    out = set()
    u = min(u_max(N), max_corners)
    out.add(tuple((a, 1) for a in range(u, 0, -1)))
    for steps in (3, 12, 40):
        s = math.isqrt(2 * N // (steps * (steps + 1)))
        if s >= 2:
            out.add(tuple((a * s, s) for a in range(steps, 0, -1)))
    out |= {((N, 1),), ((1, N),)}
    for arm in (2, 3, N // 3, N // 2, N - 2, N - 1):
        if 2 <= arm < N:
            out.add(((arm, 1), (1, N - arm)))
    for rows in (2, 3, math.isqrt(N)):
        if rows >= 1 and N // rows >= 2:
            out.add(((N // rows, rows),))
            out.add(((N // rows, rows - 1), (N // rows - 1, 1)) if rows > 1 else ((N // rows, 1),))
    if N >= 12:
        out.add(((N // 2, 1), (N // 4, 1), (2, N // 8), (1, 1)))
    return sorted(b for b in out if sum(a * m for a, m in b) <= N and all(m >= 1 for _, m in b))


def verify_grow_shapes(n, eps, max_boxes=30):
    """Grow's angles against exact arithmetic: every shape up to max_boxes boxes, and large shapes."""
    p = Params.build(n, eps)
    t0 = time.time()
    small = worst_small = 0
    for k in range(1, min(max_boxes, n - 1) + 1):
        for shape in partitions(k):
            worst_small = max(worst_small, grow_error(*corners(shape), p, grow_slots(k + 1)))
            small += 1
    big = large_shapes(n)
    worst_big = max(grow_error(*block_corners(blocks), p) for blocks in big)
    worst = max(worst_small, worst_big)
    slots = register_rotation_count(n) - n_rot(n)
    return dict(
        check="Grow's angles",
        n=n,
        eps=eps,
        b=p.b,
        F=p.F,
        coverage=f'every shape with up to {min(max_boxes, n - 1)} boxes, and {len(big)} large shapes',
        shapes=small + len(big),
        error_max_small_shapes=worst_small,
        error_max_large_shapes=worst_big,
        bound=GROW_ERROR_BOUND,
        rotation_error=2 * math.pi * worst / 2**p.b,
        share_of_eps_at_this_error=slots * 2 * math.pi * worst / 2**p.b / eps,
        seconds=round(time.time() - t0, 1),
    )


# ------------------------------------------------- command line


def verify(n, eps, processes=None, angle_names=None):
    """Every check at (n, eps): the angle of every variant in `angles.VARIANTS` (or those named), and Grow."""
    return [
        *(verify_angle(n, eps, name, processes=processes) for name in (angle_names or list(angles.VARIANTS))),
        verify_grow_programs(n, eps),
        verify_grow_shapes(n, eps),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--n', nargs='+', default=['1e3', '1e4', '1e6', '1e9', '1e12'])
    ap.add_argument('--eps', type=float, default=1e-3)
    ap.add_argument('--angle', nargs='+', choices=sorted(angles.VARIANTS), default=None,
                    help='angle variants to check (default: every variant)')
    ap.add_argument('--out', default='build/report')
    args = ap.parse_args()
    records = []
    for n in (int(float(x)) for x in args.n):
        for rec in verify(n, args.eps, angle_names=args.angle):
            records.append(rec)
            print(json.dumps(rec))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from .provenance import write_record
    write_record(out / 'verification.json', records, 'snqft.verify',
                 dict(n=[int(float(x)) for x in args.n], eps=args.eps, angle=args.angle or sorted(angles.VARIANTS)))


if __name__ == '__main__':
    main()
