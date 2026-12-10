"""Reversible Boolean compilation of the integer arithmetic.

A fixed, input-independent XOR/AND/NOT straight-line program computes a function.
Its gate list (`Program.gates`) is what the bloq decompositions, the gate
counts and the checker in `snqft.verify` all read. Gates act on wires:

    and  t, a, b   temporary AND (`And`) into a fresh zero wire t
    xor  t, a, b   two CNOTs into a fresh zero wire t
    not  t, a      CNOT and X into a fresh zero wire t
    cx   t, a      t ^= a in place: a XOR node that takes over the wire of an
                   operand t that no later node reads
    x    t         t ^= 1 in place: the same for a NOT node

The in-place forms (`Program.wire_of`) leave the AND count, and so the
Toffoli-class count, unchanged, and save qubits and CNOTs. AND nodes always get
a fresh wire, and no node overwrites an input or an output.

Uncomputation runs the same list backwards. An AND node is then erased by the
measurement-based inverse `And^dagger`, which costs no Toffoli-class gate: its
inputs are still present, because the list is reversed; an in-place gate
restores the operand it overwrote.

Compute-copy-uncompute turns a program into |x>|t> -> |x>|t XOR f(x)>
(`ArithmeticOracle`), returning every scratch wire to zero.
"""

from functools import lru_cache, cached_property
from attrs import frozen
import numpy as np
from qualtran import Bloq, QAny, QBit, QUInt, Register, Side, Signature
from qualtran.bloqs.basic_gates import CNOT, XGate
from qualtran.bloqs.mcmt import And
from qualtran.bloqs.bookkeeping import Split, Join
from qualtran.resource_counting import QubitCount
from .fixedpoint import guard, cordic_constants

ZERO, ONE = -1, -2


class Program:
    def __init__(self, widths, keep=True):
        self.widths = widths
        self.nin = sum(widths)
        self.next = self.nin
        self.ops = [] if keep else None
        self.counts = {'xor': 0, 'and': 0, 'not': 0}
        self.seen = {}  # (op, args) -> node: a node computed twice is computed once
        pos = 0
        self.inputs = []
        for w in widths:
            self.inputs.append(list(range(pos, pos + w)))  # little endian
            pos += w

    def node(self, op, *args):
        key = (op, *sorted(args))  # all three operations are symmetric in their arguments
        if key in self.seen:
            return self.seen[key]
        idx = self.seen[key] = self.next
        self.next += 1
        self.counts[op] += 1
        if self.ops is not None:
            self.ops.append((op, args))
        return idx

    def inv(self, a):
        if a < 0:
            return ONE if a == ZERO else ZERO
        return self.node('not', a)

    def xor(self, a, b):
        if a == b:
            return ZERO
        if a == ZERO:
            return b
        if b == ZERO:
            return a
        if a == ONE:
            return self.inv(b)
        if b == ONE:
            return self.inv(a)
        return self.node('xor', a, b)

    def land(self, a, b):
        if ZERO in (a, b):
            return ZERO
        if a == ONE:
            return b
        if b == ONE or a == b:
            return a
        return self.node('and', a, b)

    def mux(self, s, a, b):
        """Select b when s=1, otherwise a."""
        return [self.xor(x, self.land(s, self.xor(x, y))) for x, y in zip(a, b)]

    def const(self, value, n):
        return [ONE if (value >> i) & 1 else ZERO for i in range(n)]

    def add(self, a, b, carry=ZERO):
        """Ripple-carry addition modulo 2^len(a), one AND per bit.

        The carry out is the majority of (x, y, c), written as
        x XOR ((x XOR y) AND (x XOR c)): if x = y it is x, otherwise c.
        """
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            t = self.xor(x, y)
            out.append(self.xor(t, carry))
            if i + 1 < len(a):
                carry = self.majority(x, y, carry, t)
        return out

    def majority(self, x, y, c, t):
        """maj(x, y, c) with one AND; t = x XOR y is already computed."""
        for zero, a, b in ((x, y, c), (y, x, c), (c, x, y)):
            if zero == ZERO:
                return self.land(a, b)
        return self.xor(x, self.land(t, self.xor(x, c)))

    def sub(self, a, b):
        return self.add(a, [self.inv(x) for x in b], ONE)

    def addsub(self, a, b, subtract):
        return self.add(a, [self.xor(x, subtract) for x in b], subtract)

    def nonzero(self, a):
        z = ZERO
        for x in a:
            z = self.xor(self.xor(z, x), self.land(z, x))
        return z

    def absdiff(self, a, b):
        d = self.sub(a + [ZERO], b + [ZERO])
        return self.mux(d[-1], d, self.sub(self.const(0, len(d)), d))

    def mul(self, a, b):
        n = len(a) + len(b)
        out = self.const(0, n)
        for i, bit in enumerate(b):
            row = [ZERO] * i + [self.land(bit, x) for x in a] + [ZERO] * (len(b) - i)
            out = self.add(out, row)
        return out

    def div(self, a, d, f):
        """Saturating fixed-point division, including zero-denominator extension."""
        n = len(d) + 1
        rem = self.const(0, n)
        denom = d + [ZERO]
        quotient = []
        for bit in reversed([ZERO] * f + a):
            rem = [bit] + rem[:-1]
            delta = self.sub(rem + [ZERO], denom + [ZERO])
            take = self.inv(delta[-1])
            rem = self.mux(take, rem, delta[:-1])
            quotient.append(take)
        quotient = list(reversed(quotient))
        low = (quotient + [ZERO] * (f + 1))[: f + 1]
        overflow = self.nonzero(quotient[f:])
        out = self.mux(overflow, low, self.const(1 << f, f + 1))
        return self.mux(self.nonzero(d), self.const(0, f + 1), out)

    def sqrt(self, a):
        n = (len(a) + 1) // 2
        a = a + [ZERO] * (2 * n - len(a))
        width = 2 * n + 2
        rem, root = self.const(0, width), self.const(0, width)
        for i in reversed(range(n)):
            rem = a[2 * i : 2 * i + 2] + rem[:-2]
            candidate = [ONE, ZERO] + root[:-2]
            delta = self.sub(rem + [ZERO], candidate + [ZERO])
            take = self.inv(delta[-1])
            rem = self.mux(take, rem, delta[:-1])
            root = [take] + root[:-1]
        return root[:n]

    def vector(self, x, y, f):
        width = max(len(x), len(y)) + 3
        x = x + [ZERO] * (width - len(x))
        y = y + [ZERO] * (width - len(y))
        xzero, yzero = self.inv(self.nonzero(x)), self.inv(self.nonzero(y))
        zw = f + 3
        z = self.const(0, zw)
        for i, c in enumerate(cordic_constants(f)):
            sign = y[-1]
            xs = (x[i:] + [x[-1]] * i)[:width]
            ys = (y[i:] + [y[-1]] * i)[:width]
            x, y = self.addsub(x, ys, sign), self.addsub(y, xs, self.inv(sign))
            z = self.addsub(z, self.const(c, zw), sign)
        z = self.mux(z[-1], z, self.const(0, zw))
        bound = self.const(1 << (f - 2), zw)
        above = self.inv(self.sub(z + [ZERO], bound + [ZERO])[-1])
        z = self.mux(above, z, bound)
        z = self.mux(xzero, z, bound)
        z = self.mux(yzero, z, self.const(0, zw))
        return z[:f]

    @property
    def nodes(self):
        """Number of nodes (one per gate of the compute half)."""
        return self.next - self.nin

    @property
    def scratch(self):
        """Number of scratch wires: nodes, less those that overwrite a dead operand."""
        return self._wires()[1]

    def _wires(self):
        """(wire of every node, number of scratch wires, nodes computed in place).

        Greedy, in program order: a XOR or NOT node whose operand is a scratch
        node read by no later node and not an output takes that operand's wire.
        """
        cached = getattr(self, '_wire_cache', None)
        if cached is not None and cached[0] == len(self.ops) and cached[1] == self.output:
            return cached[2]
        nin = self.nin
        last = {}
        for k, (op, args) in enumerate(self.ops):
            for a in args:
                last[a] = k
        outs = {x for x in self.output if x >= 0}
        wire = list(range(nin))
        inplace = {}
        fresh = 0
        for k, (op, args) in enumerate(self.ops):
            reuse = None
            if op != 'and':
                for a in args:
                    if a >= nin and last[a] == k and a not in outs:
                        reuse = a
                        break
            if reuse is None:
                wire.append(nin + fresh)
                fresh += 1
            else:
                wire.append(wire[reuse])
                inplace[k] = reuse
        result = (wire, fresh, inplace)
        self._wire_cache = (len(self.ops), list(self.output), result)
        return result

    def wire_of(self, x):
        """The wire of node x (an input is its own wire); constants are returned unchanged."""
        return self._wires()[0][x] if x >= 0 else x

    def wire_output(self):
        """The output as wires (constants ZERO and ONE unchanged)."""
        wire = self._wires()[0]
        return [wire[x] if x >= 0 else x for x in self.output]

    def gates(self):
        """The compute half of the gate list, on wires (module docstring): (op, target, *controls).

        The uncompute half is this list reversed, each AND erased by its
        measurement-based inverse and every other gate applied again.
        """
        wire, _, inplace = self._wires()
        out = []
        for k, (op, args) in enumerate(self.ops):
            t = wire[self.nin + k]
            if k in inplace:
                a = inplace[k]
                rest = [wire[x] for x in args if x != a]
                out.append(('cx', t, *rest) if op == 'xor' else ('x', t))
            else:
                out.append((op, t, *(wire[x] for x in args)))
        return out

    def gate_kinds(self):
        """Gates of the compute half by kind: and, xor, not (fresh targets), cx, x (in place)."""
        _, _, inplace = self._wires()
        kinds = dict(and_=0, xor=0, not_=0, cx=0, x=0)
        for k, (op, _) in enumerate(self.ops):
            if k in inplace:
                kinds['cx' if op == 'xor' else 'x'] += 1
            else:
                kinds[{'and': 'and_', 'xor': 'xor', 'not': 'not_'}[op]] += 1
        return kinds

    def gate_counts(self):
        """Gates of compute, copy of the output, uncompute (the XOR oracle)."""
        k = self.gate_kinds()
        half_cnot = 2 * k['xor'] + k['not_'] + k['cx']
        half_x = k['not_'] + k['x']
        return dict(
            and_compute=self.counts['and'],
            and_uncompute=self.counts['and'],
            cnot=2 * half_cnot + sum(x >= 0 for x in self.output),
            x=2 * half_x + self.output.count(ONE),
        )

    def evaluate(self, values):
        return self.evaluate_all(values)[0]

    def evaluate_all(self, values):
        """(output, scratch): the output integer and the final value of every scratch wire, wire nin + i as bit i."""
        vals = []
        for value, width in zip(values, self.widths):
            vals += [(value >> i) & 1 for i in range(width)]

        def bit(x):
            return vals[x] if x >= 0 else int(x == ONE)

        for op, args in self.ops:
            if op == 'xor':
                vals.append(bit(args[0]) ^ bit(args[1]))
            elif op == 'and':
                vals.append(bit(args[0]) & bit(args[1]))
            else:
                vals.append(1 ^ bit(args[0]))
        out = sum(bit(x) << i for i, x in enumerate(self.output))
        wire, nscratch, _ = self._wires()
        state = np.zeros(nscratch, dtype=np.uint8)
        nin = self.nin
        for k in range(len(self.ops)):  # the last node on a wire is the wire's value
            state[wire[nin + k] - nin] = vals[nin + k]
        scratch = int.from_bytes(np.packbits(state, bitorder='little').tobytes(), 'little')
        return out, scratch


def divide(p, numer, d, skip):
    """floor(numer / d) by non-restoring division: one add-or-subtract per quotient bit.

    `numer` and `d` are little-endian bit lists; returns len(numer) - skip
    quotient bits. Exact when the top `skip` bits of numer, as an integer, are
    < d; otherwise (or for d = 0) a deterministic function of the inputs. The
    partial remainder R lies in [-d, d) and is kept in len(d) + 1 bits: 2R + bit
    needs one more, but R' = 2R + bit -+ d is back in range, so the sum is taken
    modulo 2^(len(d) + 1). The quotient bit is [R' >= 0], and it says whether to
    subtract (R' >= 0) or add (R' < 0) d at the next step.
    """
    n = len(d) + 1
    bits = list(reversed(numer))  # most significant first
    R = (list(reversed(bits[:skip])) + [ZERO] * n)[:n]
    dd = d + [ZERO]
    subtract = ONE
    q = []
    for bit in bits[skip:]:
        R = p.addsub([bit] + R[:-1], dd, subtract)
        subtract = p.inv(R[-1])
        q.append(subtract)
    return list(reversed(q))


#: Further kinds, registered by the modules that define them (see `snqft.angles`):
#: kind -> (specs(w, b) -> (inputs, size), build(p, w, b) -> None, setting p.output,
#: model(w, b, values) -> int or None: the integer function `ArithmeticOracle` simulates classically).
KINDS = {}


def register_kind(kind, specs_fn, build_fn, model_fn=None):
    KINDS[kind] = (specs_fn, build_fn, model_fn)


def specs(kind, w, b):
    if kind in KINDS:
        return KINDS[kind][0](w, b)
    if kind == 'young':
        return [('r', w)], b
    if kind == 'sum':
        return [('a', b + 1), ('c', b + 1)], b + 1
    raise ValueError(kind)


def compile_program(kind, w, b, keep=True):
    inputs, size = specs(kind, w, b)
    p = Program([v for _, v in inputs], keep)
    if kind in KINDS:
        KINDS[kind][1](p, w, b)
    elif kind == 'young':
        (r,) = p.inputs
        f = guard(b)
        square = p.mul(r, r)
        delta = p.sub(square, p.const(1, len(square)))
        x = p.sqrt([ZERO] * (2 * f) + delta)
        z = p.vector(x, p.const(1 << f, f + 1), f)
        z = p.add(z, p.const(1 << (f - b - 1), f))[f - b :]  # round to nearest
        rone = p.inv(p.nonzero(p.xor(a, c) for a, c in zip(r, p.const(1, w))))
        z = p.mux(rone, z, p.const(1 << (b - 2), b))
        p.output = p.mux(p.nonzero(r), p.const(0, b), z)
    elif kind == 'sum':
        p.output = p.add(*p.inputs)
    else:
        raise ValueError(kind)
    assert len(p.output) == size
    return p


@lru_cache(maxsize=None)
def program_stats(kind, w, b):
    p = compile_program(kind, w, b)
    return p.gate_counts(), p.scratch


@frozen
class ArithmeticOracle(Bloq):
    kind: str
    w: int
    b: int

    @cached_property
    def signature(self):
        inputs, size = specs(self.kind, self.w, self.b)
        return Signature.build_from_dtypes(
            **{k: QBit() if v == 1 else QUInt(v) for k, v in inputs}, out=QUInt(size)
        )

    def adjoint(self):
        return self

    def build_call_graph(self, ssa):
        counts, _ = program_stats(self.kind, self.w, self.b)
        graph = {
            And(): counts['and_compute'],
            And().adjoint(): counts['and_uncompute'],
            CNOT(): counts['cnot'],
            XGate(): counts['x'],
        }
        return {bl: c for bl, c in graph.items() if c}

    def my_static_costs(self, key):
        if isinstance(key, QubitCount):
            return self.signature.n_qubits() + program_stats(self.kind, self.w, self.b)[1]
        return NotImplemented

    def on_classical_vals(self, **values):
        from . import fixedpoint as fp

        if self.kind in KINDS:
            model = KINDS[self.kind][2]
            if model is None:
                raise NotImplementedError(f'no integer model registered for {self.kind}')
            answer = model(self.w, self.b, values)
        elif self.kind == 'young':
            answer = fp.young_angle(values['r'], self.b)
        elif self.kind == 'sum':
            answer = (values['a'] + values['c']) & ((1 << (self.b + 1)) - 1)
        else:
            raise ValueError(self.kind)
        return dict(values, out=values['out'] ^ answer)

    def build_composite_bloq(self, bb, **values):
        p = compile_program(self.kind, self.w, self.b)
        input_specs, size = specs(self.kind, self.w, self.b)
        wires = {}
        pos = 0
        for name, width in input_specs:
            bits = [values[name]] if width == 1 else list(bb.add(Split(QUInt(width)), reg=values[name]))[::-1]
            for bit in bits:
                wires[pos] = bit
                pos += 1
        out = list(bb.add(Split(QUInt(size)), reg=values['out']))[::-1]
        gates = p.gates()
        for gate in gates:
            apply_gate(bb, wires, gate)
        copy_output(bb, p, wires, out)
        for gate in reversed(gates):
            unapply_gate(bb, wires, gate)
        result = {}
        pos = 0
        for name, width in input_specs:
            bits = [wires[pos + i] for i in range(width)]
            result[name] = bits[0] if width == 1 else bb.add(Join(QUInt(width)), reg=np.array(bits[::-1]))
            pos += width
        result['out'] = bb.add(Join(QUInt(size)), reg=np.array(out[::-1]))
        return result


def apply_gate(bb, wires, gate):
    """Apply one gate of a program's compute half (see `Program.gates`)."""
    op, target, *ctrls = gate
    if op == 'cx':
        wires[ctrls[0]], wires[target] = bb.add(CNOT(), ctrl=wires[ctrls[0]], target=wires[target])
        return
    if op == 'x':
        wires[target] = bb.add(XGate(), q=wires[target])
        return
    if op == 'and':
        (wires[ctrls[0]], wires[ctrls[1]]), wires[target] = bb.add(
            And(), ctrl=np.array([wires[ctrls[0]], wires[ctrls[1]]])
        )
        return
    t = bb.allocate(1)
    for c in ctrls:
        wires[c], t = bb.add(CNOT(), ctrl=wires[c], target=t)
    if op == 'not':
        t = bb.add(XGate(), q=t)
    wires[target] = t


def unapply_gate(bb, wires, gate):
    """Undo one gate: the exact reverse of `apply_gate` (And^dagger for an AND)."""
    op, target, *ctrls = gate
    if op in ('cx', 'x'):
        apply_gate(bb, wires, gate)  # self-inverse, restores the overwritten operand
        return
    t = wires.pop(target)
    if op == 'and':
        wires[ctrls[0]], wires[ctrls[1]] = bb.add(
            And().adjoint(), ctrl=np.array([wires[ctrls[0]], wires[ctrls[1]]]), target=t
        )
        return
    if op == 'not':
        t = bb.add(XGate(), q=t)
    for c in reversed(ctrls):
        wires[c], t = bb.add(CNOT(), ctrl=wires[c], target=t)
    bb.free(t)


@frozen
class ProgramCompute(Bloq):
    """Compute-only form of a program: |x> -> |x>|f(x)>|junk(x)>, and its inverse.

    Runs the gate list forward (temporary ANDs), copies the output into a
    fresh register, and keeps every scratch wire in `junk`. With `uncompute=True` it
    is the inverse: it erases the copy and runs the gate list backward, each
    AND erased by measurement. A compute and its uncompute together cost the
    AND gates once, against twice for compute-copy-uncompute done twice.
    """

    kind: str
    w: int
    b: int
    uncompute: bool = False

    @cached_property
    def signature(self):
        inputs, size = specs(self.kind, self.w, self.b)
        side = Side.LEFT if self.uncompute else Side.RIGHT
        scratch = program_stats(self.kind, self.w, self.b)[1]
        return Signature(
            [Register(k, QBit() if v == 1 else QUInt(v)) for k, v in inputs]
            + [Register('out', QUInt(size), side=side), Register('junk', QAny(scratch), side=side)]
        )

    def adjoint(self):
        return ProgramCompute(self.kind, self.w, self.b, not self.uncompute)

    def build_call_graph(self, ssa):
        p_counts = program_counts(self.kind, self.w, self.b)
        graph = {
            And().adjoint() if self.uncompute else And(): p_counts['and'],
            CNOT(): 2 * p_counts['xor'] + p_counts['not_'] + p_counts['cx'] + p_counts['copy_cnot'],
            XGate(): p_counts['not_'] + p_counts['x'] + p_counts['copy_x'],
        }
        return {bl: c for bl, c in graph.items() if c}

    def on_classical_vals(self, **values):
        inputs, _ = specs(self.kind, self.w, self.b)
        p = compile_program_cached(self.kind, self.w, self.b)
        out, junk = p.evaluate_all([values[k] for k, _ in inputs])
        if not self.uncompute:
            return dict(values, out=out, junk=junk)
        if (values['out'], values['junk']) != (out, junk):
            raise ValueError('uncompute of a program given a non-zero result: out or junk is wrong')
        return {k: values[k] for k, _ in inputs}

    def build_composite_bloq(self, bb, **values):
        p = compile_program_cached(self.kind, self.w, self.b)
        input_specs, size = specs(self.kind, self.w, self.b)
        wires = {}
        pos = 0
        for name, width in input_specs:
            bits = [values[name]] if width == 1 else list(bb.add(Split(QUInt(width)), reg=values[name]))[::-1]
            for bit in bits:
                wires[pos] = bit
                pos += 1
        gates = p.gates()
        if not self.uncompute:
            for gate in gates:
                apply_gate(bb, wires, gate)
            out = [bb.allocate(1) for _ in range(size)]
            copy_output(bb, p, wires, out)
            junk = [wires.pop(p.nin + i) for i in range(p.scratch)]
        else:
            out = list(bb.add(Split(QUInt(size)), reg=values['out']))[::-1]
            junk = list(bb.add(Split(QAny(p.scratch)), reg=values['junk']))[::-1]
            for i, bit in enumerate(junk):
                wires[p.nin + i] = bit
            copy_output(bb, p, wires, out)
            for bit in out:
                bb.free(bit)
            for gate in reversed(gates):
                unapply_gate(bb, wires, gate)
        result = {}
        pos = 0
        for name, width in input_specs:
            bits = [wires[pos + i] for i in range(width)]
            result[name] = bits[0] if width == 1 else bb.add(Join(QUInt(width)), reg=np.array(bits[::-1]))
            pos += width
        if not self.uncompute:
            result['out'] = bb.add(Join(QUInt(size)), reg=np.array(out[::-1]))
            result['junk'] = bb.add(Join(QAny(p.scratch)), reg=np.array(junk[::-1]))
        return result

    def my_static_costs(self, key):
        if isinstance(key, QubitCount):
            return self.signature.n_qubits()
        return NotImplemented


def copy_output(bb, p, wires, out):
    """XOR the program's output into the bits of `out` (CNOT, or X for a constant one)."""
    for i, bit in enumerate(p.wire_output()):
        if bit == ONE:
            out[i] = bb.add(XGate(), q=out[i])
        elif bit >= 0:
            wires[bit], out[i] = bb.add(CNOT(), ctrl=wires[bit], target=out[i])


@lru_cache(maxsize=8)
def compile_program_cached(kind, w, b):
    return compile_program(kind, w, b)


@lru_cache(maxsize=None)
def program_counts(kind, w, b):
    """Node counts of a program and the gates of copying its output once."""
    p = compile_program(kind, w, b)
    return dict(
        p.counts,
        **p.gate_kinds(),
        copy_cnot=sum(x >= 0 for x in p.output),
        copy_x=p.output.count(ONE),
        scratch=p.scratch,
    )
