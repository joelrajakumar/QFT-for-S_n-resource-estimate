"""The three functions through which `tests/correctness/test_grow_reference.py` checks Grow's angles.

    widths(n, eps)  the sizes behind `costs.estimate(n, eps)` (default Young angle)
    model(...)      the package's integer function (`grow.model`), defined on every register value
    circuit(...)    the circuit, simulated down to the gates of the compiled programs
"""

from . import grow
from .arithmetic import GrowthAngles
from .gatesim import run
from .grow import GrowWidths
from .params import GROW_ERROR_BOUND, Params


def widths(n: int, eps: float) -> dict:
    p = Params.build(n, eps)
    return dict(w=p.w, b=p.b, S=grow.grow_slots(n), F=p.F, fs=p.fs, fz=p.fz, e_grow=GROW_ERROR_BOUND)


def model(xs, ys, xv, yv, *, w, b, F, fs, fz) -> list:
    return grow.model(list(xs), list(ys), list(xv), list(yv), w=w, b=b, F=F, fs=fs, fz=fz)


def pack(values, width: int) -> int:
    out = 0
    for v in values:
        if not 0 <= v < 1 << width:
            raise ValueError(f'{v} does not fit in {width} bits')
        out = (out << width) | v
    return out


def circuit(xs, ys, xv, yv, *, w, b, F, fs, fz) -> list:
    """Run the bloqs of Grow's angles forward and then their inverse, at the gate level.

    The forward pass gives the angles. The inverse must restore every input
    register and return the angle register to zero; scratch that is not
    returned to zero makes `Free` or `And^dagger` raise inside the simulation.
    """
    S = len(xs)
    g = GrowWidths(w=w, b=b, F=F, fs=fs, fz=fz)
    regs = dict(xs=pack(xs, w), xv=pack(xv, 1), ys=pack(ys, w), yv=pack(yv, 1))
    compute = GrowthAngles(S, g)
    uncompute = compute.adjoint()
    out = run(compute, dict(regs, ang=0))
    angles = [(out['ang'] >> ((S - 1 - i) * b)) & ((1 << b) - 1) for i in range(S)]
    back = run(uncompute, out)
    if set(back) != set(regs) | {'ang'} or {k: back[k] for k in regs} != regs or back['ang'] != 0:
        raise AssertionError('the inverse did not restore the registers')
    return angles
