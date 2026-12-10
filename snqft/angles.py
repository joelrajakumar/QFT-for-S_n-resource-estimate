"""The angle of a Young rotation, as a plug-in.

A Young rotation needs t = arcsin(1/r) / (2 pi) in b fractional bits of a turn,
for the content difference r held in a w-bit register. How t is computed is a
*variant*. Every variant satisfies the same contract, so that it can be swapped
and re-checked without touching the rest of the circuit:

  model(r, b)        the integer function: t for every r in [0, 2^w). r = 0 is
                     not a difference of two contents; model(0, b) = 0.
  error_bound        the claimed bound on |model(r, b) - 2^b arcsin(1/r)/(2 pi)|
                     in units of 2^-b turns, for every r >= 1. The error budget
                     (`snqft.params`) uses this number; `snqft.verify` enforces it.
  arithmetic_only    True if no table is used (Theorem 1.1's polylog(n / eps)
                     gate count needs a table whose size does not grow with n).
  bloq(w, b)         the circuit: r -> (r, angle, junk...). Registers: `r` (THRU,
                     QUInt(w)), `angle` (RIGHT, QFxp(b, b)), and any number of
                     junk registers whose names start with 'junk' (RIGHT).
                     `bloq(w, b).adjoint()` is the uncompute: the same registers
                     with LEFT instead of RIGHT. YoungCompute and YoungUncompute
                     carry the junk across the rotation without knowing what it is.
  program(w, b)      the compiled `reversible.Program` inside the bloq, or None:
                     its gate list is what is counted and what the checker runs.
  table(w, b)        the lookup table inside the bloq, or None: a tuple of
                     2^k b-bit entries, addressed by the low k bits of r.
  program_inputs(r, w, b)
                     the values of the program's input registers when the angle
                     register holds r (r alone, or r and the table entry).

The default variant is DEFAULT; `Params.angle` selects one.
"""

from functools import cached_property, lru_cache

from attrs import frozen
from qualtran import Bloq, QFxp, QUInt, Register, Side, Signature
from qualtran.bloqs.bookkeeping import Cast

from . import fixedpoint as fp
from .reversible import ProgramCompute, compile_program_cached


class AngleVariant:
    """Base class of the contract above; see the module docstring."""

    name: str
    arithmetic_only: bool
    error_bound: float

    def model(self, r: int, b: int) -> int:
        raise NotImplementedError

    def bloq(self, w: int, b: int) -> Bloq:
        raise NotImplementedError

    def program(self, w: int, b: int):
        return None

    def table(self, w: int, b: int):
        return None

    def program_inputs(self, r: int, w: int, b: int) -> tuple:
        return (r,)


# ------------------------------------------------------------ arithmetic only


class Cordic(AngleVariant):
    """Arithmetic only: integer sqrt(r^2 - 1) and vectoring CORDIC (`fixedpoint.young_angle`).

    Rounded to nearest: half a unit, plus the error of CORDIC at guard(b) bits.
    """

    name = 'cordic'
    arithmetic_only = True
    error_bound = 0.51
    kind = 'young'

    def model(self, r, b):
        return fp.young_angle(r, b)

    def bloq(self, w, b):
        return ProgramAngle(self.kind, w, b)

    def program(self, w, b):
        return compile_program_cached(self.kind, w, b)


@frozen
class ProgramAngle(Bloq):
    """r -> (r, angle, junk) by a compiled program whose only input is r; see `ProgramCompute`."""

    kind: str
    w: int
    b: int
    uncompute: bool = False

    @cached_property
    def signature(self):
        inner = ProgramCompute(self.kind, self.w, self.b, self.uncompute)
        side = Side.LEFT if self.uncompute else Side.RIGHT
        return Signature(
            [
                Register('r', QUInt(self.w)),
                Register('angle', QFxp(self.b, self.b), side=side),
                Register('junk', inner.signature.get_left('junk').dtype if self.uncompute
                         else inner.signature.get_right('junk').dtype, side=side),
            ]
        )  # fmt: skip

    def adjoint(self):
        return ProgramAngle(self.kind, self.w, self.b, not self.uncompute)

    def build_composite_bloq(self, bb, r, **regs):
        inner = ProgramCompute(self.kind, self.w, self.b, self.uncompute)
        if not self.uncompute:
            r, out, junk = bb.add(inner, r=r)
            angle = bb.add(Cast(QUInt(self.b), QFxp(self.b, self.b)), reg=out)
            return dict(r=r, angle=angle, junk=junk)
        out = bb.add(Cast(QFxp(self.b, self.b), QUInt(self.b)), reg=regs['angle'])
        r = bb.add(inner, r=r, out=out, junk=regs['junk'])
        return dict(r=r)


# ------------------------------------------------------------ registry

VARIANTS = {v.name: v for v in (Cordic(),)}
DEFAULT = 'hybrid'

from .angle_hybrid import Hybrid  # noqa: E402  (it builds on AngleVariant above)

VARIANTS['hybrid'] = Hybrid()


@lru_cache(maxsize=None)
def get(name: str) -> AngleVariant:
    try:
        return VARIANTS[name]
    except KeyError:
        raise ValueError(f'unknown angle variant {name!r}; known: {sorted(VARIANTS)}') from None


def junk_registers(bloq: Bloq):
    """The junk registers of an angle bloq, as RIGHT registers (the shape YoungCompute outputs)."""
    return [
        Register(reg.name, reg.dtype, shape=reg.shape, side=Side.RIGHT)
        for reg in bloq.signature
        if reg.name.startswith('junk')
    ]
