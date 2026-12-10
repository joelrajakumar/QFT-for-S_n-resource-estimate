"""Classical simulation of a bloq down to the gates of the compiled programs.

Qualtran's classical simulation uses a bloq's `on_classical_vals` when it has
one. The arithmetic bloqs have one (their integer model), which is what makes
the transform fast to simulate, but a check of the circuit must not use it.
`run` simulates a bloq by decomposing every bloq whose class is in `force`
(by default: every bloq this package defines) instead, recursively, so that
only Qualtran's own primitives (And, And^dagger, CNOT, X, XorK, Xor, the
bookkeeping bloqs, Free) act on the values. `Free` raises on a non-zero
register and `And^dagger` on a target that is not the AND of its controls, so
scratch that is not returned to zero is an error.
"""

from qualtran import Bloq
from qualtran.simulation import classical_sim as cs

_DECOMPOSITIONS = {}


def decomposition(bloq):
    """bloq.decompose_bloq(), cached (decompositions are deterministic)."""
    try:
        return _DECOMPOSITIONS[bloq]
    except KeyError:
        cb = _DECOMPOSITIONS[bloq] = bloq.decompose_bloq()
        return cb


def own_bloq(bloq) -> bool:
    """Bloqs defined in this package (module snqft.*)."""
    return type(bloq).__module__.startswith('snqft.')


class GateLevelSim(cs.ClassicalSimState):
    def __init__(self, cbloq, vals, force):
        super().__init__(cbloq.signature, cbloq._binst_graph, vals)
        self.force = force

    def step(self):
        binst = next(self._binst_iter)
        self.last_binst = binst
        if isinstance(binst, cs.DanglingT):
            return self
        pred_cxns, _ = cs._binst_to_cxns(binst, binst_graph=self._binst_graph)
        for cxn in pred_cxns:
            self.soq_assign[cxn.right] = self.soq_assign[cxn.left]
        bloq = binst.bloq
        in_vals = {
            reg.name: cs._get_in_vals(binst, reg, soq_assign=self.soq_assign) for reg in bloq.signature.lefts()
        }
        if self.force(bloq):
            out_vals = run(bloq, in_vals, self.force)
        else:
            out_vals = bloq.on_classical_vals(**in_vals)
            if out_vals is NotImplemented:
                out_vals = run(bloq, in_vals, self.force)
            if bloq.basis_state_phase(**in_vals) is not None:
                raise ValueError(f'{bloq} imparts a phase')
        self._update(binst, out_vals, None)
        return self


def run(bloq: Bloq, vals: dict, force=own_bloq) -> dict:
    """The output values of `bloq` on `vals`, decomposing every bloq for which force(bloq) is true."""
    return GateLevelSim(decomposition(bloq), vals, force).simulate()
