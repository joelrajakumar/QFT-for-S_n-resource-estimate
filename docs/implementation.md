# Implementation and accounting

The coverage and resource figures below describe the manuscript baseline.

## Accounting conventions

For an input of size n, the total Toffoli-class count is `N_rot * C_rot + C_rest`. Here `N_rot` counts controlled Young rotations, `C_rot` includes the cost of updating one rotation's control, and `C_rest` includes Grow-angle arithmetic and the shape update. A Toffoli, temporary AND or controlled swap contributes one unit. Measurement-based AND uncomputation is free in this model. The lookup implementation's approximate swaps are charged at four T gates per Toffoli-class unit. Fixed single-qubit rotations have a separate count and synthesis budget. Qubit counts are logical. Circuit depth, routing and physical error correction are outside the estimate.

`python -m snqft.report --out build/report` writes the resource report, with both Young-angle variants and the breakdown by operation. `python -m snqft.verify_transform` gives the operator-norm checks on small groups.

## What is checked, and how well

| Claim of the paper | How it is checked here | Coverage |
|---|---|---|
| N_rot is the sum of Eq. (4.11) and obeys the bound of Theorem 4.3 | The closed-form level sums against a direct sum; k_m against Eq. (4.1) evaluated to 60 digits (`tests/correctness/test_schedule.py`) | Exact. Direct sums up to m = 30,000; bound for every n < 5,000 and the table sizes |
| C_rot is the cost of one Young rotation | Qualtran counts the explicit circuit. For each angle circuit, its counted cost equals the cost of its own decomposition (down to And, And^dagger, CNOT, X and the library lookup), and the program the checker runs is the object whose gates the bloq reads (`tests/correctness/test_angle_checks.py`); the cost is the same in forward and inverse attempts | Exact for this implementation; decompositions compared at small widths |
| A Young rotation acts as Eq. (2.12) | In three parts (`tests/correctness/test_young_rotation.py`): the two classical parts by classical simulation of the circuit, the rotation part by its matrix; their composition equals the coefficients that the small-n simulation applies | Classical parts: every pair of 4-bit contents, and samples at the widths of n = 10^6 and 10^12. Rotation part: every input for b = 2 and 3 |
| The angle of a Young rotation is within its claimed bound (0.51 units of 2^-b turns, both circuits) | `python -m snqft.verify`, for every angle circuit, through the plug-in contract only (`snqft/angles.py`): the integer model against arcsin(1/r)/(2 pi) to high precision; the program's gate list run forward on the bit planes of all inputs (output = model) and backward (every scratch bit returns to zero); every table entry against the exactly rounded value; the library lookup by classical simulation at every address, and its inverse; the whole angle circuit and its inverse by classical simulation at sample values. Mutation tests show that each kind of fault is caught | **Every value of the register for n <= 10^6** (2,097,152 values at n = 10^6) and every table entry and address. At n = 10^9 and 10^12 every r < 2^20 and a sample above (1,441,792 values). Largest error 0.50000 (hybrid), 0.50008 (cordic) |
| Total = N_rot * C_rot + C_rest (Eq. 4.12) | Three counts of the same circuit agree (`tests/correctness/test_cost_identity.py`): each level's own decomposition, the aggregated call graph used for large n, and N_rot * C_rot plus C_rest summed from its components | Explicit circuits up to n = 40; beyond that the same level sums |
| C_rest = O~(n^2) and pi n^(3/2) + O(n) fixed rotations (Lemma B.1) | The report prints C_rest / n^2: it grows from 5.6e3 at n = 10^2 to 2.5e4 at n = 10^6 (8.7e4 at n = 10^12, listed with the other sizes); the share of the Young rotations rises towards 1 with n | Numerical, at the sizes of the table |
| The angles of Grow are within E_GROW = 0.67 units of 2^-b (the bound the budget uses) | The function is the specification of benchmarks/grow/grow_reference.py, whose bound is proved in docs/grow-angle-bound.md (not re-derived here). That the circuit computes it: the package's model against the reference on every shape (`model_on_all_shapes.py`); the whole circuit, simulated down to its gates, and its inverse on every register value at reduced sizes (`pytest tests/correctness/test_grow_reference.py`, 25 tests); each program on every input at reduced sizes, forward and backward; the counted gate lists at full size on the inputs that occur (`python -m snqft.verify_grow`). The angles are also compared with exact arithmetic (`snqft.verify`) | **Every shape for n <= 64** (10,566,508 at n = 64), function and gate lists. For n = 10^3, 10^4, 10^6: every shape with up to 30 boxes, the extreme shapes, and 131,072 random inputs per program. Largest error against exact arithmetic 0.512 units (bound 0.67) |
| Complete transform on coset-digit inputs | `snqft.simulate` compares the ideal-angle construction with irrep matrices. `snqft.verify_transform` independently compares all columns using the finite Young and Grow angle words, retaining first-leakage amplitudes. | Finite words at the selected precision through S5. Fixed Mix uses numerical rotations and shape updates use their defining action. See [the validation notes](validation.md). |
| The error is at most eps (Theorem 4.3) | b is the least number of bits with 2 pi (N_young e_young + N_grow e_grow) / 2^b <= 0.99 eps, where e_young = 0.51 is the bound the check above enforces and e_grow = 0.67 the bound of the lemma (`snqft/params.py`); 0.01 eps is left for the fixed-angle rotations. The computed angles use 0.51 to 0.88 of eps at these bounds | Rests on the two angle rows above; the fixed-angle rotations are assumed synthesized to the tolerance the report lists |
| Qubits: (3/2) n log2 n + O(n), plus lower order | Qualtran's `QubitCount`; for n > 64 the peak of the last level, which equals the count of the full circuit for n <= 23. The peak falls while Grow's angles are computed, at every size; for n <= 10^4 the scratch of one call of their angle program is the largest part of the workspace | An upper bound for this implementation: every AND result keeps its qubit until uncomputed (XOR and NOT results overwrite operands that are not read again) |

## What is not established

- **The update of the stored shape is a cost model, not a circuit.** It is
  charged a list of operations meant as an upper bound
  (`rest.shape_update_callees`), below 10^-3 of the gates for n >= 10^3
  (3.5e-4 at n = 10^3).
- **The accuracy of Grow's angles rests on a lemma this repository does not
  re-derive.** `docs/grow-angle-bound.md` proves that the specified
  function is within E_GROW = 0.67 units of 2^-b on every shape and asserts each
  step of the proof on its own runs; here it is checked that the circuit
  computes that function: on every shape for n <= 64, and on the shapes and
  inputs listed above for larger n, which cannot all be tried. The bound itself
  is checked against exact arithmetic only on the shapes of `snqft.verify`.
- **The circuit equals the function on every register value only at reduced
  sizes** (2 and 3 slots, 2- and 3-bit contents, in the acceptance tests; each
  program on every input at the sizes listed in `tests/correctness/test_arithmetic.py`). At
  full size the integer model, which mirrors the circuit's divider and word
  truncations off the shapes, is compared with the gate lists on the inputs
  that occur and on random inputs.
- **No proof of the arithmetic-only angle's accuracy for every size.** The
  Young angles are enumerated up to n = 10^6 and, above, every r < 2^20 and a
  sample. The series of the default angle circuit has a written error bound
  (`snqft/angle_hybrid.py`); the integer square root and CORDIC of `cordic` do
  not.
- The matrix of the rotation part is computed only for 2 and 3 angle bits; the
  circuit is the same construction at every width.
- The small-n simulation applies each operation by its defining action. It
  checks the algorithm and the encoding, not the gates.
- Qualtran's library bloqs (adders, comparators, the temporary AND and its
  inverse, the lookup `QROAMClean` and its measurement-based inverse, uniform
  state preparation, addition into the phase-gradient state) are used as they
  are. The lookup is checked by classical simulation at every address; its
  cost is Qualtran's. Qualtran's `QROM` keeps table data in 64-bit integers
  and its classical simulation of the `QROAMClean` inverse fails for targets
  wider than 32 bits, so the lookup's target is split into registers of at
  most 32 bits (`angle_hybrid.QROAMCleanWide`); this changes no Toffoli-class
  count.
- The fixed-angle rotations are counted, not synthesized. Their angles are
  held in double precision. Qualtran classifies rotations by angles below
  about 1e-11 as Clifford, so up to 2b rotations that prepare and unprepare the
  phase-gradient state are missing from the count of fixed rotations; the
  tolerance the report gives each fixed rotation counts them.
- Not included: depth, Clifford counts outside the Young angle, layout and
  error correction.

## Decisions taken with measurements

Arithmetic and tables:

- **The arithmetic stays the repository's own compiler** (`snqft/reversible.py`):
  Qualtran has no integer divider, square root or CORDIC. Its AND gates are
  temporary ANDs uncomputed by measurement, its full adder uses one AND per
  bit, and the angle of a Young rotation is computed once and uncomputed once.
- **The table is Qualtran's `QROAMClean`** at its default block sizes, with
  its measurement-based inverse.
- **Divisions are non-restoring** (quotient only), in the series of the Young
  angle and in the steps of Grow's weights: 6,048 AND gates per step at
  n = 10^6 against 9,133 restoring.
- **The signed rotation is not replaced**: even at 2b instead of about 4b
  Toffoli-class gates the total would fall by at most 2.2% at any reported n.

Grow's angles and scratch space:

- **Grow's angles compute the specified function** (`snqft/grow.py`): a running
  product per slot, one multiply-and-divide per factor in F + 1 bits; exact
  tails; per slot two integer square roots, the vectoring arctangent and
  rounding to b bits. The square roots keep each remainder at its live width
  (8,095 AND gates per angle at n = 64 against 16,759 at full width).
- **Once per level.** The weights are computed before the rounds of a level and
  held through them (S (F + 1) qubits), the angles likewise (S b qubits); tails
  are rebuilt when needed. Each step program runs four times per level, each
  angle program twice. Keeping the scratch of every step of a chain instead
  would halve the steps' gates (16.7% of the total at n = 64, 7.2% at 10^3) but
  add about (S - 1) times a step's scratch in qubits (nearly doubling them at
  n = 64); not adopted.
- **XOR and NOT results overwrite dead operands** (`Program.wire_of`), greedily
  in program order, in every compiled program: the AND count is unchanged, the
  scratch of a program roughly halves (the angle program of Grow at n = 64:
  19,149 wires instead of 36,080 nodes), and so do its CNOTs on those nodes.
- **The Young angle uses a 16-entry table at every n** (the authors' choice: one
  circuit is reported). C_rot is 901, 966, 2,099, 4,110, 6,647, 10,085, 29,274 and 63,434
  at n = 64, 10^2, 10^3, 10^4, 10^5, 10^6, 10^9 and 10^12.

## The implementation in brief

**Registers.** Each entry of P is stored as the content of its box, in
floor(log2 n) + 2 bits (a content c is stored as c + n, and 0 means "empty").
Each entry of Q is the index of its box among the removable boxes at that
point. The shape is stored as the contents of its addable and removable boxes.
The coset digit j_m is stored as j_m - 1 in the content register of the next
entry, which is still unused at level m. A level also uses a flag qubit and a
copy of the new box's content.

**One level** (`transform.Level`): compute the weights and the angles of Grow
from the shape (once per level, `arithmetic.GrowthAngles`); apply the attempt
Mix . Move . Grow and k_m amplification rounds, holding them; uncompute the
angles and the weights; update the shape and Q. The stored shape does not
change during the rounds.

**A Young rotation** (`young_rotation.YoungRotation`): sort the two contents,
compute t = arcsin(1/r)/(2 pi) for their difference r to b bits, rotate the
qubit that records their order by the angle held in t (one addition into a
phase-gradient state), and uncompute. The angle is computed once; its scratch
is kept through the rotation, which does not touch it, and erased afterwards,
its ANDs by measurement. Its cost is that of computing the angle, plus that
of uncomputing it (zero for compiled arithmetic, 92 to 124 for the table),
plus O(b + log n).

**The angle circuit is a plug-in** (`angles.py`): an integer model, a claimed
error bound, a bloq r -> (r, angle, junk) whose adjoint uncomputes, and the
compiled program and table inside it, which is what `snqft.verify` checks.
Two are provided. `hybrid` (default, `angle_hybrid.py`): for r < 16 an exactly
rounded 16-entry table read by `QROAMClean`; above, the odd series
arcsin(1/r) = sum c_j r^-(2j+1), evaluated by Horner with non-restoring
divisions by r only, ceil(b / 8) terms, rounded to nearest. `cordic`
(arithmetic only): integer sqrt(r^2 - 1) and vectoring CORDIC, rounded to
nearest. `Params.build(n, eps, angle=...)` selects one; the report gives both.

**Arithmetic** (`grow.py`, `fixedpoint.py`, `reversible.py`, `arithmetic.py`):
multiplication, division, integer square roots and the vectoring arctangent.
Each function is compiled to a straight-line program of XOR, NOT and AND
nodes; its gate list (`Program.gates`) is what the decompositions, the gate
counts and the checker read. AND nodes are temporary ANDs, uncomputed by
measurement, and keep their qubit until then; a XOR or NOT node takes over the
qubit of an operand that no later node reads. For n <= 10^4 the qubit count is
dominated by this scratch space, mostly that of one call of Grow's angle
program.

**Grow's angles** (`grow.py`, the function of benchmarks/grow/grow_reference.py).
For slot i, the weight W_i is the running product P <- floor(P |x_i - y_j| / |x_i - x_k|)
from 2^F over the removable boxes; the tails T_i = W_i + T_{i+1} are exact;
the angle is round_b(arctan(isqrt(W_i 2^s) / isqrt(T_{i+1} 2^s)) / (2 pi)),
s = 2 fs - F. The sizes F, fs, fz are formulas in n and b (`grow.widths`), not
chosen here. `grow.model` is the circuit's integer function on every register
value; on shapes it is the reference function.

**Precision.** b is the least number of bits with
2 pi (N_young e_young + N_grow e_grow) / 2^b <= 0.99 eps (`params.py`), with
e_young = 0.51 and e_grow = E_GROW = 0.67, and at least 8 (the domain of the
lemma; this binds only for very loose eps). b = 22 at n = 16 and 28 at n = 100.

**Large n.** The full chain of levels is built explicitly up to n = 64. Beyond
that, gate counts multiply each bloq of a level by its exact number of
occurrences (`schedule.level_sums`, in closed form), and the qubit count is
that of the last level.

## Why the input test needs only two registers

The paper's test (Eq. 4.5) compares the working shape with a copy of the
original shape. Here the reflection about valid inputs tests only that the
flag is 0 and that the content register of entry m is empty. Step 1 of the
proof of Lemma 4.1 then reads as follows. Apply the inverse attempt to a
successful output:

1. The inverse of Mix leaves the digit in a superposition of the m valid
   values, and the part with flag 1 is rejected.
2. The inverse of Move preserves the shape lambda + a of the left tableau and
   does not touch the copy, which holds the content of the added box a. Entry
   m is now in some removable box a' of lambda + a.
3. If a' is not a, then a' is a removable box of lambda. Its content differs
   from the content of every addable box of lambda, because the two sets of
   contents interlace strictly. The inverse of Grow acts only on "empty" and
   the contents of the addable boxes of lambda, so the content register of
   entry m stays nonzero and the test rejects.
4. If a' is a, the copy is cleared and the inverse of Grow returns "empty"
   with the growth amplitude, leaving a standard tableau of shape lambda.

So every accepted component is a valid input with a clean copy, and Step 2 of
the proof applies unchanged. The simulation uses exactly these two
reflections.

## Names

| Paper | Code |
|---|---|
| k_m, theta_m (Eq. 4.1); N_rot | `schedule.k_amp`, `schedule.theta`; `schedule.n_rot` |
| Young rotation; C_rot | `young_rotation.YoungRotation`; `costs.c_rot` (the rotation with its control: `transform.LadderStep`) |
| Grow, Mix | `rest.Grow`, `rest.Mix` |
| Move (Fig. 1) | `transform.Move` |
| U_attempt, W_m | `transform.Attempt`, `transform.Round` |
| Reflections about success and about valid inputs | `rest.ZeroReflection` on (flag, digit) and on (flag, content of entry m) |
| One induction step; F_n | `transform.Level`; `transform.QFTSymmetricGroup` |
| b | `Params.b` |
