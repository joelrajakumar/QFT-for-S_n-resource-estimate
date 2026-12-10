# The accuracy of Grow's angles: statement and proof

This is the error analysis of the integer function in `grow_reference.py`
(`grow_angles`). It holds for every n, so it covers the sizes that cannot be
enumerated. `tests/correctness/test_grow_reference.py` and `benchmarks/grow/enumerate_shapes.py`
assert each numbered statement below on every shape they visit.

## Setting

Fix n >= 2 and b >= 8 with 2^b >= S (every b that the error budget produces is
far above that), and let S, F, fs, fz, J, s be `widths(n, b)`:

    S  = grow_slots(n)
    F  = b + ceil(log2(n (S - 1))) + 1
    fz = least integer with fz >= b + ceil(log2(fz + 2)) + 3,     J = fz + 2
    fs = b + t + 2, with t the least integer such that 2^t >= sqrt(n) J
    s  = 2 fs - F

s >= 0: since 4^t >= n J^2 and ceil(log2(n (S - 1))) < log2(n (S - 1)) + 1,
s = b + 2t + 3 - ceil(log2(n (S - 1))) > b + 2 + 2 log2 J - log2(S - 1) > 0.

Let lambda be a shape with m - 1 boxes, 1 <= m <= n, with v addable boxes of
contents x_0 < ... < x_{v-1} and v - 1 removable boxes of contents
y_0 < ... < y_{v-2}. They are integers and interlace strictly:

    x_0 < y_0 < x_1 < y_1 < ... < y_{v-2} < x_{v-1}.

v <= grow_slots(m) <= S, because a shape with v - 1 removable boxes has at
least v (v - 1) / 2 boxes. The registers hold S slots, the valid ones first.

Exact quantities, for i < v:

    p_i     = prod_j |x_i - y_j| / prod_{j != i} |x_i - x_j|
    tau_i   = p_i + p_{i+1} + ... + p_{v-1}
    theta_i = arcsin(sqrt(p_i / tau_i)) / (2 pi)   turns.

For i < v - 1 this is theta_i = theta(r_i) with r_i = p_i / tau_{i+1} and

    theta(r) = arctan(sqrt(r)) / (2 pi);

for i = v - 1 it is 1/4.

Computed quantities: W_i (`weights`), T_i = W_i + W_{i+1} + ... (exact integer
sums), and the output a_i (`angle(W_i, T_{i+1})`).

## Lemma

(i) a_i = 0 for every invalid slot (i >= v), and a_{v-1} = 2^(b-2), which is
exactly 2^b theta_{v-1}.

(ii) For every i < v - 1,

    |a_i - 2^b theta_i|  <=  1/2 + E,

    E = 2^b [ rho / (8 pi (1 - rho)) + ((2J - 1) eta + arctan(2^-(J-1))) / (2 pi) ] + (J / 2) 2^(b - fz),

    rho = (S - 1) n / 2^F,
    eta = arcsin( sqrt(2) / (Lambda - sqrt(2) J) ),     Lambda = 2^fs sqrt(2 (1 - rho) / n).

(iii) 1/2 + E < 0.664 < E_GROW = 0.67.

`error_bound(n, b)` evaluates 1/2 + E.

## Proof

**L0. p_i >= 1/m and sum_i p_i = 1.** p_i = d_{lambda + a_i} / (m d_lambda),
the probability of Eq. (3.2) of the paper, where a_i is the addable box of
content x_i and d is the dimension. The restriction of the representation
lambda + a_i to S_{m-1} contains lambda, so d_{lambda + a_i} >= d_lambda.

**L1. Every factor is a proper fraction.** Order the denominators of p_i so
that y_j is paired with the x on its far side: x_j if j < i, x_{j+1} if j >= i.
Then p_i = prod_j a_j / d_j with a_j = |x_i - y_j| and d_j = |x_i - x_{j'}|,
and by interlacing 1 <= a_j < d_j.

**L2. Weights.** For a valid slot the function computes P_0 = 2^F and
P_{k+1} = floor(P_k a_k / d_k) over the v - 1 valid factors (an invalid y_j
leaves P unchanged). Let pi_k = 2^F prod_{l < k} a_l / d_l. Then

    0 <= pi_k - P_k < k        (k >= 1),

by induction: pi_{k+1} - P_{k+1} = (pi_k - P_k) a_k / d_k + frac(P_k a_k / d_k),
the first term is in [0, k) because a_k / d_k < 1, the second in [0, 1). Hence

    0 <= 2^F p_i - W_i < v - 1 <= S - 1,

and W_i = 2^F p_i (1 - e_i) with 0 <= e_i < (S - 1) / (2^F p_i) <= (S - 1) m / 2^F <= rho
by L0. The choice of F gives 2^F >= 2^(b+1) n (S - 1), so rho <= 2^-(b+1) <= 2^-9.
In particular W_i >= 1 for valid slots, W_i = 0 for invalid ones, and
sum_i W_i <= 2^F.

**L3. Tails.** T_{i+1} is an exact sum of weights, so T_{i+1} = 2^F tau_{i+1} (1 - e')
with 0 <= e' < rho (a weighted mean of the e_k), T_{i+1} <= 2^F, and
T_{i+1} = 0 exactly when i >= v - 1.

**Proof of (i).** If i >= v then W_i = 0, the second square root is 0, and
`arctangent_turns` returns 0, which rounds to 0. If i = v - 1 then T_v = 0 and
W_i >= 1, the first square root is 0 and the second is at least 1 (s >= 0), so
`arctangent_turns` returns 2^(fz-2), and (2^(fz-2) + 2^(fz-b-1)) >> (fz - b) = 2^(b-2).

From here on i < v - 1, so there are at least two valid slots from i on, and
tau_i >= 2/m by L0.

**L4. Conditioning.** The function computes with the ratio
r~ = W_i / T_{i+1} = r_i (1 - e_i) / (1 - e'), so |ln(r~ / r_i)| < -ln(1 - rho) <= rho / (1 - rho).
Since d theta / d ln r = sqrt(r) / (4 pi (1 + r)) <= 1 / (8 pi) for every r > 0,

    |theta(r~) - theta(r_i)| <= rho / (8 pi (1 - rho)).

**Fact A.** If |delta| < |u| for plane vectors u, delta, the angle between u
and u + delta is at most arcsin(|delta| / |u|).

**L5. Square roots.** Let U = (X, Y) = (sqrt(T_{i+1} 2^s), sqrt(W_i 2^s)). Its
angle is 2 pi theta(r~), and

    |U|^2 = (W_i + T_{i+1}) 2^s >= 2^(F+s) (1 - rho) tau_i >= 2^(2 fs) (1 - rho) 2 / n,

so |U| >= Lambda. The function uses u_0 = (x_0, y_0) = (floor(X), floor(Y)),
with x_0, y_0 >= 1, and |u_0 - U| < sqrt(2). By Fact A the angle phi_0 of u_0
satisfies |phi_0 - 2 pi theta(r~)| <= arcsin(sqrt(2) / Lambda) <= eta, and
0 < phi_0 < pi/2.

**L6. The arctangent iteration.** Write alpha_i = arctan(2^-i), i = 0, ..., J - 1.
Iteration i replaces u_i = (x_i, y_i) by

    u_{i+1} = M_i u_i + delta_i,

where sigma_i = +1 if y_i >= 0 and -1 otherwise, M_i u = (x + sigma_i 2^-i y, y - sigma_i 2^-i x)
is the rotation by -sigma_i alpha_i followed by a stretch by sqrt(1 + 4^-i),
and delta_i collects the two floors of the shifts: each of its components lies
in (-1, 1), so |delta_i| < sqrt(2); delta_0 = 0.

*Lengths.* |M_i u_i| >= |u_i|, so |u_{i+1}| >= |u_i| - sqrt(2), and with L5
|u_i| >= Lambda - sqrt(2) (i + 1) >= Lambda - sqrt(2) J for all i <= J - 1.
By Fact A the angle phi_i of u_i satisfies

    phi_{i+1} = phi_i - sigma_i alpha_i + eps_i,     |eps_i| <= eta,   eps_0 = 0,          (1)

as long as the vectors stay in the open right half-plane, which the next
paragraph shows.

*The residual.* Let R_i = alpha_i + ... + alpha_{J-1} + alpha_{J-1}, with
R_J = alpha_{J-1}. Claim: |phi_i| <= R_i + (i - 1) eta for 1 <= i <= J.
For i = 1: phi_1 = phi_0 - pi/4 lies in (-pi/4, pi/4), and R_1 >= alpha_1 + alpha_2 + alpha_3 > pi/4.
For the step, R_1 + J eta < pi/2 (R_1 < 0.96 + alpha_{J-1}, and J eta < 0.001 by (iii) below),
so x_i > 0, sigma_i is the sign of phi_i (either sign if phi_i = 0), and the rotated angle has absolute
value | |phi_i| - alpha_i |. If |phi_i| >= alpha_i this is at most
R_i + (i - 1) eta - alpha_i = R_{i+1} + (i - 1) eta. Otherwise it is at most
alpha_i <= R_{i+1}, because alpha_i <= 2 alpha_{i+1} for every i (from
tan(2a) >= 2 tan(a)), which gives alpha_i <= alpha_{i+1} + ... + alpha_{J-1} + alpha_{J-1}.
Adding |eps_i| <= eta proves the claim for i + 1. So

    |phi_J| <= alpha_{J-1} + (J - 1) eta.

*The output.* Summing (1), phi_0 - sum_i sigma_i alpha_i = phi_J - sum_{i >= 1} eps_i, hence

    |phi_0 - sum_i sigma_i alpha_i| <= alpha_{J-1} + 2 (J - 1) eta,

and with L5

    |2 pi theta(r~) - sum_i sigma_i alpha_i| <= alpha_{J-1} + (2J - 1) eta.              (2)

**L7. Constants and clamp.** The function accumulates z = sum_i sigma_i c_i
with c_i = round(2^fz alpha_i / (2 pi)), so |z - 2^fz sum_i sigma_i alpha_i / (2 pi)| <= J / 2.
The final clamp to [0, 2^(fz-2)] does not increase the distance to
2^fz theta_i, which lies in that interval.

**L8. Rounding.** a_i = floor(z / 2^(fz-b) + 1/2), so |a_i - z / 2^(fz-b)| <= 1/2.

**Proof of (ii).** Add L4, (2) divided by 2 pi, L7 divided by 2^(fz-b), and L8.

**Proof of (iii).** rho <= 2^-9 gives 2^b rho / (8 pi (1 - rho)) <= 1 / (16 pi (1 - 2^-9)) < 0.0200.
From 2^fs >= 2^(b+2) sqrt(n) J and sqrt(1 - rho) >= 1 - rho,

    Lambda - sqrt(2) J >= sqrt(2) J (2^(b+2) (1 - rho) - 1) >= sqrt(2) J (2^(b+2) - 3) >= sqrt(2) J 2^(b+2) (1 - 2^-8),

so eta <= arcsin(1 / (J 2^(b+2) (1 - 2^-8))) <= 1.0001 / (J 2^(b+2) (1 - 2^-8)). Hence
J eta < 0.001, and 2^b (2J - 1) eta / (2 pi) < 1.0001 / (4 pi (1 - 2^-8)) < 0.0800.
By the choice of fz, 2^(b - fz) <= 1 / (8 * 2^ceil(log2 J)) <= 1 / (8 J), so
(J / 2) 2^(b - fz) <= 1/16 = 0.0625, and 2^b arctan(2^-(J-1)) / (2 pi) <= 2^(b - fz - 1) / (2 pi) < 0.001.
The sum is below 0.5 + 0.0200 + 0.0800 + 0.001 + 0.0625 = 0.6635.

## What the checks assert

| statement | asserted by |
|---|---|
| L0, L1, L2 (loss in [0, v - 1)), L3 (sum of weights <= 2^F), (i), and (ii) with the exact right-hand side | `grow_reference.check_shape`, on every shape visited |
| (iii) on a grid of n and b | `test_grow_reference.py::test_the_bound_is_below_the_constant` |
| the bound of L6 and L7 for the iteration alone (integer input, so without L5) | `benchmarks/grow/arctangent_bound.py`, every input at reduced widths (`python -m benchmarks.grow.arctangent_bound`) |

## What the lemma does not cover

- That a circuit computes this function. That is a check of integers against
  integers (see the implementation notes).
- Inputs that are not valid shapes. On those the circuit only has to be a
  well-defined reversible map, which holds by construction.
