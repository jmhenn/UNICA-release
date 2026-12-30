# One-loop box with internal mass

Box with four equal internal masses (`m2` is the mass squared) and massless legs, D = 4 − 2ε. The
6 basis integrals are the tadpole `T`, the bubbles `Bs`, `Bt`, the triangles `Cs`, `Ct` and the box
`D`, all with propagator powers one,

    I = int d^D k / (i pi^(D/2)) prod_i 1/(m2 - q_i^2 - i0).

| file | content |
|---|---|
| `de.json` | the DE in s, t, m2 |
| `derive_de.py` | derives the DE and tests it; `--check` compares with `de.json` |
| `spec.json` | input of `unica run` |
| `result.json` | its output |
| `eval.json`, `values.json` | input and output of `unica eval`: two other points, one with s = 5 > 4 m2 |
| `plan.json` | input of `unica plan`, which chooses the lines and writes a specification |

Commands, from the main folder:

    python -m unica run  examples/box/spec.json -o result.json
    python -m unica eval examples/box/eval.json -o values.json
    python -m unica plan examples/box/plan.json -o examples/box/spec_planned.json

The base point is (s, t, m2) = (−1, −2, 1), and ε = −1/1000. Conditions are imposed at four points
on three lines:

| point | (s, t) there | condition | number of conditions | free constants after it |
|---|---|---|---|---|
| L1, x = −2 | (−5, 0) | analyticity | 3 | 3 |
| L1, x = 1/2 | (0, −5/2) | analyticity | 3 | 1 |
| L2, x = 1/2 | (0, −3/2) | analyticity | 3 | 1 |
| L3, x = 1 | (0, −1) | exponent | 2 | 1 |

All four points lie in the interior of the Euclidean region: F = m2 (a1+a2+a3+a4)^2 − s a1 a3 − t a2 a4
is positive there. The last two points are redundant and test the first two. The run prints a
warning for the exponent condition on L3, because it removes terms with a fractional power. This is
intended here, since the basis integrals contain no square roots. The free constant is fixed by the
tadpole, T = Gamma(ε − 1).

The other integrals are compared with known values (`checks` in `spec.json`): the bubbles with
Gamma(ε) 2F1(ε, 1; 3/2; s/(4 m2)), the triangles and the box with direct integration. They agree
to at least 31 digits.
