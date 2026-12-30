# Input format

A run has two kinds of input files: the DE, and a specification that says where to look,
which conditions to impose, and which values are known. The specification is JSON; the DE is JSON or
Mathematica text. DE entries are rational expressions, read exactly by one parser
(`+ - * /`, `^` or `**` with integer exponents, `{}` or `[]` lists, `a b` as a product).
Floating-point numbers, square roots and function calls are refused.

## 1. The differential equation

Three forms are accepted. Parameters are substituted exactly before anything else:
ε from the spec, d = 4 − 2ε (or `d0 − 2ε` with `"d0"` in params) unless d is given, and
masses and other parameters from `"params"`.

Line DE, dI/dt = A(t) I. The base point is t = 0 and must be regular.

```json
{"var": "t", "masters": ["F", "dF"], "A": [["0", "1/(t-1)"], ["...", "..."]]}
```

The form `{"line": {"var": "t", ...}, "A": {"t": [[...]]}}` is
also read. Masters given as index lists become names `I(1,1,0,...)`.

Multivariate DE ∂I/∂x_j = A_j(x) I, restricted to the line x = x0 + t·dir. The spec
entry for the line must give `"line"`:

```json
{"vars": ["s", "t"], "A": {"s": [[...]], "t": [[...]]}}
```
```json
"line": {"x0": {"s": "-2", "t": "-1"}, "dir": {"s": "1", "t": "1"}}
```

Canonical DE dI = ε Σ_j M_j dlog(ℓ_j) I, with constant matrices M_j:

```json
{"vars": ["x", "y"], "letters": ["x", "1-x", "x-y"], "matrices": [[[...]], [[...]], [[...]]]}
```

Files. The `"de"` entry of a line in the specification is one of
- an inline object of one of the forms above;
- a JSON file name;
- `{"file": "de.m", "vars": ["s", "t"]}` for Mathematica text: a list of rules
  `{s -> matrix, t -> matrix}`, a list of matrices (then `vars` gives the order), or a
  single matrix;
- `{"collection": "path", "record": "box", "system": "basis1"}` for a collection with an
  `inventory.json` and the layout `families/<record>/<system>/`.

The integrability condition ∂_i A_j − ∂_j A_i + A_j A_i − A_i A_j = 0 of a DE in several
variables is checked exactly at a random rational point before a run starts, and a violation is
an error (`"check_integrability": false` in the specification skips this and is recorded).

## 2. The specification

```json
{
  "eps": "-1/1000",
  "params": {"m2": "1"},
  "dps": 40,
  "rho": "1/3",
  "verify": {"dps": 55, "rho": "1/6"},
  "real": true,
  "classes": {"amax": 8, "dmax": 4, "adenom": 2, "pmax": 6},
  "lines": [
    {"name": "L", "de": "de_line.json", "side": 1,
     "points": [{"t": "1",   "conditions": ["exponent"]},
                {"t": "3/2", "conditions": ["analyticity"],
                 "reason": "inside the Euclidean region"},
                {"t": "2",   "conditions": ["exponent"], "sides": {"1": -1}}],
     "default_conditions": []}
  ],
  "known":  {"T": "gamma(1-eps)**2/gamma(1-2*eps)"},
  "checks": {"I(0,1,1,0,1,1,0,1,0,0,0,0,0,0,0)": "-497664.594319310527963703869"},
  "normalisation": {"B": "sqrt(t-3*m2)"}
}
```

In the files the parameter x of a line is called `t`, and the basis integrals are called `masters`.

A key that is not listed here is an error, at every level, because a misspelt key would
otherwise be ignored silently. Free for notes are all keys that begin with an underscore,
`comment`, `reason`, and what the planner writes for the reader (`letters`, `side_reason`,
`side_detail`, `direction_test`, `adjacent`, `passes`, `why`, `notes`, `rules`, `skipped`, ...).

The whole specification:

| key | meaning |
|---|---|
| `eps` | exact rational, required. It must agree with the ε of a DE file that has a fixed value. An exponent b + f + a·ε is given its label (a, f) at this one number, and two labels can be the same number: at ε = −1/10, 0 = 1/2 + 5ε. If the DE contains ε as a symbol, the labels are read at a second value, ε = −1/1000003, and the exponents at `eps` must be b + f + a·`eps` with the same classes and multiplicities (setting `labels`, on by default); this holds for every point, also those computed with the loop matrix, and a point that fails it stops the run with an error. Then a value such as −1/10 works as well; only a true coincidence of two classes of one point is refused. Every dependence on ε must be through the symbols `eps` or `d`: a parameter set to a number that depends on ε defeats the test. If the DE is given at one numerical ε (or with `labels=0`), a point with an exponent that has two labels with |a| ≤ 3·`amax` is refused with an error. No two labels coincide if ε = p/q with a prime factor of q above 4·`amax`·`adenom` (64 by default; e.g. −1/1009), or q > 4·`amax`·lcm(1…`dmax`) (384 by default; e.g. −1/1000); the loop matrix also refuses labels that are only close to each other, so it can refuse further values. Limit with one ε: an exponent that is not of the form of the window (other f, or |a| > 3·`amax`) and equals a label at this ε is taken for that label; no test at one value can see this |
| `params` | exact values of masses and other parameters |
| `dps` | working precision in decimal digits, default 50, at least 15 |
| `rho` | loop radius as a fraction of the distance to the nearest other singular point (or to 0), default 1/3, between 0 and 1 |
| `verify` | second pass `{dps, rho}`, default dps + 20 and rho/2. It needs more digits and another radius. `false` skips it; the status is then at best `unverified` |
| `real` | the basis integrals are real at the base point (Euclidean region). Real and imaginary parts of every condition are then imposed separately |
| `classes` | search window. Candidate exponents f + a·ε have \|a\| ≤ `amax` in steps of 1/`adenom` and f = j/d with d ≤ `dmax`; pole orders up to `pmax`. If the window is too small the run stops; for exponents the error lists the unexplained eigenvalues with the closest (f, a) |
| `lines` | one or more lines, see below. All must have the same base point and the same basis integrals in the same order, since the conditions of all lines act on one vector I(0) |
| `known` | inputs. The key is the name of a basis integral, or its index (from 0) if no basis integral has a number as name. The value is an expression in ε and the parameters, or `[re, im]` |
| `checks` | held-out values in the same form. They are never used to solve, only compared. A basis integral cannot be in both lists |
| `normalisation` | declared factors of the basis integrals, see below |
| `min_digits` | digits required of the two-pass agreement, of the inputs if there are more than needed, and of the checks; default dps/4. A reference value written with fewer digits is compared to its own accuracy |
| `count` | `false` skips the table of free constants with and without each block |
| `jobs` | number of processes. Default: the environment variable `UNICA_JOBS`, or else up to 4, not more than there are idle processors, and 1 for fewer than 10 basis integrals. The result does not depend on it |
| `speed` | switches of the speed-ups, a string such as `"adjoint=0,adaptive=3"` or `"off"` (see `unica/speed.py`); the environment variable `UNICA_SPEED` has priority. They change the cost, not the conditions |
| `scout` | `true`: the points worth computing are chosen first in double precision; `{"need": N}`: in addition the run stops before the numerical work if more than N free constants are expected. See section 3 |
| `F` or `family` | optional: the second Symanzik polynomial, or the propagators from which it is computed, used to test the base point, see below |
| `check_integrability` | see section 1 |
| `check_regular` | `false` skips the exact test that the points are regular singular points of the equation; this is recorded in the notes. Default: the test is made before the numerical work, and a condition at an irregular singular point stops the run |

Test of the base point. The Euclidean region is the set of points with F > 0 for all positive Feynman parameters.
If `F` or `family` is given, the run tests the base point before the numerical work:

- No coefficient of F is negative: the point is accepted without a message. Coefficients that vanish are allowed; the
  point can then lie on the boundary of the region.
- F is negative at some positive parameters, which are found by a search and confirmed with exact numbers, or F vanishes
  identically: warning that the base point is not in the Euclidean region.
- F has coefficients of both signs, and no negative value was found: warning that the point could not be shown to be
  Euclidean. Positive coefficients are sufficient, not necessary. For example, F of a bubble with two equal masses has a
  negative coefficient for 0 < s < 4m² but is positive.

Outside the Euclidean region the sides of the paths have to be given (`side`, `sides`). The
integrals are in general complex, so `"real": true` is wrong; the warning says so if it is set. The warnings are also in the result (`warnings`, `base_point_test`). They do not
stop the run and change no number. Without `F` and `family` one line says that the base point was not tested.

F is given as text or through the propagators:

```
"F": "-s*a1*a3 - t*a2*a4 + m2*(a1+a2+a3+a4)^2"
"family": {"loop_momenta": ["k"], "external": ["p1", "p2", "p3"],
           "propagators": ["k^2 - m2", "(k+p1)^2 - m2", "(k+p1+p2)^2 - m2", "(k+p1+p2+p3)^2 - m2"],
           "kinematics": {"p1^2": "0", "p2^2": "0", "p3^2": "0", "(p1+p2)^2": "s", "(p2+p3)^2": "t", "(p1+p2+p3)^2": "0"}}
```

In `F`, all symbols that are neither kinematic variables nor `params` are Feynman parameters. A longer form is
`{"F": "...", "parameters": [...], "sectors": ["1111", ...]}`. In `family` the propagators are quadratic, q² − m² with the
metric (+,−,−,−), or m² + q² with `"metric": "mostly plus"`.

A line:

| key | meaning |
|---|---|
| `name` | used in labels, default `L1`, `L2`, ...; no two lines may have the same name |
| `de` | the DE, see section 1 |
| `line` | `{"x0": ..., "dir": ...}` for a DE in the kinematic variables |
| `base` | for a DE in the line parameter itself: the base point `{variable: value}`, so that it can be compared with that of other lines |
| `side` | +1 or −1: real singular points on the way are passed above (t + i0) or below, for every point of the line. The correct side is the one of m² − i0. If no side is given, points beyond the base point (t > 0) and infinity are reached above the real axis and points behind it (t < 0) below. This is m² − i0 if the base point is Euclidean (F > 0 there). The run tests the base point if `F` or `family` is given, see below; the path record of each point states the side and the reason |
| `points` | list of points, see below |
| `default_conditions` | conditions at every finite singular point that is not listed. An exponent condition is applied in this way at real points only; the complex points left out are listed in the result |
| `normalisation` | factors for this line only. They replace those of the whole specification basis integral by basis integral |

A point:

| key | meaning |
|---|---|
| `t` | the singular point: an exact number, an algebraic expression such as `"sqrt(2) - 1"`, or `"inf"`. It must be a singular point of the line DE exactly. Only an irrational or complex root may also be given as a decimal number, with at least ten digits |
| `conditions` | list of conditions, see below |
| `side` | the side for this point; replaces the side of the line and the default |
| `sides` | sides of single intermediate points, `{"0": -1}`. The index counts the real singular points between the base point and t, starting from 0 next to the base point. The others are passed on `side` |
| `path` | list of vertices from 0 to the approach point; replaces the default route. The sides that it takes are worked out and recorded |

Alternative names are accepted: `rows` for `conditions`, `default_rows` for `default_conditions`,
`F` for `exponent` and `A` for `analyticity`.

### Conditions

| name | condition at the point |
|---|---|
| `exponent` | the exponent condition: at a finite real singular point, for ε < 0 and on the physical sheet, no term with a > 0, and the terms with a = 0 have no fractional power and no logarithm. Terms with a < 0 are allowed. Rational factors in the basis integrals do not matter; square roots have to be declared. Refused at infinity and for ε ≥ 0 |
| `analyticity` | the analyticity condition: the integrals are analytic at the point. It applies in the interior of the Euclidean region and where the Landau equations have no solution. Never a default; at a threshold it is false |
| `{"forbid": "...", "nolog": "...", "name": "..."}` | custom condition. `forbid` and `nolog` are comparisons in `a` and `f`, e.g. `"a > 0 or f == 1/3"`: terms that do not occur, and terms that occur without logarithm. Numbers are exact. `name` appears in the results |

Here the terms are (t − t_k)^(b + f + a·ε) log^p(t − t_k) with integer b and 0 ≤ f < 1. A class is the set of terms with
the same (a, f).

If the line parameter is not linear in the kinematic invariants, a finite value of it can correspond to infinite
kinematics. The exponent condition must not be imposed there. The program cannot detect such points.

The conditions refer to the integrals on the chosen sheet, and the route (side, path) defines that sheet.

### Declared normalisation factors

A basis integral is often a Feynman integral times an algebraic factor, I_i = r_i · F_i. If r_i
vanishes, diverges or has a root at a singular point, it changes the exponents there, and a
condition imposed on I_i would be wrong: with r = √(t − 1), the exponent condition at t = 1 would remove
the correct solution. The entry

```json
"normalisation": {"B": "sqrt(s*(s-4*m2))", "C": "(t-1)**(1/3)/(s-t)", "D": "(s-4)**(-eps)"}
```

declares r_i, and the conditions are imposed on F_i = I_i / r_i. The DE, the inputs, the
checks and the values of the result remain those of I.

- r is a product of rational functions, with rational coefficients, to rational powers. The
  powers may contain ε. Variables are those of the DE, the parameters, ε, and `t` for the
  parameter of the line if the DE has no variable `t`.
- Constant factors, also imaginary ones, and the choice of the branch are irrelevant.
- F_i must be a Feynman integral up to a factor that is regular and non-zero at the points
  where conditions are imposed. Factors that are regular and non-zero there need not be declared.
- Refused are factors with a zero or singularity inside or close to the loop that is not the singular
  point itself, factors that vanish on the whole line, and other functions.

The warning "the exponent condition excluded the fractional powers ..." in a result lists classes with
a = 0, f ≠ 0 that were removed. Either they belong to unwanted solutions, or a factor was
forgotten.

## 3. Running

```
python -m unica run spec.json -o result.json [--no-verify] [--jobs K] [--scout [--need N]]
```

The result, its `status` and the exit codes are described in
[result_format.md](result_format.md). Errors in the input (unknown keys, a point that is not
singular, different base points, the exponent condition at infinity, a condition at an irregular
singular point, ...) and failed safeguards (incomplete class census, a pole order that cannot be decided) stop the run with exit code 1 and without a
result.

With `--scout`, which needs the condition `exponent` at every point, the program first solves the DE along every line in double precision and reads off which points give
conditions. Only these points are then computed at full precision. If constants remain free, the points left out are
computed too. With `--need N` the run stops before the numerical work if more than N free constants are expected.

For long computations the conditions can be computed separately, stored, and analysed later:

```
python -m unica build spec.json --list                        # labels of the points
python -m unica build spec.json -o a --pass 1 --point 'L1:*'  # writes a.pass1.json
python -m unica build spec.json -o b --pass 1 --point 'L2:*'
python -m unica build spec.json -o c --pass 2
python -m unica analyse a.pass1.json b.pass1.json c.pass2.json -o result.json
python -m unica analyse a.pass1.json b.pass1.json --select '*:exponent' --reference values.csv
```

The first `analyse` gives the same result as `run`. Patterns are shell patterns on the labels
`<line>:t=<point>` (build) and `<line>:t=<point>:<condition>` (analyse).

The exact test for regular singular points can be run on its own, for all singular points of
all lines and for infinity:

```
python -m unica regular spec.json -o report.json [--conditions-only] [--time-limit S] [--cross-check SIZE] [--certificates]
```

It prints one line per singular point and writes, per line and per irreducible factor of the
denominator, the records described in `unica/regularity.py` (`points`, `factor`, `pole_order`,
`pole_order_blocks`, `regular`, `blocks`, and whether the specification has `conditions` there).
Exit code 0: all tested points are regular; 2: a point is undecided within the time limit;
3: a point is irregular.

## 4. Values at other points

`python -m unica eval eval.json -o values.json` continues the boundary vector to target
points:

```json
{"de": "...", "eps": "-1/1000", "base": {"s": "-1", "t": "-2"},
 "values": "result.json",
 "prescription": {"s": 1, "t": 1},
 "targets": [{"name": "phys", "point": {"s": "5"}, "via": [{"s": "5", "t": "-2"}]}]}
```

The path is straight from the base point through the `via` points to the target; a
variable not given keeps its base value. Real singular points on a segment are passed on
the side fixed by the prescription (or `"side"`). If a segment crosses singular points and
the prescription asks for opposite sides, the run stops and asks for a via point. Each
target reports `digits_min`, the agreement of two transport passes. The accuracy of the
boundary vector itself is that of the run it came from.

A segment that passes a singular point without a fixed side is an error. The boundary values must have the status
`verified`; for `unverified` there is a warning, and any other status needs `"force": true`.

## 5. Planning a run

`python -m unica plan plan.json [--survey] [-o spec.json]` proposes lines through the base point and writes a specification.
`--survey` lists the classes (a, f) at every singular point of the lines, with multiplicity and power of the logarithm,
without imposing a condition.

| key | meaning |
|---|---|
| `de`, `eps`, `params` | as in the specification |
| `base` | base point `{variable: value}`; must be a regular point of the DE |
| `fixed` | variables kept at the base value |
| `lines` | number of lines to propose, or a list of `{"dir": {...}}`, optionally with `side` and `sides` |
| `max_coeff` | largest integer in the proposed directions, default 2 |
| `letters` | optional list of singular surfaces; default: the factors of the denominators of the DE |
| `prescription` | signs of the imaginary parts, e.g. `{"s": 1}` for s + i0 |
| `F` or `family` | as in section 2 |
| `rules` | conditions for each singular surface, see below |
| `known`, `checks`, `dps`, `rho`, `verify`, `real`, `classes` | copied into the specification |

```
"rules": {"default": ["exponent"],
          "t": {"conditions": ["analyticity"], "adjacent_only": true, "reason": "interior of the Euclidean region"}}
```

The keys of `rules` are factors of the denominators, `inf`, or `default` for all finite real points without a rule of their
own. `adjacent_only` applies a rule only at points reached without passing another singular point. Points left without a
condition are listed under `skipped`. The planner does not check that a rule holds.
