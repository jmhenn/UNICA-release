# Result format

`python -m unica run` and `python -m unica analyse` write a JSON object with
`"schema": "unica-result/1"`. `python -m unica build` writes condition blocks with
`"schema": "unica-blocks/1"` (section 5). The number changes when a key changes its meaning or
disappears; keys may be added without a new number.

## 1. Status

Read `status` first. `values` is present only for the first two.

| `status` | meaning | exit code |
|---|---|---|
| `verified` | two passes agree in the number of constants, in the number of conditions, class table and pole orders of every point, and in the values to `min_digits`; the inputs are consistent and all checks hold | 0 |
| `unverified` | the same for a single pass, so there is no error estimate | 0 |
| `incomplete` | constants are left free that the known values do not fix | 2 |
| `failed` | passes, inputs, checks or conditions contradict each other | 3 |

Exit code 1 means an error in the input or a safeguard that stopped the computation; no
result is written. `status_reasons` says why the status is not `verified`; for `verified` and
`unverified` it can also contain the remark that nothing in the run is redundant.
`warnings` lists what the reader should look at: a base point that is not Euclidean, remarks of the planner, base points that could
not be compared, fractional powers that the exponent condition removed, points not computed, a selection of
conditions.

For `failed` the numbers are kept under `rejected_values`, for finding the error only.

`verified` is a statement about the numerical solution of the problem as it was posed. The
second pass changes the precision and the loop radius only. It finds lost digits and wrong
decisions about ranks. It cannot find a wrong side, a wrong input or a condition that does not
hold; only redundancy can, see `redundancy`.

## 2. Top level

| key | content |
|---|---|
| `schema`, `unica_version` | version of the format and of the program |
| `status`, `status_reasons`, `warnings` | section 1 |
| `eps`, `params` | as in the specification |
| `base` | base point {variable: value}; null if the DE is given in the line parameter and `base` was not declared |
| `base_point_test` | outcome of the test whether the base point is Euclidean: `status` is `Euclidean`, `not Euclidean` (with positive parameters `alpha` and the negative value of `F` there), `undecided` or `not tested` |
| `dps`, `rho`, `classes` | settings of the first pass |
| `min_digits` | digits that were required |
| `N`, `masters` | number and names of the basis integrals, in the order of all vectors |
| `sha256` | hashes of the inputs: `conditions` (points, sides, paths, conditions, factors), `systems` (each DE as given, per line), `lines` (each DE on its line, after inserting ε and the parameters) |
| `points` | what was found and imposed at each point, first pass; section 3 |
| `skipped_points` | points to which a default condition was not applied, with `line`, `t`, `conditions`, `why` |
| `null_space` | first pass: `N`, `conditions` (their number), `null_dim` (free constants), `gap_orders` (orders of magnitude between the largest singular value that counts as zero and the next one), `log10_sv_smallest`, `real`; `flags`: reasons why the number of free constants cannot be trusted, for example singular values close to the threshold (then the status is `failed`), and `reliable` if there are none |
| `count` | `sequence`: free constants after adding the blocks one by one (`free_after`); `leave_one_out`: free constants without each block (`free_without`), `redundant` if the block is implied by the others |
| `inputs` | basis integrals whose known values were used |
| `input_residual`, `input_conditioning` | consistency of the inputs if there are more than constants, and conditioning of the linear system that fixes the constants; null if not available |
| `checks` | {master: digits of agreement} of the held-out values |
| `redundancy` | what could have revealed a wrong assumption: `redundant_blocks` (each of them, taken alone, is implied by the others), `extra_inputs`, `checks` (their number) |
| `verify` | second pass; section 4. Missing for a single pass |
| `digits_per_master` | agreement of the two passes, in the order of `masters` |
| `zero_masters` | basis integrals that vanish in both passes within 10^(−dps/2) of the largest one; their digits are counted relative to the largest one |
| `values` or `rejected_values` | {master: value} from the most precise pass, `"(re + imj)"` |
| `normalisation` | the declared factors: {"all lines": ..., line name: ...} |
| `selection` | labels of the condition blocks used, if a selection was made |
| `reference` | only with `analyse --reference`: `residuals` (per block, `digits` = −log10 of the largest \|row · v\| / (\|row\| \|v\|) on the reference vector v), `digits_per_master`, `digits_min`. It does not influence the status |
| `seconds` | elapsed time (`run` only) |

## 3. One point

| key | content |
|---|---|
| `index`, `line`, `t` | position in the specification, name of the line, the point as written there |
| `classes` | exponent classes f + a·ε of the loop matrix: `a`, `f`, `mult` (dimension), `logs` (highest power of the logarithm; `yes` if it is not determined, option `local`) |
| `conditions` | {name: number of independent conditions} |
| `matrix_pole_order`, `regular` | order of the pole of the matrix A of the equation at the point (at infinity in 1/t), and the result of the exact test for a regular singular point: `true`, or `null` if the test reached its time limit (then there is a note). `false` occurs only at points without conditions; a condition at an irregular point stops the run. Absent if `check_regular` is false |
| `poles` | {name: `order` (highest pole order found in the class a = 0, f = 0), `sv_log10` (singular values from which the order was decided)} for conditions without pole |
| `excluded_fractional` | classes with a = 0, f ≠ 0 that the exponent condition removed |
| `normalised_masters` | indices of the basis integrals with a declared factor on this line |
| `path` | the route, see below |
| `errors` | estimates and checks of the numerical errors, see below |
| `exact` | number of conditions known before the numerical work from the exact local structure of the equation; null: not decided. A computed rank that differs is reported under `notes` |
| `trace_error` | the same as `traces` in `errors` |
| `notes`, `seconds` | remarks, time |

`errors` holds numbers found within a single pass:

| key | content | detects |
|---|---|---|
| `transport` | estimated error of the transport matrix from the base point to the approach point, relative to the largest entry of the row | truncation and rounding |
| `local series` | estimated relative error of the condition rows at the approach point; it replaces the entries below where the option `local` was used | truncation and rounding |
| `loop` | estimated relative error of the loop matrix after balancing, at least 10^(−dps) | the same |
| `eigenvalues` | largest difference between the mean eigenvalue of a class and exp(2πi(f + aε)) | errors of the loop matrix, wrong exponents |
| `projectors` | largest entry of Σ Π_c − 1 | lost digits in the projectors, missed eigenvalues |
| `traces` | deviation of the traces of the projectors from integers | the same |
| `determinant` | larger of \|det T · exp(−∫ tr A) − 1\| for the transport matrix and the loop matrix; the integral is known in closed form | errors of single steps, a wrong path |

None of these numbers is a bound. `transport` and `loop` add the truncation and rounding errors
of all Taylor steps to first order with random signs. They assume that the last computed terms
of a series are representative of the rest and that the errors are independent. The other four are
residuals of exact identities. A large value proves an error. A small value does not exclude one:
the determinant, for example, does not see errors that leave it unchanged. The digits of the values
are therefore still taken from the comparison of the two passes.

`path` records the choice of the sheet:

| key | content |
|---|---|
| `side`, `side_reason` | side requested, and the reason stated in the specification or by the planner (`"not stated"` otherwise) |
| `target` | the point, [re, im] or "inf" |
| `adjacent` | no real singular point lies on the way, so no side was chosen |
| `passed` | the real singular points passed, in the order of the path: `t`, `side` actually taken (+1 above, −1 below, null if the path winds around it), `radius` of the detour |
| `windings` | for explicit paths: turns around any other singular point |
| `half_plane` | sign of Im t of a target that is not real, otherwise 0 |
| `explicit` | the path was given by hand |
| `vertices`, `radius`, `loop` | path from the base point to the approach point, radius and shape of the loop |

## 4. Second pass

`verify` holds `dps`, `rho`, `null_space` and `points` of the second pass, the comparisons
`ranks_agree`, `classes_agree`, `poles_agree`, `null_dim_agree`, and `digits_min`, the smallest
agreement of the values over all basis integrals (null if one of the passes gives no values).

## 5. Files of condition blocks

One file holds the conditions of one pass, for all points or for some of them. The header has the
keys `schema`, `unica_version`, `eps`, `dps`, `rho`, `classes`, `N`, `masters`, `base`, `params`,
`sha256`, `skipped_points` with the meaning given above, and

| key | content |
|---|---|
| `points` | labels `<line>:t=<point>` of all points of the specification, computed or not |
| `real`, `spec`, `notes` | the key `real`; the specification, in which a DE given inline is replaced by its hash; remarks of the loader |
| `selection` | present if blocks were removed |
| `point_records` | the records of section 3 for the points in this file |
| `blocks` | the condition blocks |

A block is the set of linear equations `matrix` · I(0) = 0 from one condition at one point:

| key | content |
|---|---|
| `label`, `condition` | `<line>:t=<point>:<condition>` and the name of the condition |
| `count`, `columns` | number of equations and of basis integrals |
| `matrix` | rows of entries [re, im]. A number `"0x1f3p-140"` is exactly (hexadecimal integer) · 2^(decimal exponent) |
| `meta` | position of the point, pole data |

The numbers carry the bits of the working precision, and reading a file gives back exactly what was
computed. Files can be combined if they come from the same conditions on the same equations,
which is checked with the hashes; ε, known values and checks must agree as well.

In Python:

```python
from unica import load_blocks, merge_blocks, count_constants, residuals, load_reference, analyse

one = merge_blocks([load_blocks("a.pass1.json"), load_blocks("b.pass1.json")])
fin = one.select("*:exponent")            # patterns on the labels; drop=..., where=... are also possible
count_constants(fin)["free"]
residuals(fin, load_reference("values.csv", one.basis integrals))
result = analyse([one, load_blocks("c.pass2.json")])
```
