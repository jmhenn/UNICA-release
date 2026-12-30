# UNICA

UNICA computes boundary constants for the differential equations (DEs) of Feynman integrals.

Input: the DE of a family of basis integrals, the singular points with the conditions that hold
there, and at least one known integral. Output: all basis integrals at one kinematic point z0, for
a fixed rational value of ε, and from it the values at other points.

Near a singular point the general solution of the DE contains terms that the Feynman integrals do
not have. Their absence gives linear equations for the boundary constants. The program collects
these equations from several singular points on lines z(x) = z0 + x v, counts the constants that
remain free, and fixes them with the known integrals.

## Installation

Python 3.10 or later. The dependencies are python-flint, mpmath, sympy, numpy and scipy.

```bash
git clone https://github.com/jmhenn/UNICA-release.git
cd UNICA-release
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[test]"
.venv/bin/python -m pytest -q
```

## A first run

The example is the one-loop box with internal mass and massless legs. It has 6 basis integrals
and is described in [examples/box](examples/box/README.md).

```bash
.venv/bin/python -m unica run examples/box/spec.json -o result.json
.venv/bin/python -m unica eval examples/box/eval.json -o values.json
```

The first command takes a few seconds. It imposes conditions at four points and leaves one free
constant, which the tadpole integral fixes. In `result.json` look first at

- `status` and `status_reasons`;
- `null_space`: number of free constants (`null_dim`);
- `count`: free constants after each block of conditions and without each block;
- `checks`: digits of agreement with known values that were not used;
- `values`: the basis integrals at z0.

The second command evaluates the integrals at two other points, one of them above threshold.

## Commands

| command | purpose |
|---|---|
| `python -m unica run spec.json` | conditions, free constants, values, second pass |
| `python -m unica scout spec.json` | how many constants the lines leave free and which points give conditions, in double precision |
| `python -m unica plan plan.json` | proposes lines, sides and a specification; `--survey` lists the exponents at all singular points |
| `python -m unica eval eval.json` | values at other points |
| `python -m unica build` | computes the conditions of selected points and stores them |
| `python -m unica analyse` | combines stored conditions and solves |

`status` is `verified`, `unverified`, `incomplete` or `failed`. `verified` means that two passes
with different precision and different matching points agree, that all constants are fixed, and that
all supplied checks hold. It measures the numerical error only: a wrong condition or a wrong input
can still give this status.

## The conditions

D = 4 − 2ε with ε < 0. The solution near a singular point x_k is a sum of terms
(x − x_k)^(b + aε) log^p(x − x_k).

- `exponent`, the exponent condition: at a finite real singular point, on the physical sheet, the
  integrals have no term with a > 0. Their terms with a = 0 have no logarithm and no fractional
  power. Terms with a < 0 are allowed; they describe thresholds and infrared singularities.
- `analyticity`, the analyticity condition: the integrals are analytic at x_k. It applies in the
  interior of the Euclidean region and where the Landau equations have no solution.

Square roots in the normalization of the basis integrals that vanish at the point have to be
declared (`normalisation` in the specification).

The Euclidean region is the set of real points where the second Symanzik polynomial F is positive
for all positive Feynman parameters. If z0 lies in it, the default paths give the physical sheet.
The program tests z0 if F or the propagators are given (`"F"` or `"family"`), and prints a warning
otherwise.

## Limitations

- ε is a fixed number, and it must be generic: use −1/1000, or p/q with a prime q above 64
  (key `eps` in [docs/input_format.md](docs/input_format.md)).
- The error estimate is the agreement of two passes, not a rigorous bound.
- Whether the conditions fix all constants is seen from the number of free constants.
- The entries of the DE must be rational functions.

## Documentation

- [docs/input_format.md](docs/input_format.md): input files
- [docs/result_format.md](docs/result_format.md): result files and stored conditions

## License and citation

MIT License, see [LICENSE](LICENSE). Please cite the paper named in `CITATION.cff`.
