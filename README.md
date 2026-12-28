# POORIA Data

Data science for [POORIA](https://github.com/xpoorib/pooria-language): typed
N-dimensional arrays, linear algebra, random numbers, data frames, time series,
integration, optimisation and charts, with PooriaDB, POORIA AI and POORIA
Graphics built in.

POORIA has no plug-in interface for native code, so this repository builds its
own runtime, `bin/por-data`: the pinned POORIA toolchain plus these natives and
modules. It runs ordinary POORIA programs too.

## Build

Needs Linux, `git`, `make`, a C11 compiler, Python 3.10+ and BLAS/LAPACK.

```sh
sudo apt install liblapack-dev libblas-dev   # or: pip install scipy-openblas32
python3 tools/build.py
bin/por-data run examples/scientific.pooria
```

Dependencies are cloned at the commits pinned in `tools/deps.json`.

| option | effect |
|---|---|
| `--blas auto\|system\|openblas\|scipy-openblas` | choose BLAS/LAPACK |
| `--openmp` | parallel elementwise kernels (optional) |
| `--march-native` | compile for this CPU's SIMD instructions (optional, not portable) |
| `--asan` | AddressSanitizer and UBSan build |

With `scipy-openblas`, the binary loads the library from the Python
installation used to build it.

## A short example

```
use Frame.
use ND.

let sales as DataFrame be Frame.parse_csv("region,units\nNorth,12\nSouth,5\nNorth,\n").
let totals as DataFrame be Frame.groupby(sales, ["region"], ["units"], ["sum"]).
print(totals.h).
print(ND.mean(Frame.values(totals, "units_sum"))).
```

POORIA has no operator overloading or methods, so operations are module
functions: `ND.add(a, b)`, `Linalg.matmul(a, b)`. Print an array or frame with
its `.h` field.

## Modules

| module | contents |
|---|---|
| `ND` | typed arrays (`f64`, `f32`, `i64`, `bool`), slicing, broadcasting, reductions, sorting, quantiles |
| `Linalg` | products, solve, inverse, determinant, Cholesky, QR, SVD, eigen, least squares |
| `Random` | seeded PCG64 generator and distributions |
| `Frame` | data frames, CSV/JSON, missing values, filter, sort, group, join |
| `Series` | time parsing, shift, differences, rolling windows, resampling |
| `Stats` | summaries, covariance, correlation, line fit |
| `Integrate` | trapezoid, Simpson, adaptive quadrature, RK4 |
| `Optimize` | bisection, golden section, Nelder-Mead |
| `Plot` | line, scatter, bar and histogram PNGs |
| `DataDB` | frames to and from PooriaDB (`Database` is also included) |
| `Vectors` | POORIA AI embeddings as arrays, cosine similarity |

See the [guide](docs/guide.md) for behaviour and limitations, the
[API reference](docs/api.md), [benchmarks](docs/benchmarks.md) and `examples/`.

## Test

```sh
pip install -r requirements-dev.txt
python3 tools/build.py
python3 -m pytest tests/reference -W ignore::RuntimeWarning
bin/por-data test tests/por
```

`tests/reference` compares results with NumPy, pandas, SciPy and SQLite.
