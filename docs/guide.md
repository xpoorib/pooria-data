# Guide

## Memory
- An array is a strided view of a reference-counted buffer. `ND.slice`,
  `ND.transpose` and `ND.reshape` (when the layout allows) do not copy, so
  `ND.assign` or `ND.put` on a view changes the original. Use `ND.copy` to
  detach.
- Frames are immutable. Unchanged columns are shared between frames.
- The POORIA garbage collector releases native memory and counts its size.
- An array holds at most 2^31 elements and 8 dimensions.

## Numbers
- Types are `f64`, `f32`, `i64` and `bool`, with NumPy-like promotion.
- Array data is exact. Upstream `JSON.stringify` prints very large POORIA
  `Int` values as floating point.
- Linear algebra calls BLAS/LAPACK. Signs of eigenvectors and singular vectors
  can differ between libraries.
- `Random` follows NumPy's seeding and PCG64 bit stream.

## Missing values
- In frames a missing value is `nil`. Arrays made from a column use `NaN`.
- CSV treats an empty field, `NA`, `N/A`, `NaN`, `nan`, `null`, `NULL` and
  `None` as missing. Column types are inferred: int, num, bool, time, text.
- Sorting is stable and puts missing values last. Grouping drops rows with a
  missing key. Comparisons with a missing value are false.
- Joins never match missing keys (SQL behaviour; pandas differs).

## Time series
Times are UTC milliseconds; there are no time zones. `Series.resample` bins are
left-closed and labelled by their start, including empty bins. `s`, `min`, `h`
and `d` bins count from midnight of the first observation, weeks start on
Monday, months and years follow the calendar.

## Solvers
Solvers raise an error when they cannot meet the requested tolerance.
Quadrature and optimisation sample the function: they can miss very narrow
features, and `Optimize` finds local minima only.

## PooriaDB
Handles come from `Database.open`. `DataDB` writes are one transaction, so do
not call them inside another. At the pinned PooriaDB commit:

- an explicit `NULL` parameter is rejected for a typed column, so `DataDB`
  omits missing cells (an existing column's `DEFAULT` then applies);
- `AS` column aliases fail with "unknown statement"; `COUNT(*) total` works;
- a result column containing only NULLs is read as `num`.

Time columns are stored as ISO text; convert them back with `Frame.to_time`.

## Charts
`Plot` draws 800x480 PNGs with POORIA Graphics. Labels use a small ASCII font
from this repository because the font in the pinned Graphics commit draws
several characters wrongly (`2` looks like `S`). Other characters show as `?`.

## AI
`Vectors.embed` calls `AI.embeddings`, so it needs a configured provider and
network access. Tests cover the result conversion, not a live provider.

## Parallelism, SIMD and GPU
`--openmp` and `--march-native` are optional and did not speed up the measured
operations on the test machine (see [benchmarks](benchmarks.md)); BLAS may use
several threads by itself. **GPU acceleration is not available**: there is no
published POORIA GPU interface to build on.

## Not included
No labelled index, categorical type, multi-index, pivot tables, sparse arrays,
complex numbers, interactive charts or Windows/macOS builds.
