# Benchmarks

`python3 bench/run.py` prints this table. Each figure is the best of five runs.
These are measurements from one shared 2-CPU x86-64 Linux container using the
default build with scipy-openblas. Expect different numbers elsewhere.

POORIA Data is **not** generally faster than NumPy or pandas. It is close for
BLAS-backed work and reductions, and several times slower for sorting, CSV
reading, grouping and joins.

| operation | POORIA Data (ms) | NumPy / pandas (ms) |
|---|---:|---:|
| add, 5M float64 | 24.8 | 11.8 |
| sum, 5M float64 | 4.5 | 4.4 |
| matmul 500x500 | 2.5 | 3.3 |
| solve 800x800 | 17.7 | 15.5 |
| sort 1M float64 | 98.9 | 9.1 |
| read CSV, 200k rows | 126.9 | 35.3 |
| groupby sum, 200k rows | 40.9 | 4.1 |
| merge, 200k x 1k | 26.2 | 2.9 |
| sort frame, 200k rows | 51.9 | 26.2 |

A build with `--openmp --march-native` measured no faster on this machine.
