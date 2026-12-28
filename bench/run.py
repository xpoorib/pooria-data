#!/usr/bin/env python3
"""Time POORIA Data and NumPy/pandas on the same inputs, on this machine.

Each figure is the best of --repeat runs of the operation alone (start-up and
data generation excluded). Results depend on the CPU and the BLAS library;
they are measurements, not a ranking.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def cases(tmp):
    rng = np.random.default_rng(1)
    n = 200_000
    frame = pd.DataFrame({"k": rng.integers(0, 1000, n), "x": rng.random(n)})
    csv = tmp / "data.csv"
    frame.to_csv(csv, index=False)
    right = pd.DataFrame({"k": np.arange(1000), "w": rng.random(1000)})
    text = csv.read_text()
    a = rng.random(5_000_000)
    m = rng.random((500, 500))
    s = rng.random((800, 800)) + 800 * np.eye(800)
    v = rng.random(800)
    u = rng.random(1_000_000)

    setup = f'''use ND.
use Linalg.
use Random.
use Frame.
use Files.
use Time.
let rng as Rng be Random.seed(1).
let a as NDArray be Random.uniform(rng, 0.0, 1.0, [5000000]).
let u as NDArray be Random.uniform(rng, 0.0, 1.0, [1000000]).
let m as NDArray be Random.uniform(rng, 0.0, 1.0, [500, 500]).
let s as NDArray be ND.add(Random.uniform(rng, 0.0, 1.0, [800, 800]), ND.mul_scalar(ND.eye(800), 800.0)).
let v as NDArray be Random.uniform(rng, 0.0, 1.0, [800]).
let text be Files.read({json.dumps(str(csv))}).
let df as DataFrame be Frame.parse_csv(text).
let right as DataFrame be Frame.make(["k", "w"], [ND.arange(0, 1000).h, Random.uniform(rng, 0.0, 1.0, [1000]).h]).
'''
    return setup, [
        ("add, 5M float64", "ND.add(a, a).h", lambda: a + a),
        ("sum, 5M float64", "ND.sum(a)", lambda: a.sum()),
        ("matmul 500x500", "Linalg.matmul(m, m).h", lambda: m @ m),
        ("solve 800x800", "Linalg.solve(s, v).h", lambda: np.linalg.solve(s, v)),
        ("sort 1M float64", "ND.sort(u).h", lambda: np.sort(u)),
        ("read CSV, 200k rows", "Frame.parse_csv(text).h",
         lambda: pd.read_csv(__import__("io").StringIO(text))),
        ("groupby sum, 200k rows", 'Frame.groupby(df, ["k"], ["x"], ["sum"]).h',
         lambda: frame.groupby("k")["x"].sum()),
        ("merge, 200k x 1k", 'Frame.merge(df, right, ["k"], "inner").h',
         lambda: frame.merge(right, on="k")),
        ("sort frame, 200k rows", 'Frame.sort_by(df, "x").h',
         lambda: frame.sort_values("x", kind="stable")),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", default=str(ROOT / "bin" / "por-data"))
    ap.add_argument("--repeat", type=int, default=5)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        setup, items = cases(Path(tmp))
        program = setup
        for i, (_, expr, _) in enumerate(items):
            program += f'''let best{i} as Num be 1000000000.0.
for r{i} from 1 to {args.repeat} do
  let t{i} as Num be Time.clock().
  let out{i} be {expr}.
  let d{i} as Num be Time.clock() - t{i}.
  if d{i} < best{i} then
    set best{i} to d{i}.
  end
end
print(best{i}).
'''
        path = Path(tmp) / "bench.pooria"
        path.write_text(program)
        proc = subprocess.run([args.binary, "run", str(path)], capture_output=True, text=True)
        if proc.returncode:
            sys.exit(proc.stderr)
        ours = [float(x) for x in proc.stdout.split()]
        print(f"machine: {platform.machine()}, {os.cpu_count()} CPUs, {platform.system()}; "
              f"numpy {np.__version__}, pandas {pd.__version__}\n")
        print("| operation | POORIA Data (ms) | NumPy / pandas (ms) |\n|---|---:|---:|")
        for (name, _, ref), mine in zip(items, ours):
            times = []
            for _ in range(args.repeat):
                t = time.perf_counter()
                ref()
                times.append(time.perf_counter() - t)
            print(f"| {name} | {mine * 1000:.1f} | {min(times) * 1000:.1f} |")


if __name__ == "__main__":
    main()
