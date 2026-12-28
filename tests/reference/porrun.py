"""Run many POORIA expressions in one program and read back exact values."""
import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("POR_DATA", ROOT / "bin" / "por-data"))


def lit(v):
    """A POORIA literal for a Python/NumPy value."""
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(lit(x) for x in v) + "]"
    if v is None:
        return "nil"
    if isinstance(v, (bool, np.bool_)):
        return "true" if v else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, str):
        return json.dumps(v)
    if math.isnan(v):
        return "(0.0 / 0.0)"
    if math.isinf(v):
        return "(1.0 / 0.0)" if v > 0 else "(-1.0 / 0.0)"
    text = repr(float(v))
    if "e" in text and "." not in text:
        text = text.replace("e", ".0e")
    return text


def arr(a):
    """NDArray literal preserving dtype and shape."""
    a = np.asarray(a)
    name = {"float64": "f64", "float32": "f32", "int64": "i64", "bool": "bool"}[a.dtype.name]
    if a.size == 0:
        return f'ND.full_as({lit(list(a.shape))}, 0.0, "{name}")'
    return f'ND.array_as({lit(a)}, "{name}")'


class Program:
    def __init__(self, uses=("ND", "Linalg", "Random", "JSON")):
        self.lines = [f"use {u}." for u in uses]
        self.n = 0

    def stmt(self, line):
        self.lines.append(line)

    def value(self, expr):
        """Queue a JSON-serialisable expression; returns its result index."""
        self.lines.append(f"print(JSON.stringify({expr})).")
        self.n += 1
        return self.n - 1

    def array(self, expr):
        self.stmt(f"let r{self.n} as NDArray be {expr}.")
        return self.value(f"[ND.dtype(r{self.n}), ND.shape(r{self.n}), ND.to_list(r{self.n})]")

    def run(self, cwd=None, env=None):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(cwd or tmp) / "case.pooria"
            path.write_text("\n".join(self.lines) + "\n")
            proc = subprocess.run([str(BIN), "run", str(path)], capture_output=True, text=True,
                                  cwd=cwd or tmp, env={**os.environ, **(env or {})}, timeout=600)
        if proc.returncode != 0:
            raise AssertionError(f"por-data failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}")
        out = proc.stdout.strip().split("\n") if proc.stdout.strip() else []
        assert len(out) == self.n, f"expected {self.n} results, got {len(out)}"
        return [parse(line) for line in out]


def parse(text):
    text = re.sub(r"(?<![\w\"])-?nan(?![\w\"])", "NaN", text)
    text = re.sub(r"(?<![\w\"])inf(?![\w\"])", "Infinity", text)
    return json.loads(text)


def as_array(result):
    dtype, shape, values = result
    np_dtype = {"f64": np.float64, "f32": np.float32, "i64": np.int64, "bool": bool}[dtype]
    return np.array(values, dtype=np_dtype).reshape(shape)


def check(result, expected, rtol=0.0, atol=0.0, dtype=True, name=""):
    got = as_array(result)
    expected = np.asarray(expected)
    assert got.shape == expected.shape, f"{name}: shape {got.shape} != {expected.shape}"
    if dtype:
        assert got.dtype == expected.dtype, f"{name}: dtype {got.dtype} != {expected.dtype}"
    if expected.dtype.kind in "ib":
        assert np.array_equal(got, expected), f"{name}: {got} != {expected}"
    else:
        ok = np.isclose(got, expected, rtol=rtol, atol=atol, equal_nan=True) | (got == expected)
        assert ok.all(), f"{name}: max error {np.nanmax(np.abs(got - expected))}\n{got}\n{expected}"
