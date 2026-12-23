"""Differential tests: POORIA DataFrames against pandas on randomised data."""
import io
import json

import numpy as np
import pandas as pd
import pytest

from porrun import Program, check, lit

USES = ("ND", "Frame", "Series", "JSON")


def sample(seed, n=60, missing=0.15):
    rng = np.random.default_rng(seed)

    def holes(values):
        s = pd.Series(values, dtype=object)
        s[rng.random(n) < missing] = None
        return s

    start = pd.Timestamp("2023-11-20")
    stamps = start + pd.to_timedelta(np.sort(rng.integers(0, 200 * 24 * 60, n)), unit="min")
    return pd.DataFrame({
        "g": holes(rng.choice(["a", "b", "c", "d, e", 'q"uote'], n)),
        "k": pd.Series(rng.integers(0, 4, n)),
        "x": pd.to_numeric(holes(np.round(rng.normal(0, 100, n), 6))),
        "i": holes(rng.integers(-50, 50, n)).astype("Int64"),
        "t": stamps.strftime("%Y-%m-%dT%H:%M:%S"),
    })


def csv_of(df):
    return df.to_csv(index=False)


def load(prog, name, df):
    prog.stmt(f"let {name} as DataFrame be Frame.parse_csv({lit(csv_of(df))}).")


def run_frames(prog, exprs):
    for e in exprs:
        prog.value(f"Frame.to_json({e})")
    return [pd.DataFrame(json.loads(text), dtype=object) for text in prog.run()]


def same(got, expected, name="", rtol=1e-10, atol=1e-9):
    expected = expected.reset_index(drop=True)
    assert len(got) == len(expected), f"{name}: {len(got)} rows != {len(expected)}\n{got}\n{expected}"
    if len(expected) == 0:
        return
    assert list(got.columns) == list(expected.columns), f"{name}: {list(got.columns)}"
    for col in expected.columns:
        for row, (a, b) in enumerate(zip(got[col], expected[col])):
            where = f"{name}[{row}, {col}]: {a!r} != {b!r}"
            if pd.isna(b):
                assert a is None, where
                continue
            assert a is not None, where
            if isinstance(b, pd.Timestamp):
                assert pd.Timestamp(a) == b, where
            elif isinstance(b, (str, bool, np.bool_)):
                assert a == b, where
            else:
                assert np.isclose(float(a), float(b), rtol=rtol, atol=atol), where


SEEDS = [0, 1, 2]


@pytest.mark.parametrize("seed", SEEDS)
def test_csv_json_roundtrip(seed):
    df = sample(seed)
    p = Program(USES)
    load(p, "df", df)
    p.stmt(f"let j as DataFrame be Frame.parse_json({lit(df.to_json(orient='records'))}).")
    p.stmt("let back as DataFrame be Frame.parse_csv(Frame.to_csv(df)).")
    got = run_frames(p, ["df", "j", "back"])
    expected = df.assign(t=pd.to_datetime(df["t"]))
    for g, name in zip(got, ["csv", "json", "roundtrip"]):
        same(g, expected, name)


@pytest.mark.parametrize("seed", SEEDS)
def test_sort_filter(seed):
    df = sample(seed)
    p = Program(USES)
    load(p, "df", df)
    exprs, expected = [], []
    for keys, asc in [(["x"], [True]), (["x"], [False]), (["g", "i"], [True, False]),
                      (["k", "g", "x"], [False, True, True])]:
        exprs.append(f"Frame.sort(df, {lit(keys)}, {lit(asc)})")
        expected.append(df.sort_values(keys, ascending=asc, kind="stable", na_position="last"))
    x = df["x"]
    for op, mask in [("gt", x > 0), ("le", x <= 0)]:
        exprs.append(f'Frame.where(df, "x", "{op}", 0.0)')
        expected.append(df[mask])
    exprs.append('Frame.where(df, "g", "eq", "a")')
    expected.append(df[df["g"] == "a"])
    exprs.append('Frame.where(df, "g", "isin", ["a", "b"])')
    expected.append(df[df["g"].isin(["a", "b"])])
    exprs.append('Frame.where(df, "g", "contains", ", ")')
    expected.append(df[df["g"].str.contains(", ", regex=False, na=False).astype(bool)])
    exprs.append('Frame.filter(df, ND.logical_and(Frame.compare(df, "x", "gt", 0.0), Frame.compare(df, "k", "lt", 2)))')
    expected.append(df[(x > 0) & (df["k"] < 2)])
    for got, exp, e in zip(run_frames(p, exprs), expected, exprs):
        same(got, exp.assign(t=pd.to_datetime(exp["t"])), e)


@pytest.mark.parametrize("seed", SEEDS)
def test_missing(seed):
    df = sample(seed, missing=0.3)
    df["t"] = pd.to_datetime(df["t"])
    p = Program(USES)
    load(p, "df", df.assign(t=df["t"].dt.strftime("%Y-%m-%dT%H:%M:%S")))
    exprs = ["Frame.dropna(df, [])", 'Frame.dropna(df, ["x"])', 'Frame.ffill(df, "x")',
             'Frame.bfill(df, "g")', 'Frame.fillna(df, "x", -1.5)', 'Frame.fillna(df, "g", "none")',
             'Frame.fillna(df, "i", 0)', 'Series.shift(df, "x", 2, "s")', 'Series.shift(df, "g", -3, "s")']
    expected = [df.dropna(), df.dropna(subset=["x"]), df.assign(x=df.x.ffill()),
                df.assign(g=df.g.bfill()), df.assign(x=df.x.fillna(-1.5)),
                df.assign(g=df.g.fillna("none")), df.assign(i=df.i.fillna(0)),
                df.assign(s=df.x.shift(2)), df.assign(s=df.g.shift(-3))]
    for got, exp, e in zip(run_frames(p, exprs), expected, exprs):
        same(got, exp, e)


@pytest.mark.parametrize("seed", SEEDS)
def test_groupby(seed):
    df = sample(seed, missing=0.25)
    aggs = ["sum", "mean", "count", "size", "min", "max", "std", "var", "median", "first", "last", "nunique"]
    p = Program(USES)
    load(p, "df", df)
    exprs, expected = [], []
    for keys in (["g"], ["k", "g"]):
        for col in ("x", "i"):
            exprs.append(f"Frame.groupby(df, {lit(keys)}, {lit([col] * len(aggs))}, {lit(aggs)})")
            values = df.assign(**{col: df[col].astype("float64")})
            grouped = values.groupby(keys)[col].agg(aggs)
            grouped.columns = [f"{col}_{a}" for a in aggs]
            expected.append(grouped.reset_index())
    for got, exp, e in zip(run_frames(p, exprs), expected, exprs):
        same(got, exp, e)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("how", ["inner", "left", "right", "outer"])
def test_merge(seed, how):
    rng = np.random.default_rng(100 + seed)

    def side(n, value):
        return pd.DataFrame({"a": rng.integers(0, 6, n), "b": rng.choice(list("xyz"), n),
                             value: np.round(rng.random(n), 5), "v": rng.integers(0, 9, n)})

    left, right = side(25, "l"), side(18, "r")
    p = Program(USES)
    load(p, "l", left)
    load(p, "r", right)
    exprs, expected = [], []
    for on in (["a"], ["a", "b"]):
        exprs.append(f'Frame.merge(l, r, {lit(on)}, "{how}")')
        expected.append(left.merge(right, on=on, how=how))
    for got, exp, e in zip(run_frames(p, exprs), expected, exprs):
        same(got, exp, e)


def test_merge_missing_keys_never_match():
    p = Program(USES)
    p.stmt('let l as DataFrame be Frame.make(["k", "a"], [["x", nil], [1, 2]]).')
    p.stmt('let r as DataFrame be Frame.make(["k", "b"], [[nil, "x"], [3, 4]]).')
    got = run_frames(p, ['Frame.merge(l, r, ["k"], "inner")', 'Frame.merge(l, r, ["k"], "outer")'])
    same(got[0], pd.DataFrame({"k": ["x"], "a": [1], "b": [4]}))
    assert len(got[1]) == 3


RULES = [("15min", "15min"), ("6h", "6h"), ("1d", "1D"), ("3d", "3D"), ("1w", "W-MON"),
         ("1mo", "MS"), ("1y", "YS")]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("rule,pandas_rule", RULES)
def test_resample(seed, rule, pandas_rule):
    df = sample(seed, n=50)
    aggs = ["sum", "mean", "count", "min", "max", "median"]
    p = Program(USES)
    load(p, "df", df)
    got = run_frames(p, [f'Series.resample(df, "t", "{rule}", {lit(["x"] * len(aggs))}, {lit(aggs)})'])[0]
    indexed = df.assign(t=pd.to_datetime(df.t)).set_index("t")
    exp = indexed["x"].resample(pandas_rule, closed="left", label="left").agg(aggs)
    exp.columns = [f"x_{a}" for a in aggs]
    same(got, exp.reset_index(), rule)


@pytest.mark.parametrize("seed", SEEDS)
def test_rolling_diff(seed):
    df = sample(seed, n=80, missing=0.2)
    p = Program(USES)
    load(p, "df", df)
    expected = []
    for window in (1, 3, 10):
        for agg in ["sum", "mean", "min", "max", "std", "var", "median", "count"]:
            for mp in sorted({1, window}):
                p.array(f'Series.rolling_min_periods(df, "x", {window}, "{agg}", {mp})')
                expected.append((f"{agg} {window} {mp}",
                                 getattr(df.x.rolling(window, min_periods=mp), agg)().to_numpy()))
    for periods in (1, 4, -2):
        p.array(f'Series.diff(df, "x", {periods})')
        expected.append(("diff", df.x.diff(periods).to_numpy()))
        p.array(f'Series.pct_change(df, "x", {periods})')
        expected.append(("pct", df.x.pct_change(periods, fill_method=None).to_numpy()))
    for result, (name, exp) in zip(p.run(), expected):
        check(result, exp, rtol=1e-8, atol=1e-7, name=name)


def test_concat_select_values():
    df = sample(5)
    p = Program(USES)
    load(p, "df", df)
    got = run_frames(p, ["Frame.concat([Frame.head(df, 7), Frame.tail(df, 4)])",
                         'Frame.select(Frame.rename(df, "x", "y"), ["y", "k"])',
                         'Frame.drop(Frame.row_range(df, -9, -2), ["g", "t"])'])
    t = df.assign(t=pd.to_datetime(df.t))
    same(got[0], pd.concat([t.head(7), t.tail(4)]))
    same(got[1], df.rename(columns={"x": "y"})[["y", "k"]])
    same(got[2], df.iloc[-9:-2].drop(columns=["g", "t"]))
    p = Program(USES)
    load(p, "df", df)
    p.array('Frame.matrix(df, ["x", "k"])')
    check(p.run()[0], df[["x", "k"]].to_numpy(dtype=float), rtol=1e-15)
