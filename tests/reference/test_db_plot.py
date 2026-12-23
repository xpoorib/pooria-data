"""PooriaDB round trips (SQLite as the reference) and chart smoke tests."""
import json
import sqlite3
import struct

import pytest

from porrun import Program, lit

ROWS = [(1, "a", 1.5, True), (2, "b", None, False), (3, None, -2.25, None), (4, "a", 4.0, True)]
CSV = "id,name,score,ok\n1,a,1.5,true\n2,b,,false\n3,,-2.25,\n4,a,4.0,true\n"


def test_db_round_trip(tmp_path):
    ref = sqlite3.connect(":memory:")
    ref.execute("CREATE TABLE t (id INT, name TEXT, score REAL, ok BOOL)")
    ref.executemany("INSERT INTO t VALUES (?,?,?,?)", ROWS)
    queries = ["SELECT id, name, score FROM t ORDER BY id",
               "SELECT id, score FROM t WHERE score > 0 ORDER BY id",
               "SELECT name FROM t WHERE id >= 3 ORDER BY id"]
    p = Program(("Frame", "Database", "DataDB", "JSON"))
    p.stmt(f"let h be Database.open({lit(str(tmp_path / 'a.pdb'))}).")
    p.value(f'DataDB.create_table(h, "t", Frame.parse_csv({lit(CSV)}))')
    for q in queries:
        p.value(f"Frame.to_json(DataDB.query(h, {lit(q)}, []))")
    p.stmt("Database.close(h).")
    out = p.run()
    assert out[0] == 4
    for text, q in zip(out[1:], queries):
        cursor = ref.execute(q)
        names = [d[0] for d in cursor.description]
        assert json.loads(text) == [dict(zip(names, row)) for row in cursor], q


def test_db_write_is_atomic(tmp_path):
    p = Program(("Frame", "Database", "DataDB", "JSON"))
    p.stmt(f"let h be Database.open({lit(str(tmp_path / 'b.pdb'))}).")
    p.stmt('Database.execute(h, "CREATE TABLE t (id INT PRIMARY KEY)", []).')
    p.stmt('attempt\n  print(DataDB.append(h, "t", Frame.parse_csv("id\\n1\\n2\\n1\\n"))).\n'
           "rescue e as Error\nend")
    p.value('Database.query(h, "SELECT COUNT(*) FROM t", [])')
    assert p.run() == [[[0]]]


def png_size(path):
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", data[16:24])


def test_charts(tmp_path):
    p = Program(("ND", "Plot"))
    p.stmt("let x as NDArray be ND.array([1.0, 2.0, 3.0, 4.0]).")
    p.stmt("let y as NDArray be ND.array([2.0, 0.0 / 0.0, -1.0, 5.0]).")
    for name in ("line", "scatter"):
        p.stmt(f'Plot.{name}(x, y, "t", {lit(str(tmp_path / name) + ".png")}).')
    p.stmt(f'Plot.bar(["a", "b", "c", "d"], y, "t", {lit(str(tmp_path / "bar.png"))}).')
    p.stmt(f'Plot.histogram(y, 9, "t", {lit(str(tmp_path / "histogram.png"))}).')
    p.run()
    for name in ("line", "scatter", "bar", "histogram"):
        assert png_size(tmp_path / f"{name}.png") == (800, 480)


@pytest.mark.parametrize("call,message", [
    ('Plot.line(ND.array([1.0]), ND.array([1.0, 2.0]), "t", "x.png")', "same length"),
    ('Plot.line(ND.array([0.0 / 0.0]), ND.array([1.0]), "t", "x.png")', "no finite"),
    ('Plot.line(ND.array([1.0]), ND.array([1.0 / 0.0]), "t", "x.png")', "infinite"),
])
def test_chart_errors(call, message):
    p = Program(("ND", "Plot"))
    p.stmt(call + ".")
    with pytest.raises(AssertionError, match=message):
        p.run()
