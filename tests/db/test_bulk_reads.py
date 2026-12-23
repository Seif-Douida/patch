"""Rows are read from SQL in bulk: `.all()`, or `.partitions(n)` where they may be a million.

Looping over a result calls the driver once per row, which took 40 times as long on one core (243
against 6 microseconds a row, 23 Dec 2026). Run 92 spent its whole index stage that way, on 679,185
rows, while the database sat idle."""

import ast
from pathlib import Path

SRC = Path("src/patchpulse")
QUERIES = {"execute", "scalars", "mappings"}
SESSIONS = {"connection", "conn"}


def _is_open_result(node: ast.expr) -> bool:
    """`connection.execute(...)`, with or without `.mappings()` or `.scalars()`, but no `.all()`."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
        return False
    if node.func.attr not in QUERIES:
        return False
    source = node.func.value
    return (isinstance(source, ast.Name) and source.id in SESSIONS) or _is_open_result(source)


def row_by_row(source: str) -> list[int]:
    """The lines that loop over an open result, hand one to a call that will, or keep one in a
    variable that a loop of the same function reads."""
    lines: set[int] = set()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.For | ast.comprehension):
            candidates = [node.iter]
        elif isinstance(node, ast.Call):
            candidates = list(node.args)
        else:
            continue
        lines |= {c.lineno for c in candidates if _is_open_result(c)}
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef):
            continue
        inside = list(ast.walk(function))
        looped = {
            n.iter.id
            for n in inside
            if isinstance(n, ast.For | ast.comprehension) and isinstance(n.iter, ast.Name)
        }
        lines |= {
            n.lineno
            for n in inside
            if isinstance(n, ast.Assign)
            and _is_open_result(n.value)
            and any(isinstance(t, ast.Name) and t.id in looped for t in n.targets)
        }
    return sorted(lines)


def test_no_query_is_read_row_by_row() -> None:
    found = [
        f"{path.as_posix()}:{line}"
        for path in sorted(SRC.rglob("*.py"))
        if "import sqlite3" not in path.read_text(encoding="utf-8")  # local files, no server
        for line in row_by_row(path.read_text(encoding="utf-8"))
    ]
    assert found == []


def test_the_check_sees_loops_and_calls_but_not_bulk_reads() -> None:
    assert row_by_row("for r in connection.execute(q):\n    pass") == [1]
    assert row_by_row("x = {r.a for r in connection.execute(q).mappings()}") == [1]
    assert row_by_row("x = dict(connection.scalars(q))") == [1]
    assert row_by_row("for r in connection.execute(q).all():\n    pass") == []
    assert row_by_row("x = connection.execute(q).one()") == []
    parts = "for part in connection.execute(q).partitions(9):\n    for r in part:\n        pass"
    assert row_by_row(parts) == []
    kept = "def f():\n    rows = connection.execute(q){}\n    return [r for r in rows]"
    assert row_by_row(kept.format("")) == [2]
    assert row_by_row(kept.format(".all()")) == []
