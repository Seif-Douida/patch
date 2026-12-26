"""Splits the container tests into groups that run at the same time in CI (`pytest --group 1/4`).

A file is never split, so fixtures shared by a module are built once. The longest file goes first,
each to the group with the least work so far. Every group works out the same split from the same
list of files, so each file runs in exactly one of them, a new file included.
"""

from __future__ import annotations

from collections.abc import Iterable

# Seconds on GitHub's runner, 26 December 2026. A stale number costs balance, never a test.
SECONDS = {
    "tests/pipeline/test_runner.py": 214,
    "tests/dbt/test_dbt_aspects.py": 97,
    "tests/dbt/test_dbt_review_index.py": 86,
    "tests/models/test_retrain.py": 81,
    "tests/pipeline/test_effects.py": 52,
    "tests/dbt/test_dbt_build.py": 51,
    "tests/retrieval/test_sync.py": 43,
    "tests/causal/test_store.py": 27,
    "tests/agent/test_agent_cli.py": 25,
    "tests/agent/test_bundle_build.py": 24,
    "tests/dbt/test_dbt_comparison.py": 23,
    "tests/pipeline/test_monitor.py": 23,
    "tests/dbt/test_dbt_playtime.py": 18,
    "tests/ingest/test_load.py": 16,
    "tests/db/test_migrations.py": 14,
    "tests/models/test_snapshot.py": 11,
    "tests/pipeline/test_spotcheck.py": 11,
}
OTHER_FILE = 5


def parse_group(value: str) -> tuple[int, int]:
    """`2/4` as (2, 4)."""
    number, _, total = value.partition("/")
    if not (number.isdecimal() and total.isdecimal() and 1 <= int(number) <= int(total)):
        raise ValueError(f"expected a group such as 2/4, got {value!r}")
    return int(number), int(total)


def split(files: Iterable[str], groups: int) -> list[set[str]]:
    """The files of each group, by path relative to the repository (with forward slashes)."""
    shares: list[set[str]] = [set() for _ in range(groups)]
    work = [0] * groups
    for file in sorted(set(files), key=lambda f: (-SECONDS.get(f, OTHER_FILE), f)):
        lightest = work.index(min(work))
        shares[lightest].add(file)
        work[lightest] += SECONDS.get(file, OTHER_FILE)
    return shares
