"""The container tests run in groups at the same time (ci.yml, tests/support/split.py): every test
must still run, and one failed group must fail the required check."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from split import SECONDS, parse_group, split

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def jobs() -> dict[str, Any]:
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    jobs: dict[str, Any] = yaml.safe_load(text)["jobs"]
    return jobs


def test_every_file_runs_in_exactly_one_group() -> None:
    files = [*SECONDS, "tests/new/test_never_timed.py", "tests/new/test_another.py"]

    for groups in (1, 2, 4, 7):
        shares = split(reversed(files), groups)
        assert len(shares) == groups
        assert sorted(f for share in shares for f in share) == sorted(files)
        assert shares == split(files, groups)  # the order of collection doesn't matter


def test_the_groups_take_about_as_long_as_each_other() -> None:
    times = [sum(SECONDS[f] for f in share) for share in split(SECONDS, 4)]

    assert max(times) <= 1.15 * sum(times) / 4


def test_the_timed_files_exist() -> None:
    assert [f for f in SECONDS if not (ROOT / f).is_file()] == []


@pytest.mark.parametrize("value", ["0/4", "5/4", "4", "a/4", "1/", ""])
def test_a_group_that_doesnt_exist_is_refused(value: str) -> None:
    with pytest.raises(ValueError, match="expected a group"):
        parse_group(value)


def test_ci_runs_every_group(jobs: dict[str, Any]) -> None:
    job = jobs["integration-group"]
    command = next(s["run"] for s in job["steps"] if "pytest" in s.get("run", ""))
    groups = job["strategy"]["matrix"]["group"]

    assert groups == list(range(1, len(groups) + 1))
    assert "--group ${{ matrix.group }}/${{ strategy.job-total }}" in command
    assert '-m "integration or qdrant"' in command
    assert '-m "not integration and not qdrant"' in str(jobs["checks"]["steps"])


def test_the_required_check_needs_every_group(jobs: dict[str, Any]) -> None:
    """GitHub counts a skipped required check as passed, so this job always runs and looks."""
    required = jobs["integration"]

    assert required["needs"] == "integration-group"
    assert required["if"] == "always()"
    assert required["steps"][0]["env"] == {"RESULT": "${{ needs.integration-group.result }}"}
    assert required["steps"][0]["run"] == 'test "$RESULT" = success'
