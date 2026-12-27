"""Every data check the night can record has a name in plain words on the Monitoring page: without
one the page shows its code ("invalid news")."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PIPELINE = ROOT / "src" / "patchpulse" / "pipeline"
_RECORDED = (
    r'check="(\w+)"',  # record_dq(..., check="...")
    r'(?:_warn|_too_late)\(run, "(\w+)"',
    r'^ {16}\("(\w+)", ',  # store_page's table of findings
)


def test_every_recorded_check_has_a_name_on_the_monitoring_page() -> None:
    source = "\n".join(p.read_text(encoding="utf-8") for p in sorted(PIPELINE.glob("*.py")))
    recorded = {name for pattern in _RECORDED for name in re.findall(pattern, source, re.M)}
    page = (ROOT / "web" / "lib" / "monitoring.ts").read_text(encoding="utf-8")
    table = page.split("DATA_CHECKS", 1)[1].split("\n};", 1)[0]
    named = set(re.findall(r"^  (\w+): \{", table, re.M))

    assert {"invalid_news", "schema_drift", "verdicts_skipped"} <= recorded
    assert recorded - named == set()
