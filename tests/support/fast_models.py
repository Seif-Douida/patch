"""config/models.yaml with limits no test can reach, so that nothing waits for a real minute."""

from __future__ import annotations

import re
from pathlib import Path

MODELS_FILE = Path(__file__).resolve().parents[2] / "config" / "models.yaml"
_PER_MINUTE = re.compile(r"^( +(?:rpm|tpm|similar_per_minute): )\d+$", re.MULTILINE)


def models_without_waiting() -> str:
    return _PER_MINUTE.sub(r"\g<1>90000000", MODELS_FILE.read_text("utf-8"))
