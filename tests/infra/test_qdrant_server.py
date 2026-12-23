"""The Qdrant on the VM (deploy/qdrant/): what stays closed from outside, and its version."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "deploy" / "qdrant"
SITE = (SERVER / "site.caddy").read_text(encoding="utf-8")


def service(path: Path) -> dict[str, Any]:
    found: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))["services"]["qdrant"]
    return found


def closed(path: str) -> bool:
    (pattern,) = re.findall(r"^\s*@closed path_regexp (\S+)$", SITE, re.MULTILINE)
    return re.search(pattern, path) is not None


@pytest.mark.parametrize(
    "path",
    [
        "/dashboard",
        "/metrics",
        "/cluster",
        "/snapshots",
        "/snapshots/full.snapshot",
        "/collections/reviews_v1/snapshots",
        # A `*` in a plain Caddy path stops at the next slash: this one got through (23 Dec).
        "/collections/reviews_v1/snapshots/upload",
        "/collections/reviews_v1/snapshots/recover",
        "/collections/reviews_v1/shards/0/snapshots",
        "/collections/reviews_v1/cluster",
    ],
)
def test_snapshots_and_the_servers_own_calls_are_closed(path: str) -> None:
    assert closed(path)


@pytest.mark.parametrize(
    "path",
    [
        "/collections",
        "/collections/aliases",
        "/collections/reviews_v1",
        "/collections/reviews_v1/exists",
        "/collections/reviews_v1/facet",
        "/collections/reviews_v1/points",
        "/collections/reviews_v1/points/batch",
        "/collections/reviews_v1/points/query",
        "/collections/reviews_v1/points/scroll",
        "/collections/ask_limits/points",
        "/telemetry",
    ],
)
def test_what_the_night_the_laptop_and_ask_call_is_open(path: str) -> None:
    assert not closed(path)


def test_the_server_publishes_no_port_and_has_a_memory_limit() -> None:
    qdrant = service(SERVER / "compose.yaml")

    assert "ports" not in qdrant  # only the VM's Caddy reaches it
    assert qdrant["mem_limit"] == "4g"  # its share of the VM


def test_the_tests_run_the_servers_version() -> None:
    def version(image: str) -> str:
        return image.split(":v")[1].removesuffix("-unprivileged")

    server = version(service(SERVER / "compose.yaml")["image"])
    ci = [
        yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"))["env"]
        for name in ("ci.yml", "eval-gate.yml")
    ]

    assert version(service(ROOT / "compose.yaml")["image"]) == server
    assert [version(env["QDRANT_IMAGE"]) for env in ci] == [server, server]
