"""`patchpulse-ml testset`: topics v2's test set, on Seif's machine (rules: labeling/gold_v2.py).

    testset draw     Draw the new reviews and write their batches (data/local/testset_v2/). Needs a
                     snapshot with every tracked game's whole history.
    testset ask      Ask Decision 2 about the test reviews and the 6,000 scanned ones (prompt d4).
                     Seif runs it: it sends reviews to Google's free tier. A rerun asks only for
                     what's missing; `--check` sends nothing and prints what's left;
                     `--keep-going` waits when Google is unavailable, then goes on.
    testset pick     Add the scanned reviews with a rare topic, weigh every review and choose
                     Seif's 150 (data/gold/v2/: ids, groups, weights).
    testset import   Check the annotators' labels and store them (data/gold/v2/).
    testset report   Score Decision 2 (reports/aspects/), and compare Seif with Claude if the
                     audit is finished.

October's test set stays in data/gold/: the nightly and the retraining read it until the site moves
to the 15 topics. Everything printed is counts and scores.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from patchpulse.config import LabSettings
from patchpulse.ingest.games import GAMES_FILE, load_games
from patchpulse.labeling.agreement import AgreementReport, agreement
from patchpulse.labeling.audit import SEIF_LABELS_FILE
from patchpulse.labeling.gold import AUDIT_FILE, CLAUDE_LABELS_FILE, SAMPLE_FILE, read_labels
from patchpulse.labeling.gold_v2 import (
    choose_audit,
    draw_test_set,
    group_of,
    pick_from_scan,
    render_test_set,
    weigh,
)
from patchpulse.labeling.taxonomy import format_aspects
from patchpulse.labeling.topics_pilot import DECISION_2, pilot_batches
from patchpulse.labeling.topics_v2 import TOPICS, prompt_d4, teacher_labels
from patchpulse.models.snapshot import Snapshot, load_snapshot, require_whole_history
from patchpulse.models.topics_cli import (
    Job,
    ask_jobs,
    batch_labels,
    stored_answers,
    used_reviews,
    write_batches,
)

LOCAL_DIR = "testset_v2"  # in data/local: its batches hold review text
PARTS = ("gold", "extra", "picked")  # October's reviews, the drawn ones, the scan's
SCAN_FILE = "scan.json"
REASONS_FILE = "reasons.csv"
V2_DIR = "v2"  # in data/gold
DRAW_SEED = 20261225
ANNOTATOR = "claude-opus-5-6"
GUIDELINES = "v5.4"
REPORT = Path("reports") / "aspects" / "topics-v2-test-set.md"


def register(commands: Any) -> None:
    testset = commands.add_parser("testset", help="topics v2: the test set")
    sub = testset.add_subparsers(dest="testset_command", required=True)
    sub.add_parser("draw", help="draw the new reviews and write their batches")
    ask = sub.add_parser("ask", help="ask Decision 2 (sends reviews to Google)")
    only = ask.add_mutually_exclusive_group()
    only.add_argument("--check", action="store_true", help="send nothing; print what's left")
    only.add_argument("--keep-going", action="store_true", help="wait out quotas and outages")
    sub.add_parser("pick", help="add the scan's rare topics, weigh, choose the audit")
    sub.add_parser("import", help="check and store the annotators' labels")
    sub.add_parser("report", help="write the test set's report")


def run(args: argparse.Namespace, settings: LabSettings) -> int:
    command = args.testset_command
    try:
        if command == "ask":
            return ask_jobs(settings, _jobs(settings), check=args.check, keep_going=args.keep_going)
        return {"draw": _draw, "pick": _pick, "import": _import, "report": _report}[command](
            settings
        )
    except (ValueError, FileNotFoundError) as error:
        print(f"patchpulse-ml: {error}", file=sys.stderr)
        return 2


def _local(settings: LabSettings) -> Path:
    return settings.data_dir / LOCAL_DIR


def _committed(settings: LabSettings) -> Path:
    return settings.gold_dir / V2_DIR


def _part(settings: LabSettings, name: str) -> pd.DataFrame:
    path = _local(settings) / name / SAMPLE_FILE
    if not path.exists():
        command = "pick" if name == "picked" else "draw"
        raise FileNotFoundError(f"run patchpulse-ml testset {command} first")
    return pd.read_csv(path)


def _ids(sample: pd.DataFrame) -> tuple[int, ...]:
    return tuple(int(i) for i in sample["review_id"])


def _rows(snapshot: Snapshot, sources: dict[int, str]) -> pd.DataFrame:
    reviews = snapshot.reviews
    rows = reviews[reviews["review_id"].isin(set(sources))]
    rows = rows[["review_id", "appid", "language"]].sort_values("review_id")
    return rows.assign(group=[sources[int(i)] for i in rows["review_id"]]).reset_index(drop=True)


def _draw(settings: LabSettings) -> int:
    local = _local(settings)
    if (local / SCAN_FILE).exists():
        raise ValueError("the test set is already drawn: a new draw would orphan its labels")
    snapshot = load_snapshot(settings.data_dir)
    require_whole_history(snapshot, load_games(GAMES_FILE))
    gold = pd.read_csv(settings.gold_dir / SAMPLE_FILE)
    drawn = draw_test_set(snapshot, gold, exclude_ids=used_reviews(settings), seed=DRAW_SEED)
    if not (local / "gold" / SAMPLE_FILE).exists():
        write_batches(local / "gold", _rows(snapshot, dict.fromkeys(_ids(gold), "gold")), snapshot)
    sources = {**dict.fromkeys(drawn.ordinary, "new_game"), **dict.fromkeys(drawn.words, "words")}
    batches = write_batches(local / "extra", _rows(snapshot, sources), snapshot)
    frame = {group or "": n for group, n in drawn.frame.items()}
    (local / SCAN_FILE).write_text(
        json.dumps({"review_ids": drawn.scan, "frame": frame}) + "\n", encoding="utf-8"
    )
    groups = ", ".join(f"{group or 'no word'} {n}" for group, n in drawn.frame.items())
    print(
        f"{len(drawn.ordinary)} reviews of new games and {len(drawn.words)} with a rare topic's "
        f"words, in {batches} batches; {len(drawn.scan)} to scan\nframe: {groups}"
    )
    return 0


def _scan(settings: LabSettings) -> dict[str, Any]:
    path = _local(settings) / SCAN_FILE
    if not path.exists():
        raise FileNotFoundError("run patchpulse-ml testset draw first")
    found: dict[str, Any] = json.loads(path.read_text("utf-8"))
    return found


def drawn_reviews(settings: LabSettings) -> set[int]:
    """Every review the test set can hold, the whole scan included: never to be trained on."""
    scan = {int(i) for i in _scan(settings)["review_ids"]}
    return scan | set(_ids(_part(settings, "gold"))) | set(_ids(_part(settings, "extra")))


def _jobs(settings: LabSettings) -> list[Job]:
    """The test reviews first: their answers are needed whatever happens to the scan."""
    scan = tuple(int(i) for i in _scan(settings)["review_ids"])
    test = (*_ids(_part(settings, "gold")), *_ids(_part(settings, "extra")))
    prompt = prompt_d4()
    return [
        Job(DECISION_2, prompt, "test reviews", test),
        Job(DECISION_2, prompt, "scan", scan),
    ]


def _teacher(settings: LabSettings) -> tuple[dict[int, frozenset[str]], dict[int, frozenset[str]]]:
    """Decision 2's topics: for the test reviews, and for the scan."""
    test, scan = stored_answers(settings, _jobs(settings), "testset ask")
    return (
        {i: teacher_labels(p) for i, p in test.items()},
        {i: teacher_labels(p) for i, p in scan.items()},
    )


def _pick(settings: LabSettings) -> int:
    folder = _committed(settings)
    if (folder / SAMPLE_FILE).exists():
        raise ValueError(f"{folder / SAMPLE_FILE} exists: picking again would orphan its labels")
    teacher, scan = _teacher(settings)
    snapshot = load_snapshot(settings.data_dir)
    picked = pick_from_scan(scan, seed=DRAW_SEED)
    parts = [_part(settings, "gold"), _part(settings, "extra")]
    parts.append(_rows(snapshot, dict.fromkeys(picked, "teacher")))
    sample = pd.concat(parts, ignore_index=True).rename(columns={"group": "source"})
    labels = teacher | {i: scan[i] for i in picked}
    known = snapshot.reviews[snapshot.reviews["review_id"].isin(set(sample["review_id"]))]
    texts = {int(i): str(t) for i, t in zip(known["review_id"], known["text"], strict=True)}
    groups = {i: group_of(texts[i], labels.get(i, frozenset())) for i in _ids(sample)}
    source = dict(zip(_ids(sample), sample["source"], strict=True))
    frame = {group or None: n for group, n in _scan(settings)["frame"].items()}
    weights = weigh(
        {i: g for i, g in groups.items() if source[i] in ("gold", "new_game")},
        {i: g for i, g in groups.items() if source[i] not in ("gold", "new_game")},
        frame=frame,
        scan=scan,
    )
    sample = sample.assign(
        group=[groups[i] for i in _ids(sample)],
        weight=[round(weights[i], 6) for i in _ids(sample)],
    ).sort_values("review_id")
    october = settings.gold_dir / AUDIT_FILE
    seen = _ids(pd.read_csv(october)) if october.exists() else ()
    audit = choose_audit(sample, labels, exclude_ids=seen, seed=DRAW_SEED)

    batches = write_batches(_local(settings) / "picked", parts[-1], snapshot)
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"review_id": audit}).to_csv(folder / AUDIT_FILE, index=False, lineterminator="\n")
    sample.to_csv(folder / SAMPLE_FILE, index=False, lineterminator="\n")
    counts = ", ".join(f"{group} {n}" for group, n in sorted(Counter(groups.values()).items()))
    print(
        f"{len(picked)} reviews picked from the scan, in {batches} batches; {len(sample)} test "
        f"reviews ({counts}); {len(audit)} for the audit"
    )
    return 0


def _import(settings: LabSettings) -> int:
    folder, local = _committed(settings), _local(settings)
    labels: dict[int, frozenset[str]] = {}
    reasons = []
    for part in PARTS:
        sample = _part(settings, part)
        labels |= batch_labels(local / part, TOPICS)
        for number in range(1, len(pilot_batches(sample)) + 1):
            path = local / part / f"labels-{number}.csv"
            reasons.append(pd.read_csv(path, dtype=str, keep_default_na=False)[["id", "reason"]])
    ids = sorted(_ids(pd.read_csv(folder / SAMPLE_FILE)))
    if ids != sorted(labels):
        raise ValueError("the labelled reviews aren't the test set's: run testset pick again")
    pd.DataFrame(
        {
            "review_id": ids,
            "aspects": [format_aspects(labels[i], TOPICS) for i in ids],
            "annotator": ANNOTATOR,
            "guidelines_version": GUIDELINES,
        }
    ).to_csv(folder / CLAUDE_LABELS_FILE, index=False, lineterminator="\n")
    # The reasons can quote a review, so they stay local.
    pd.concat(reasons).to_csv(local / REASONS_FILE, index=False, lineterminator="\n")
    counts = Counter(code for codes in labels.values() for code in codes)
    print(f"{len(ids)} reviews labelled: " + ", ".join(f"{c} {counts[c]}" for c in TOPICS))
    return 0


def _audit(settings: LabSettings, claude: dict[int, frozenset[str]]) -> AgreementReport | None:
    folder = _committed(settings)
    if not (folder / SEIF_LABELS_FILE).exists():
        return None
    audit = _ids(pd.read_csv(folder / AUDIT_FILE))
    seif = read_labels(folder / SEIF_LABELS_FILE, TOPICS)
    if left := [i for i in audit if i not in seif]:
        print(f"the audit isn't finished: {len(left)} of {len(audit)} reviews left")
        return None
    return agreement(claude, seif, audit, TOPICS)


def read_test_set(
    settings: LabSettings,
) -> tuple[pd.DataFrame, dict[int, frozenset[str]], dict[int, frozenset[str]]]:
    """The finished test set: its reviews, Claude's labels and Decision 2's."""
    folder = _committed(settings)
    if not (folder / CLAUDE_LABELS_FILE).exists():
        raise FileNotFoundError("run patchpulse-ml testset import first")
    sample = pd.read_csv(folder / SAMPLE_FILE)
    test, scan = _teacher(settings)
    return sample, read_labels(folder / CLAUDE_LABELS_FILE, TOPICS), scan | test


def _report(settings: LabSettings) -> int:
    sample, claude, teacher = read_test_set(settings)
    text = render_test_set(sample, claude, teacher, audit=_audit(settings, claude))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0
