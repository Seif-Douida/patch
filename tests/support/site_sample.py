"""Synthetic site data for `web/fixtures/`, built by the real exporter (`shape_site_export`).

The dashboard builds and tests against these files, so they must have exactly the shape the
nightly job publishes; `tests/export/test_web_fixtures.py` fails if they drift. The games and
numbers are invented (no Steam data, no review text): two fictional titles over 120 days, one
with a patch that drops sentiment and a Steam sale that lifts volume. Aspect counts are invented
too: the first two weeks aren't scored yet (as during a backlog), and the bad patch brings a wave
of balance complaints. Like the site's, they hold no patch estimates.
So are the reports (schema 4), one of each kind the report page shows: tonight's report on a clear
change, an older one that still held a claim about what the update did (the exporter drops it), and
a basic report written without a model. Their quote spans and review ids are invented too, and the
exporter drops them as it drops the real ones.
What players say (schema 6) on the clear fall is invented as well.
The verdicts (schema 6) are the real rules' (agent/verdict.py) on invented evidence that agrees
with those reports, so their wording is always the code's own.

Regenerate after changing the exporter: `uv run python tests/support/site_sample.py web/fixtures`
"""

from __future__ import annotations

import json
import math
import random
import sys
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import rule_fixtures as made

from patchpulse.agent.evidence import Scope
from patchpulse.agent.report import Report
from patchpulse.agent.rules import CoreEvidence, decide
from patchpulse.agent.said import Point, Said
from patchpulse.agent.timing import Start
from patchpulse.agent.verdict import Verdict, decide_verdict, verdict_text
from patchpulse.export.site import (
    AspectDayRow,
    AspectModel,
    Aspects,
    DayRow,
    GameRow,
    PatchRow,
    shape_site_export,
)
from patchpulse.labeling.taxonomy import ASPECTS

Z90 = 1.6449
START = date(2026, 6, 1)
DAYS = 120
GENERATED_AT = datetime(2026, 9, 29, 3, 32, tzinfo=UTC)
UNSCORED_DAYS = 14
# Invented per-aspect F1, two under the site's 0.5 bar so the sample shows them marked.
MODEL = AspectModel(
    family="s0",
    version="20260901T000000Z",
    test_macro_f1=0.61,
    aspect_f1=dict(
        zip(
            ASPECTS,
            (0.85, 0.7, 0.72, 0.68, 0.8, 0.66, 0.9, 0.78, 0.64, 0.48, 0.77, 0.74, 0.6, 0.41, 0.55),
            strict=True,
        )
    ),
)
# How often a negative or a positive review that gives a reason mentions each aspect, in ASPECTS
# order, and how often one gives none.
NEG_RATES = (
    0.3, 0.24, 0.18, 0.16, 0.22, 0.14, 0.03, 0.12, 0.12, 0.05, 0.05, 0.06, 0.08, 0.05, 0.1,
)  # fmt: skip
POS_RATES = (
    0.06, 0.03, 0.14, 0.34, 0.45, 0.38, 0.05, 0.06, 0.05, 0.16, 0.28, 0.24, 0.06, 0.01, 0.06,
)  # fmt: skip
NEG_NO_REASON, POS_NO_REASON = 0.16, 0.3
BALANCE = ASPECTS.index("balance_difficulty")


def _wilson(positive: int, n: int) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    p = positive / n
    centre = p + Z90**2 / (2 * n)
    spread = Z90 * math.sqrt(p * (1 - p) / n + Z90**2 / (4 * n * n))
    denominator = 1 + Z90**2 / n
    return max(0.0, (centre - spread) / denominator), min(1.0, (centre + spread) / denominator)


def _series(
    appid: int, *, volume: int, base: float, dip_day: int | None, sale: range, seed: int
) -> list[DayRow]:
    rng = random.Random(seed)  # noqa: S311 - invents sample numbers; nothing secret
    rows = []
    for offset in range(DAYS):
        day = START + timedelta(days=offset)
        share = base
        if dip_day is not None and offset >= dip_day:
            share = base - 0.3 * math.exp(-(offset - dip_day) / 12)  # a bad patch, then recovery
        n = max(0, int(rng.gauss(volume, volume * 0.25)))
        if offset in sale:
            n = int(n * 2.2)
        if offset == 40:
            n = 0  # a day without reviews: no share, no interval
        positive = sum(rng.random() < share for _ in range(n))
        lo, hi = _wilson(positive, n)
        rows.append(
            DayRow(
                appid=appid,
                date=day,
                n_reviews=n,
                n_positive=positive,
                pos_share=positive / n if n else None,
                pos_lo90=lo,
                pos_hi90=hi,
                discount_pct=40 if offset in sale else 0,
                is_sale=offset in sale,
            )
        )
    return rows


def _aspect_days(rows: list[DayRow], *, spike_day: int | None, seed: int) -> list[AspectDayRow]:
    rng = random.Random(seed)  # noqa: S311 - invents sample numbers; nothing secret
    out = []
    for offset, row in enumerate(rows):
        if offset < UNSCORED_DAYS or row.n_reviews == 0:
            continue
        neg_rates = list(NEG_RATES)
        if spike_day is not None and offset >= spike_day:
            neg_rates[BALANCE] += 0.45 * math.exp(-(offset - spike_day) / 12)
        n_neg = row.n_reviews - row.n_positive
        no_reason = (
            sum(rng.random() < NEG_NO_REASON for _ in range(n_neg)),
            sum(rng.random() < POS_NO_REASON for _ in range(row.n_positive)),
        )
        reasons = (n_neg - no_reason[0], row.n_positive - no_reason[1])
        out.append(
            AspectDayRow(
                appid=row.appid,
                date=row.date,
                n_neg_scored=n_neg,
                n_pos_scored=row.n_positive,
                n_neg_no_reason=no_reason[0],
                n_pos_no_reason=no_reason[1],
                neg=tuple(
                    sum(rng.random() < rate for _ in range(reasons[0])) for rate in neg_rates
                ),
                pos=tuple(
                    sum(rng.random() < rate for _ in range(reasons[1])) for rate in POS_RATES
                ),
            )
        )
    return out


def sample_files() -> dict[str, bytes]:
    games = [
        GameRow(900001, "Example Arena (sample data)", "Action"),
        GameRow(900002, "Example Colony (sample data)", "Simulation, Strategy"),
    ]
    arena = _series(900001, volume=180, base=0.78, dip_day=70, sale=range(25, 32), seed=1)
    colony = _series(900002, volume=45, base=0.62, dip_day=None, sale=range(25, 32), seed=2)
    days = arena + colony
    aspect_days = _aspect_days(arena, spike_day=70, seed=3)
    aspect_days += _aspect_days(colony, spike_day=None, seed=4)
    patches = [
        PatchRow(
            900001,
            datetime(2026, 8, 10, 17, 0, tzinfo=UTC),
            "Update 2.0: new progression system",
            "https://example.com/news/5001",
            "major_update",
            True,
            "5001",
        ),
        PatchRow(
            900001,
            datetime(2026, 8, 13, 9, 30, tzinfo=UTC),
            "Hotfix 2.0.1",
            "https://example.com/news/5002",
            "hotfix",
            False,
            "5002",
        ),
        PatchRow(
            900001,
            datetime(2026, 9, 24, 16, 0, tzinfo=UTC),
            "Patch 2.1: balance changes",
            "https://example.com/news/5003",
            "patch",
            True,
            "5003",
        ),
        PatchRow(
            900002,
            datetime(2026, 7, 2, 12, 0, tzinfo=UTC),
            "Patch 0.9.4",
            "https://example.com/news/5011",
            "patch",
            True,
            "5011",
        ),
        PatchRow(
            900002,
            datetime(2026, 8, 20, 12, 0, tzinfo=UTC),
            "Patch 0.9.5",
            "https://example.com/news/5012",
            "patch",
            True,
            "5012",
        ),
        PatchRow(
            900002,
            datetime(2026, 9, 1, 12, 0, tzinfo=UTC),
            "Dev blog: what's next",
            "https://example.com/news/5013",
            "other",
            False,
            "5013",
        ),
    ]
    site = shape_site_export(
        games,
        days,
        patches,
        data_version=42,
        generated_at=GENERATED_AT,
        aspects=Aspects(MODEL, aspect_days),
        reports=REPORTS,
        verdicts=VERDICTS,
        said=SAID,
    )
    return {**site, "monitoring.json": _monitoring_sample(), "alerts.json": _alerts_sample()}


MODELS = {s: "gemini-3.5-flash-lite" for s in ("gather", "draft")}
ALL_PASSED = {f"V{n}": 1.0 for n in range(1, 8)}


def _hypotheses(**statuses: str) -> list[dict[str, object]]:
    return [
        {"code": code, "status": status, "rule": f"{code}.sample", "evidence": {}}
        for code, status in sorted(statuses.items())
    ]


def _claim(
    claim_id: str, text: str, claim_type: str, value: float | None, **extra: object
) -> dict[str, object]:
    number = {
        "value": value,
        "unit": "pp",
        "evidence": {"call_id": "s1.3", "json_path": "total.share"},
    }
    return {
        "claim_id": claim_id,
        "text": text,
        "claim_type": claim_type,
        **({} if value is None else number),
        **extra,
    }


CONFIG = replace(made.CONFIG, names_causes=False)  # as the site runs


def _verdict(
    bundle_id: str,
    start: date,
    before: float,
    after: float,
    normal: float,
    *,
    usual: int,
    reviews: tuple[int, int] = (2500, 2400),
    around: tuple[dict[str, object], ...] = (),
    complaints: dict[str, tuple[int, int]] | None = None,
) -> Verdict:
    """The 14-day verdict on a share that went from `before` to `after`, from the first day on, in
    a game whose share moves by up to `normal` points without an update. `complaints`: how many of
    1,000 negative reviews mention a topic, before and after."""
    total = after - before
    sides = {
        code: {
            "negative": {
                "change": 0.0,
                "lo90": 0.0,
                "hi90": 0.0,
                **made.topic(*counts, scored=(1000, 1000)),
            }
        }
        for code, counts in (complaints or {}).items()
    }
    quiet = made.shares()
    evidence = CoreEvidence(
        estimate=None,
        window=made.period(reviews[1], reviews[1] // 5, share=after),
        baseline=made.period(reviews[0], reviews[0] // 5, share=before),
        near_start=made.period(150, 30),
        aspects={**quiet, "aspects": {**quiet["aspects"], **sides}},
        decomposition={
            **made.split(total, (total - normal, total + normal), 0.1, (-0.4, 0.6)),
            "compared_with": {"weeks": 14, "quiet": True},
        },
        mentions=made.mentions(9.0, 31.0),
        start=Start(start, 0, on_time=True, first=start, last=start, up=after > before),
        usual={"level": usual, "months": 6},
        around={
            "window": [
                (start - timedelta(days=3)).isoformat(),
                (start + timedelta(days=1)).isoformat(),
            ],
            "items": list(around),
            "often_pct": 14.0,
            "often_days": 365,
        },
    )
    scope = Scope(
        appid=1,
        window=(start, start + timedelta(days=13)),
        baseline=(start - timedelta(days=14), start - timedelta(days=1)),
        start=start,
        bundle_id=bundle_id,
        horizon=14,
        patch=None,
    )
    return decide_verdict(evidence, decide(evidence, CONFIG), scope)


VERDICTS = {
    "5001": _verdict(
        "5001",
        date(2026, 8, 10),
        78.2,
        64.4,
        6.0,
        usual=78,
        around=(
            {
                "kind": "update",
                "day": "2026-08-10",
                "ends": False,
                "last": None,
                "title": "Update 2.0: new progression system",
                "gid": "5001",
                "percent": None,
            },
        ),
        complaints={"balance_difficulty": (180, 410), "content": (150, 190)},
    ),
    "5011": _verdict("5011", date(2026, 7, 2), 62.1, 62.9, 7.0, usual=62, reviews=(640, 1288)),
    "5012": _verdict("5012", date(2026, 8, 20), 61.8, 60.9, 7.0, usual=62, reviews=(640, 630)),
}


SAID = {
    "5001": Said(
        version="sample",
        points=(
            Point(
                text="Unlocking anything takes far too long in the new progression.",
                share=41,
                before=6,
            ),
            Point(text="Progress made before the update was reset.", share=27, before=1),
            Point(text="Enemies in the late game take too many hits.", share=16, before=7),
        ),
        counted=500,
        total=1_214,
        counted_before=187,
        total_before=187,
        withheld=("not_new", "rare"),
    ),
}


def _report(bundle_id: str, start: date, appid: int, **fields: object) -> Report:
    return Report.model_validate(
        {
            "report_id": f"{bundle_id}-14d",
            "appid": appid,
            "scope": "bundle",
            "bundle_id": bundle_id,
            "horizon": 14,
            "question": None,
            "window": {
                "start": start.isoformat(),
                "end": (start + timedelta(days=13)).isoformat(),
            },
            "data_version": 42,
            "prompt_version": "5a3c9e1f0b72",
            "withheld_claims": [],
            **fields,
        }
    )


# Invented reports for three bundles; Patch 2.1's window isn't over, so it has none. The one on
# Patch 0.9.4 was written before reports had a verdict: it keeps its own summary.
REPORTS = {
    "5001": _report(
        "5001",
        date(2026, 8, 10),
        900001,
        model_ids=MODELS,
        summary=verdict_text(VERDICTS["5001"]) + " (sample data)",
        verdict=VERDICTS["5001"],
        findings=[
            {"title": "Balance complaints", "hypothesis": "H1", "claim_ids": ["c1", "c2"]},
            {"title": "New and long-time players", "hypothesis": "H4", "claim_ids": ["c3"]},
        ],
        hypotheses=_hypotheses(
            H1="inconclusive", H2="rejected", H3="rejected", H4="rejected", H5="rejected"
        ),
        claims=[
            _claim(
                "c1",
                "Negative reviews mentioning balance and difficulty rose from 18% to 41%.",
                "comparative",
                23.0,
                based_on=1146,
                quote_spans=[{"review_id": 910007, "text": "every match ends the same way now"}],
            ),
            _claim(
                "c2",
                "Several players say the new progression system takes too long.",
                "descriptive",
                None,
                review_ids=[910004, 910005],
                quote_spans=[{"review_id": 910006, "text": "the new progression grind is endless"}],
            ),
            _claim(
                "c3",
                "New players wrote 20% of the reviews, as before the update.",
                "comparative",
                0.1,
                based_on=2310,
            ),
        ],
        confidence="high",
        basic=False,
        rule_pass_rates=ALL_PASSED,
    ),
    "5011": _report(
        "5011",
        date(2026, 7, 2),
        900002,
        model_ids=MODELS,
        summary=(
            "Reviews stayed about as positive after Patch 0.9.4. A Steam sale ran over the same "
            "days, so the patch's own effect can't be told apart from the sale's. (sample data)"
        ),
        findings=[
            {"title": "The patch", "hypothesis": "H1", "claim_ids": ["c2"]},
            {"title": "A price change or sale", "hypothesis": "H2", "claim_ids": ["c1"]},
        ],
        hypotheses=_hypotheses(
            H1="inconclusive", H2="supported", H3="rejected", H4="rejected", H5="inconclusive"
        ),
        claims=[
            _claim(
                "c1",
                "Reviews per day doubled during the sale, from 45 to 92.",
                "comparative",
                47.0,
                unit="reviews",
                based_on=1288,
                review_ids=[920001],
            ),
            _claim(
                "c2",
                "The data are consistent with Patch 0.9.4 moving the positive share by about -0.6 "
                "points, but a sale ran over the same days, so this is not established.",
                "causal",
                -0.6,
                reworded=True,
            ),
        ],
        withheld_claims=[
            {
                "claim": {
                    "claim_id": "c3",
                    "text": "Players loved the new colony map.",
                    "claim_type": "descriptive",
                },
                "rule": "V1",
            },
            {
                "claim": {
                    "claim_id": "c4",
                    "text": "The share rose by 6 points.",
                    "claim_type": "comparative",
                },
                "rule": "V2",
            },
            {
                "claim": {
                    "claim_id": "c5",
                    "text": "The sale caused the rise.",
                    "claim_type": "causal",
                },
                "rule": "V4",
            },
        ],
        confidence="medium",
        basic=False,
        rule_pass_rates={**ALL_PASSED, "V1": 0.75, "V2": 0.8},
    ),
    "5012": _report(
        "5012",
        date(2026, 8, 20),
        900002,
        model_ids={},
        summary=verdict_text(VERDICTS["5012"]) + " (sample data)",
        verdict=VERDICTS["5012"],
        findings=[{"title": "The patch", "hypothesis": "H1", "claim_ids": ["c1"]}],
        hypotheses=_hypotheses(
            H1="inconclusive", H2="rejected", H3="rejected", H4="rejected", H5="inconclusive"
        ),
        claims=[
            _claim(
                "c1",
                "The positive share went from 61.8% in the baseline to 60.9% in the window.",
                "comparative",
                -0.9,
                based_on=1904,
            )
        ],
        confidence="medium",
        basic=True,
        rule_pass_rates={"V1": 1.0, "V2": 1.0, "V3": 1.0},
    ),
}


def write(directory: Path) -> None:
    for relative, content in sample_files().items():
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


# Phase 7 (design D10): the Monitoring page's data, invented like the rest, through the real
# shaping. The rules are config/alerts.yaml's with invented drift thresholds: the real ones stay
# null until calibration.
SAMPLE_THRESHOLDS = {
    "drift_language": 0.12,
    "drift_length": 0.08,
    "drift_embedding": 0.62,
    "drift_aspects": 4.0,
    "drift_confidence": 3.0,
}
DRIFT_LEVELS = {  # statistic -> (typical weekly value, spread)
    "language_psi": (0.04, 0.02),
    "length_psi": (0.03, 0.015),
    "embedding_auc": (0.54, 0.02),
    "aspect_max_change": (1.6, 0.6),
    "uncertain_change": (0.8, 0.5),
}


def _monitoring_sample() -> bytes:
    from patchpulse.export.monitoring import RunRow, shape_monitoring
    from patchpulse.models.champion import ChampionPin
    from patchpulse.monitoring.alerts import load_rules
    from patchpulse.monitoring.drift import DRIFT_RULES
    from patchpulse.monitoring.store import MetricRow, PooledPassRate

    rng = random.Random(7)  # noqa: S311 - invents sample numbers; nothing secret
    rules = {
        rule_id: rule.model_copy(update={"threshold": SAMPLE_THRESHOLDS[rule_id]})
        if rule_id in SAMPLE_THRESHOLDS
        else rule
        for rule_id, rule in load_rules().items()
    }
    runs = []
    for k in range(30):
        started = GENERATED_AT.replace(tzinfo=None) - timedelta(days=2 * (30 - k), minutes=-1)
        failed = k == 21
        stages = {
            "reviews": round(rng.uniform(90, 180), 1),
            "score": round(rng.uniform(40, 80), 1),
            "dbt": round(rng.uniform(300, 420), 1),
            "index": round(rng.uniform(60, 240), 1),
            "reports": 0.0 if failed else round(rng.uniform(80, 170), 1),
        }
        runs.append(
            RunRow(
                12 + k,
                started,
                started + timedelta(seconds=sum(stages.values()) + 240),
                "failed" if failed else "succeeded",
                stages,
            )
        )
    weeks = [GENERATED_AT.date() - timedelta(days=7 * (8 - w) + 1) for w in range(8)]
    drift = []
    for metric, (level, spread) in DRIFT_LEVELS.items():
        for w, end in enumerate(weeks):
            value = level + rng.uniform(-spread, spread)
            if metric == "language_psi" and w == 6:
                value = 0.17  # one week over its threshold: the drift issue below
            drift.append(
                MetricRow(
                    "drift",
                    metric,
                    "week",
                    end - timedelta(days=6),
                    end,
                    round(value, 4),
                    None,
                    None,
                    rng.randint(600, 1400),
                )
            )
    drill_end = weeks[3]
    drift.append(
        MetricRow(
            "drift",
            "language_psi",
            "drill",
            drill_end - timedelta(days=6),
            drill_end,
            0.61,
            None,
            None,
            900,
        )
    )
    agreement = []
    for w, end in enumerate(weeks):
        value = round(rng.uniform(0.66, 0.74), 4)
        # ADR-025: Gemma's weeks (the old ones wrote no labeller row), then Decision 1's two.
        labeller = "gemini-decision-1" if w >= 6 else "gemma-4-31b" if w == 5 else None
        if labeller is not None:
            agreement.append(
                MetricRow("agreement", f"labeller.{labeller}", "week", end - timedelta(days=6),
                          end, None, None, None, 700)
            )  # fmt: skip
        agreement.append(
            MetricRow(
                "agreement",
                "macro_f1",
                "week",
                end - timedelta(days=6),
                end,
                value,
                round(value - 0.04, 4),
                round(value + 0.04, 4),
                700,
            )
        )
    online = []
    for k in range(14):
        night = GENERATED_AT.date() - timedelta(days=2 * (14 - k))
        reports = rng.randint(1, 3)
        basic = 1 if k == 9 else 0

        def row(
            metric: str, scope: str, value: float | None, n: int | None = None, day: date = night
        ) -> MetricRow:
            return MetricRow("online", metric, scope, day, day, value, None, None, n)

        if k >= 11:  # ADR-025: Decision 1 judges the last nights; the older ones wrote no row
            online.append(row("judge_model.gemini-decision-1", "night", None, 2 * reports))
        online += [
            row("reports", "night", float(reports)),
            row("gemini_errors", "night", float(basic)),
            row("pre_verifier_pass_rate", "night", round(rng.uniform(0.7, 0.95), 4), 12),
        ]
        for r in range(reports):
            scope = f"report:{6000 + 3 * k + r}"
            online += [
                row("withheld.V3", scope, float(rng.randint(0, 2))),
                row("reworded", scope, float(rng.randint(0, 1))),
                row("judge.faithfulness", scope, round(rng.uniform(0.75, 0.95), 4), 6),
                row("judge.answers_question", scope, round(rng.uniform(0.7, 0.9), 4), 6),
            ]
    last = weeks[-2]
    retrain = [
        MetricRow("retrain", "requested.drift", "night", last + timedelta(days=1),
                  last + timedelta(days=1), 1.0, None, None, None),
        MetricRow("retrain", "decision.keep", "run", last + timedelta(days=1),
                  last + timedelta(days=1), 0.004, None, None, 812),
    ]  # fmt: skip
    assert set(SAMPLE_THRESHOLDS) == set(DRIFT_RULES)
    return shape_monitoring(
        runs=runs,
        last_success=runs[-1].finished_at,
        quality=[
            ("prices_unavailable", "warn", 2),
            ("reports_failed", "warn", 1),
            ("game_failed", "error", 1),
        ],
        metrics={"drift": drift, "agreement": agreement, "online": online, "retrain": retrain},
        rules=rules,
        champion=ChampionPin(
            version=3,
            family="s0",
            model_version="20261012T223218Z",
            model_json_sha256="0" * 64,
            taxonomy_version="v1",
        ),
        reference_agreement=0.72,
        reference_labeller="gemini-decision-1",
        generated_at=GENERATED_AT,
        # Invented like the rest: the last 10 reports' pooled pass rate, under the 0.80 line.
        recent=PooledPassRate(reports=10, claims=96, pass_rate=0.7708),
    )


def _alerts_sample() -> bytes:
    """What publish-site.yml writes from the open issues (design D10). The alert code titles each
    issue with its rule's title, so #101 and #104 carry the rules' real titles; #107 stands for an
    issue opened by hand, which matches no rule."""
    issues = [
        {"number": 101, "title": "drift: language mix", "label": "drift",
         "opened_at": "2026-09-22T03:41:00Z"},
        {"number": 104, "title": "data stale", "label": "alert",
         "opened_at": "2026-09-28T12:17:00Z"},
        {"number": 107, "title": "dashboard note (sample data)", "label": "alert",
         "opened_at": "2026-09-28T09:00:00Z"},
    ]  # fmt: skip
    return (json.dumps(issues, indent=2) + "\n").encode("utf-8")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
