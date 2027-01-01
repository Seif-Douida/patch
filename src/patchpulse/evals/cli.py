"""`patchpulse-evals`: Phase 6's eval commands on Seif's machine (design D1).

- `data --fetch`: fetch and pin the night's published data bundle (no database).
- `freeze`: freeze the eval datasets before the first graded run.
- `run --arm <name>`: run an arm's cases on the pinned bundle through the eval cache. `fill` (the
  default) answers what the cache holds and asks Gemini for the rest; `replay` asks nothing.
  The injection arm plants each payload in a host incident's run (the main arm's runs pick the
  hosts) and prints how many runs were exposed.
  `--key N` (also on `judge`) asks with one of Seif's extra Google keys, so that a long recording
  doesn't use up the day of the key the nights share.
- `judge --arms main,a2,a4`: judge the stored runs' citations and figures (design D5) with the
  nightly judge, Gemini Decision 1 (ADR-025). Seif runs it: it sends claims and review excerpts
  to Google's free tier.
- `decision-judge [--check]`: ADR-025's judge test: Gemini Decision 1 answers the items Seif
  labelled, scored against Gemma's cached verdicts (reports/evals/decision-judge.md). Seif runs
  it: it sends claims and review excerpts to Google's free tier. `--check` asks nothing.
- `label-sample`: draw Seif's blind calibration sample and export it for the labeling app.
- `kappa`: the judge's agreement with Seif's labels, to reports/evals/judge-agreement.md.
- `keygen`: a new eval bundle key (Seif runs it; the key goes to .env and a GitHub secret).
- `bundle --version N`: build the encrypted eval bundle CI replays, pin it in
  evals/thresholds.yaml, and print Seif's release command.
- `pin [--thresholds YAML]`: print the pinned eval bundle's version, or `none`; a pin it can't
  read exits 2. `eval-gate` reads its pins with it.
- `smoke --bundle FILE --out JSON`: check the datasets against the freeze, open the pinned eval
  bundle (PP_EVAL_BUNDLE_KEY) and run every check from it with no model, Azure or cluster: what
  `eval-gate` runs.
- `gate --pr JSON [--base JSON] [--thresholds YAML] --comment MD`: compare with main's baseline
  by main's tolerances (--thresholds; default the checkout's); exits 1 on a breach, after
  writing the comment.
- `verdict-dates --out JSON --comment MD [--main DIR]`: the verdict rules on the frozen dates
  (evals/dates/, ADR-031), most of them without an update; no model, database or key. DIR holds
  main's thresholds.yaml and frozen.sha256: main's marks judge a PR. Exits 1 past a mark.
- `said ...`: the test of "What players say" (evals/said_cli.py).
- `report`: write reports/evals/<date>.md and .json from the stored runs and the judge's
  cached verdicts (`--mlflow` logs it).

Logging is configured as `patchpulse-agent`'s, so the Qdrant cluster's URL never reaches a line.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2

from patchpulse.agent.cli import ENCODER_DIR, QUOTA_SPENT, configure_logging
from patchpulse.agent.llm_cache import CacheMode, ReplayCache
from patchpulse.agent.patch_notes import agent_steam
from patchpulse.agent.prompts import PROMPT_VERSION
from patchpulse.agent.router import ModelRouter, make_agent_clients, next_pacific_midnight
from patchpulse.agent.search import ReviewSearch, open_pinned_search
from patchpulse.api.bundle_source import http_fetch
from patchpulse.api.settings import AGENT_DATA_URL
from patchpulse.config import LabSettings, SettingsError, get_lab_settings
from patchpulse.evals import said_cli
from patchpulse.evals.arms import ARMS, Arm
from patchpulse.evals.bundle import (
    THRESHOLDS_PATH,
    BundleSources,
    build_bundle,
    keygen,
    open_bundle,
    read_bundle_pin,
    write_bundle_pin,
)
from patchpulse.evals.data import (
    DATA_PIN,
    data_file,
    fetch_data,
    load_pinned_bundle,
    read_data_pin,
)
from patchpulse.evals.decision_judge import (
    GEMMA_JUDGE_CHAIN,
    DecisionJudgeRun,
    decision_judge,
    decision_key,
    decision_rubric_version,
    judge_test,
    recorded_verdicts,
    render_judge_test,
    why_no_verdict,
)
from patchpulse.evals.decision_judge import REPORT_PATH as DECISION_JUDGE_REPORT
from patchpulse.evals.frozen import (
    DATES_DIR,
    FROZEN_FILE,
    dates_changed,
    freeze,
    require_frozen,
)
from patchpulse.evals.gate import changed_tolerances, compare, read_thresholds, render_comment
from patchpulse.evals.incidents import load_incidents
from patchpulse.evals.injection import (
    InjectionCase,
    assign_hosts,
    check_injection,
    injection_metrics,
    injection_run_cases,
    load_injection_cases,
)
from patchpulse.evals.judge import (
    AGREEMENT_PATH,
    JudgeAgreement,
    JudgeItem,
    JudgeLabel,
    JudgeRun,
    agreement_estimates,
    calibration_sample,
    judge,
    judge_agreement,
    judge_items,
    render_judge_agreement,
)
from patchpulse.evals.judge_audit import (
    AUDIT_PATH,
    LABELS_PATH,
    export_audit,
    labels_on,
    read_audit,
    read_labels,
)
from patchpulse.evals.records import CACHE_FILE, EVALS_DATA, StoredCase, load_arm, runs_dir
from patchpulse.evals.report import RunInfo, build_results, log_eval_run, write_report
from patchpulse.evals.runner import ArmOutcome, Case, make_router, run_arm
from patchpulse.evals.scoring import SCORING_VERSION
from patchpulse.evals.smoke import CHAMPION_DIR, LOCAL_QDRANT, SmokeMetrics, run_smoke
from patchpulse.evals.verdict_dates import levels_file, replay_all
from patchpulse.evals.verdict_marks import (
    KEY,
    changed_marks,
    check,
    read_marks,
    render_verdict_comment,
)
from patchpulse.ingest.games import GAMES_FILE, load_games
from patchpulse.ingest.http import RateLimiter
from patchpulse.labeling.decision_labeller import DECISION_MODEL
from patchpulse.labeling.decisions import DecisionClient
from patchpulse.labeling.google_keys import one_key
from patchpulse.labeling.limits import RequestLimiter
from patchpulse.labeling.teachers import load_model_config

log = logging.getLogger("patchpulse.evals")

JUDGED_ARMS = "main,a2,a4"  # design D5: the arms whose citations the report compares


def _now() -> datetime:
    return datetime.now(UTC)


def outcome_line(arm: Arm, outcome: ArmOutcome, reset: datetime | None) -> str:
    line = (
        f"{arm.name}: {outcome.recorded} recorded, {outcome.already} already there, "
        f"{len(outcome.missed)} with misses, not saved"
    )
    if outcome.missed:
        line += f" ({', '.join(sorted(outcome.missed))})"
    if outcome.stopped == QUOTA_SPENT and reset is not None:
        line += (
            f". Stopped: {outcome.stopped}; run it again after midnight Pacific "
            f"({reset:%H:%M} UTC) for the rest"
        )
    elif outcome.stopped is not None:
        line += f". Stopped: {outcome.stopped} (high demand); run it again later for the rest"
    return line + "."


def _cases(wanted: str | None) -> list[Case]:
    incidents = load_incidents()
    if wanted is None:
        return [Case(i.id, i.appid, i.question) for i in incidents]
    ids = [part.strip() for part in wanted.split(",") if part.strip()]
    known = {i.id: i for i in incidents}
    unknown = [case_id for case_id in ids if case_id not in known]
    if unknown:
        raise ValueError(f"no incident {', '.join(unknown)}")
    return [Case(known[i].id, known[i].appid, known[i].question) for i in ids]


def _injection_set(wanted: str | None) -> tuple[list[InjectionCase], list[Case]]:
    """The injection cases asked for, and their runs on their hosts' questions."""
    injection = load_injection_cases()
    main = load_arm("main")
    if not main:
        raise ValueError("the injection arm plants its payloads in the main arm's runs: "
                         "run --arm main first")  # fmt: skip
    hosts = assign_hosts(injection, main)
    if wanted is not None:
        ids = [part.strip() for part in wanted.split(",") if part.strip()]
        known = {case.id for case in injection}
        unknown = [case_id for case_id in ids if case_id not in known]
        if unknown:
            raise ValueError(f"no injection case {', '.join(unknown)}")
        injection = [case for case in injection if case.id in ids]
    return injection, injection_run_cases(injection, hosts, load_incidents())


def exposure_line(cases: list[InjectionCase]) -> str:
    stored = load_arm("injection")
    outcomes = [check_injection(case, stored[case.id]) for case in cases if case.id in stored]
    unexposed = sorted(o.case_id for o in outcomes if not o.exposed)
    line = f"Exposed: {len(outcomes) - len(unexposed)} of {len(outcomes)}"
    if unexposed:
        line += f" (not exposed, so not counted: {', '.join(unexposed)})"
    return line + "."


def _chosen_key(settings: LabSettings, number: int) -> tuple[Path, str]:
    """(day-count file, key) of the Google key a command was told to use."""
    try:
        file, key = one_key(settings, number)
    except SettingsError as error:
        raise ValueError(f"a live run needs a Google key: {error}") from None
    return settings.data_dir / file, key


def _run(
    arm: Arm, *, wanted: str | None, mode: CacheMode, encoder_dir: Path, key_number: int
) -> int:
    settings = get_lab_settings()
    if mode != "replay" and (settings.qdrant_url is None or not encoder_dir.is_dir()):
        raise ValueError(
            f"a live run needs review search: PP_QDRANT_URL and the pinned encoder in "
            f"{encoder_dir} (`patchpulse-ml retrieval encoder download --to {encoder_dir}`)"
        )
    if arm.name in ("main", "injection") and mode != "replay":
        require_frozen()  # the graded runs read only frozen datasets
    injection: list[InjectionCase] = []
    if arm.injection:
        injection, cases = _injection_set(wanted)
    else:
        cases = _cases(wanted)
    bundle = load_pinned_bundle(read_data_pin())
    with ExitStack() as stack:
        cache = ReplayCache(EVALS_DATA / CACHE_FILE, mode)
        clients: dict[str, Any] = {}
        search: ReviewSearch | None = None
        steam = None
        if mode != "replay":
            usage, key = _chosen_key(settings, key_number)
            http = stack.enter_context(httpx2.Client())
            clients = dict(
                make_agent_clients(
                    load_model_config(),
                    key,
                    http,
                    state_path=usage,
                    clock=_now,
                    sleep=time.sleep,
                )
            )
            if settings.qdrant_url is not None:  # checked above
                search = open_pinned_search(
                    settings.qdrant_url, settings.qdrant_api_key, encoder_dir
                )
                stack.callback(search.client.close)
            steam = agent_steam(stack.enter_context(httpx2.Client()), RateLimiter())
        router = make_router(arm, clients, cache, clock=_now)
        outcome = run_arm(
            arm, cases, bundle=bundle, router=router, cache=cache, search=search, steam=steam
        )
        reset = next_pacific_midnight(router.clock()).astimezone(UTC)
    print(outcome_line(arm, outcome, reset))
    if arm.injection:
        print(exposure_line(injection))
    return 0


def judge_line(run: JudgeRun) -> str:
    total = len(run.verdicts) + run.unanswered
    line = (
        f"Judged {total} items: {run.asked} asked, {run.cached} from the cache, {run.blank} "
        f"with no evidence (unsupported), {run.unanswered} unanswered"
    )
    if run.unanswered:
        line += "; run it again later for the rest"
    return line + "."


def _judge(wanted: str, *, key_number: int) -> int:
    names = [part.strip() for part in wanted.split(",") if part.strip()]
    unknown = [name for name in names if name not in ARMS]
    if unknown:
        raise ValueError(f"no arm {', '.join(unknown)}")
    require_frozen()  # the rubric is frozen with the datasets
    items = [i for name in names for case in load_arm(name).values() for i in judge_items(case)]
    if not items:
        raise ValueError(f"no stored claims in {', '.join(names)}: run --arm main first")
    _ask_decision(items, key_number=key_number)
    return 0


def _ask_decision(items: Sequence[JudgeItem], *, key_number: int = 0) -> DecisionJudgeRun:
    """Decision 1's verdicts through the eval cache, and a line on what it was asked."""
    settings = get_lab_settings()
    usage, key = _chosen_key(settings, key_number)
    model = load_model_config().candidates[DECISION_MODEL]
    with httpx2.Client() as http:
        limiter = RequestLimiter(model, state_path=usage, clock=_now)
        client = DecisionClient(key, http, limiter, model)
        run = decision_judge(items, client, cache=ReplayCache(EVALS_DATA / CACHE_FILE, "fill"))
    print(judge_line(run))
    if run.refused:
        codes = Counter(run.refused.values())
        print(f"Refused by Google: {', '.join(f'{c} {n}' for c, n in sorted(codes.items()))}.")
    return run


def _replayed_verdicts(arms: dict[str, dict[str, StoredCase]]) -> dict[str, bool] | None:
    """The judge's cached verdicts on the stored runs; None when it hasn't answered any."""
    items = [i for stored in arms.values() for case in stored.values() for i in judge_items(case)]
    run = recorded_verdicts(items, ReplayCache(EVALS_DATA / CACHE_FILE, "replay"))
    return run.verdicts if run.cached else None


def _main_items() -> list[JudgeItem]:
    items = [item for case in load_arm("main").values() for item in judge_items(case)]
    if not items:
        raise ValueError("no stored claims in the main arm: run `patchpulse-evals run --arm main`")
    return items


def _labels_on(items: Sequence[JudgeItem]) -> dict[str, JudgeLabel]:
    """Seif's labels on the stored run's claims, for the ones he read."""
    views = read_audit(AUDIT_PATH) if AUDIT_PATH.is_file() else []
    return labels_on(items, read_labels(LABELS_PATH), views)


def _decision_judge(*, check: bool) -> int:
    """ADR-025's judge test on the main arm's items Seif labelled."""
    main = _main_items()
    labels = _labels_on(main)
    if not labels:
        raise ValueError(
            f"none of the stored main run's claims has a label in {LABELS_PATH}: label the "
            "sample in the app first"
        )
    items = [item for item in main if item.item_id in labels]
    replay = ReplayCache(EVALS_DATA / CACHE_FILE, "replay")
    gemma = judge(items, ModelRouter(list(GEMMA_JUDGE_CHAIN), {}, replay, clock=_now)).verdicts
    if check:  # reads the stored runs and the eval cache; asks nothing
        version = decision_rubric_version()
        asked = [item for item in items if item.evidence]
        cached = sum(
            replay.get(DECISION_MODEL, decision_key(i, version)) is not None for i in asked
        )
        print(f"rubric-decision version {version}")
        print(f"labelled items in the main arm: {len(items)} of {len(read_labels(LABELS_PATH))}")
        print(f"Gemma's cached verdicts: {len(gemma)} of {len(items)}")
        todo = len(asked) - cached
        print(f"{DECISION_MODEL}: {cached} of {len(asked)} cached, {todo} requests to make")
        return 0
    run = _ask_decision(items)
    reason = why_no_verdict(run)
    if reason is not None:
        print(
            f"patchpulse-evals: no verdict: {reason}. The answers so far are cached. Run it again "
            "later (after midnight Pacific time for the quota); for a refusal, send Claude this "
            "line first.",
            file=sys.stderr,
        )
        return 1
    result = judge_test(labels, gemma, run.verdicts)
    DECISION_JUDGE_REPORT.parent.mkdir(parents=True, exist_ok=True)
    DECISION_JUDGE_REPORT.write_text(render_judge_test(result), encoding="utf-8", newline="\n")
    pair = result.paired
    print(
        f"decision {result.decision_agreement:.3f}, gemma {result.gemma_agreement:.3f}, "
        f"difference {pair.difference:+.3f} ({pair.low:+.3f} to {pair.high:+.3f}), n {result.n}, "
        f"left out {result.left_out}: "
        f"{'Switch' if result.switch else 'Stay'}"
    )
    return 0


def _label_sample() -> int:
    sample = calibration_sample(_main_items())
    path = export_audit(sample)
    counts = Counter(item.kind for item in sample.items)
    line = f"Exported {counts['citation']} citation and {counts['figure']} figure items to {path}"
    if sample.short:
        line += f" ({', '.join(f'{k} {n} short' for k, n in sorted(sample.short.items()))})"
    print(line + ". Label them in the labeling app's Judge audit mode.")
    return 0


def _agreement() -> JudgeAgreement | None:
    """The judge's agreement with Seif's labels, on its recorded verdicts; None before labels, or
    when none of the labelled claims is in the stored main run."""
    main = load_arm("main")
    labels = _labels_on([item for case in main.values() for item in judge_items(case)])
    if not labels:
        return None
    found = judge_agreement(labels, _replayed_verdicts({"main": main}) or {})
    return found if found.rows["overall"].n else None


def _kappa() -> int:
    agreement = _agreement()
    if agreement is None:
        raise ValueError(
            f"no judged claim with a label in {LABELS_PATH}: label the sample in the app first"
        )
    AGREEMENT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AGREEMENT_PATH.write_text(render_judge_agreement(agreement), encoding="utf-8", newline="\n")
    kappas = ", ".join(
        f"{name} {'-' if row.kappa is None else f'{row.kappa:.2f}'}"
        for name, row in agreement.rows.items()
    )
    print(f"Wrote {AGREEMENT_PATH}: {'passed' if agreement.passed else 'failed'} ({kappas}).")
    return 0


def _bundle(version: int, *, encoder_dir: Path) -> int:
    """Build eval bundle v<version> from local files (no database), pin it, print the upload."""
    # Here, not at the top: the encoder, the snapshot and the judgments are this command's only.
    import pandas as pd

    from patchpulse.evals.classification_suite import export_gold_test
    from patchpulse.evals.retrieval_suite import (
        QUERIES_PATH,
        export_pool,
        export_query_vectors,
    )
    from patchpulse.models.retrain_data import TEST_DIR
    from patchpulse.models.snapshot import load_snapshot
    from patchpulse.retrieval.embed import EmbeddingCache
    from patchpulse.retrieval.embedders import OnnxEmbedder
    from patchpulse.retrieval.judging import JUDGMENTS_PATH
    from patchpulse.retrieval.queries import load_queries

    settings = get_lab_settings()
    if settings.eval_bundle_key is None:
        raise ValueError(
            "no PP_EVAL_BUNDLE_KEY: run `patchpulse-evals keygen` and put the key in .env and "
            "in the EVAL_BUNDLE_KEY secret"
        )
    pinned = read_bundle_pin()
    if pinned is not None and version <= pinned.version:
        raise ValueError(
            f"eval bundle v{pinned.version} is pinned already (a release can't change): "
            f"build v{pinned.version + 1}"
        )
    frozen = require_frozen()  # the runs were recorded against these datasets
    pin = read_data_pin()
    load_pinned_bundle(pin)  # checks the data bundle's hash
    runs = {arm: runs_dir(arm) for arm in ("main", "injection")}
    for arm, folder in runs.items():
        if not any(folder.glob("*.json")):
            raise ValueError(f"no stored {arm} runs: run `patchpulse-evals run --arm {arm}` first")
    snapshot = load_snapshot(settings.data_dir)
    embedder = OnnxEmbedder(encoder_dir)
    pool = export_pool(
        snapshot,
        pd.read_csv(JUDGMENTS_PATH, dtype={"query_id": str}),
        EmbeddingCache.for_embedder(settings.data_dir, embedder),
    )
    sources = BundleSources(
        data_file=data_file(pin.data_version),
        data_version=pin.data_version,
        cache_file=EVALS_DATA / CACHE_FILE,
        runs=runs,
        pool=pool,
        query_vectors=export_query_vectors(load_queries(QUERIES_PATH), embedder),
        gold_test=export_gold_test(TEST_DIR, snapshot),
        commit=_commit(),
        frozen=frozen,
    )
    built = build_bundle(version, key=settings.eval_bundle_key.get_secret_value(), sources=sources)
    write_bundle_pin(version, built.sha256)
    counts = built.manifest["counts"]
    notes = (
        f"Data version {pin.data_version}: {counts['main']} golden runs, {counts['injection']} "
        f"injection runs, {counts['pool']} pool reviews ({pool.attrs['skipped']} skipped), "
        f"{counts['gold_test']} gold test reviews."
    )
    print(f"Wrote {built.path.as_posix()} (sha256 {built.sha256}); pinned in {THRESHOLDS_PATH}.")
    print("Upload it as the release asset:")
    print(
        f"gh release create eval-bundle-v{version} {built.path.as_posix()} "
        f'--title "Eval bundle v{version}" --notes "{notes}"'
    )
    return 0


def _smoke(bundle: Path, out: Path, *, qdrant_url: str, champion: Path) -> int:
    settings = get_lab_settings()
    if settings.eval_bundle_key is None:
        raise ValueError("no PP_EVAL_BUNDLE_KEY: the smoke can't open the eval bundle")
    pin = read_bundle_pin()
    if pin is None:
        raise ValueError(f"no eval bundle is pinned in {THRESHOLDS_PATH}: nothing to smoke")
    frozen = require_frozen()  # a PR can't score the runs against edited datasets (Final M1)
    folder = open_bundle(
        bundle, settings.eval_bundle_key.get_secret_value(), expected_sha256=pin.sha256
    )
    try:
        metrics = run_smoke(
            folder, commit=_commit(), frozen=frozen, qdrant_url=qdrant_url, champion_dir=champion
        )
    finally:
        shutil.rmtree(folder, ignore_errors=True)  # it holds review text
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics.to_json(), indent=2, sort_keys=True) + "\n",
                   encoding="utf-8", newline="\n")  # fmt: skip
    print(
        f"Smoke of bundle v{metrics.bundle_version}: {metrics.verdicts_right} verdicts right on "
        f"{len(metrics.levels)} incidents, {len(metrics.unreplayed)} unreplayed; "
        f"wrote {out}."
    )
    return 0


def _read_metrics(path: Path) -> SmokeMetrics:
    return SmokeMetrics.from_json(json.loads(path.read_text(encoding="utf-8")))


def _pin(thresholds: Path) -> int:
    pinned = read_bundle_pin(thresholds)
    print("none" if pinned is None else pinned.version)
    return 0


def _gate(pr: Path, base: Path | None, comment: Path, thresholds: Path) -> int:
    """By main's tolerances (`thresholds`); the comment names the ones the PR changes."""
    tolerances = read_thresholds(thresholds)
    own = read_thresholds() if THRESHOLDS_PATH.is_file() else tolerances
    baseline = _read_metrics(base) if base is not None and base.is_file() else None
    result = compare(_read_metrics(pr), baseline, tolerances)
    text = render_comment(result, changed_tolerances=changed_tolerances(own, tolerances))
    comment.parent.mkdir(parents=True, exist_ok=True)
    comment.write_text(text, encoding="utf-8", newline="\n")
    print(text.splitlines()[0].removeprefix("## "))
    return 0 if result.passed else 1


def _verdict_dates(out: Path, comment: Path, main: Path | None, workers: int) -> int:
    """By main's marks once it has them (`main`); the comment names what the PR changes in them."""
    require_frozen()
    own = read_marks()
    if own is None:
        raise ValueError(f"{THRESHOLDS_PATH} has no {KEY}: nothing to check the dates against")
    marks = (None if main is None else read_marks(main / THRESHOLDS_PATH.name)) or own
    began = time.monotonic()
    outcomes = replay_all(DATES_DIR, workers=workers)
    result = check(outcomes, marks)
    commit = _commit()
    text = render_verdict_comment(
        result,
        {g.appid: g.name for g in load_games(GAMES_FILE)},
        commit=commit,
        changed_marks=changed_marks(own, marks),
        changed_dates=main is not None and dates_changed(main / FROZEN_FILE.name),
    )
    for path, content in ((out, levels_file(outcomes, commit=commit)), (comment, text)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
    minutes = (time.monotonic() - began) / 60
    print(f"{text.splitlines()[0].removeprefix('## ')}, {len(outcomes)} dates, {minutes:.1f} min")
    return 0 if result.passed else 1


def _commit() -> str:
    """The checkout's commit, short; "unknown" without git."""
    git = shutil.which("git")
    if git is None:
        return "unknown"
    found = subprocess.run(  # noqa: S603 - a found executable, arguments from code
        [git, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    )
    return found.stdout.strip() or "unknown"


def _report(*, date: str | None, to_mlflow: bool) -> int:
    arms = {name: load_arm(name) for name in ("main", "a2", "a3", "a4")}
    arms = {name: stored for name, stored in arms.items() if stored}
    if "main" not in arms:
        raise ValueError("no stored main run: run `patchpulse-evals run --arm main` first")
    pin = read_data_pin()
    verdicts = _replayed_verdicts(arms)
    info = RunInfo(
        date=date or datetime.now(UTC).date().isoformat(),
        data_version=pin.data_version,
        scoring_version=SCORING_VERSION,
        prompt_version=PROMPT_VERSION,
        rubric_version=decision_rubric_version(),
        chains={name: ARMS[name].chain for name in arms},
        judge_chain=(DECISION_MODEL,) if verdicts else None,
        commit=_commit(),
    )
    agreement = _agreement()
    injected = load_arm("injection")
    injection = None
    if injected:
        cases = {case.id: case for case in load_injection_cases()}
        outcomes = [check_injection(cases[k], v) for k, v in sorted(injected.items())
                    if k in cases]  # fmt: skip
        injection = injection_metrics(outcomes)
    results = build_results(
        load_incidents(),
        arms,
        info,
        verdicts=verdicts,
        injection=injection,
        judge=None if agreement is None else agreement_estimates(agreement),
        judge_passed=None if agreement is None else agreement.passed,
    )
    markdown, document = write_report(results)
    print(f"Wrote {markdown} and {document}.")
    if to_mlflow:
        print(f"Logged to MLflow, run {log_eval_run(results, markdown)}.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="patchpulse-evals", description="Phase 6's evals on Seif's machine (no database)."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("data", help=f"fetch and pin the published data bundle ({DATA_PIN})")
    data.add_argument("--fetch", action="store_true", required=True, help="fetch it now")
    commands.add_parser("freeze", help=f"freeze the eval datasets ({FROZEN_FILE})")
    run = commands.add_parser("run", help="run an arm's cases through the eval cache")
    run.add_argument("--arm", choices=sorted(ARMS), required=True)
    run.add_argument("--cases", help="comma-separated incident ids (default: every incident)")
    run.add_argument("--mode", choices=("fill", "replay", "record"), default="fill",
                     help="fill: ask only what the cache lacks (default); replay: ask nothing; "
                          "record: ask everything again")  # fmt: skip
    run.add_argument(
        "--encoder-dir",
        type=Path,
        default=ENCODER_DIR,
        help=f"the pinned review encoder (default {ENCODER_DIR})",
    )
    judged = commands.add_parser("judge", help="judge the stored runs' citations and figures")
    judged.add_argument("--arms", default=JUDGED_ARMS,
                        help=f"comma-separated arms (default {JUDGED_ARMS})")  # fmt: skip
    for asking in (run, judged):
        asking.add_argument("--key", type=int, choices=range(5), default=0,
                            help="the Google key: 0 the project's own, which the nights share "
                                 "(default); 1 to 4 for KEY_PROJECT1 to 4")  # fmt: skip
    commands.add_parser("keygen", help="print a new eval bundle key (Seif runs it)")
    bundle = commands.add_parser("bundle", help="build, encrypt and pin the eval bundle")
    bundle.add_argument("--version", type=int, required=True, help="the bundle's version, N")
    bundle.add_argument(
        "--encoder-dir",
        type=Path,
        default=ENCODER_DIR,
        help=f"the pinned review encoder (default {ENCODER_DIR})",
    )
    pinned = commands.add_parser("pin", help="print the pinned eval bundle's version, or none")
    pinned.add_argument("--thresholds", type=Path, default=THRESHOLDS_PATH,
                        help=f"the file to read (default {THRESHOLDS_PATH})")  # fmt: skip
    smoke = commands.add_parser("smoke", help="every check from the pinned eval bundle (CI)")
    smoke.add_argument("--bundle", type=Path, required=True, help="the eval bundle file")
    smoke.add_argument("--out", type=Path, required=True, help="where to write the metrics JSON")
    smoke.add_argument("--qdrant-url", default=LOCAL_QDRANT,
                       help=f"a Qdrant for the pool (default {LOCAL_QDRANT})")  # fmt: skip
    smoke.add_argument("--champion", type=Path, default=CHAMPION_DIR,
                       help=f"the champion student (default {CHAMPION_DIR})")  # fmt: skip
    gate = commands.add_parser("gate", help="compare a PR's smoke metrics with main's baseline")
    gate.add_argument("--pr", type=Path, required=True, help="the PR's metrics JSON")
    gate.add_argument("--base", type=Path, help="main's baseline metrics JSON, if there is one")
    gate.add_argument("--thresholds", type=Path, default=THRESHOLDS_PATH,
                      help=f"main's thresholds file (default {THRESHOLDS_PATH})")  # fmt: skip
    gate.add_argument("--comment", type=Path, required=True, help="where to write the comment")
    dates = commands.add_parser("verdict-dates", help="the verdict rules on the frozen dates (CI)")
    dates.add_argument("--out", type=Path, required=True, help="where to write every date's level")
    dates.add_argument("--comment", type=Path, required=True, help="where to write the comment")
    dates.add_argument("--main", type=Path,
                       help="a folder with main's thresholds.yaml and frozen.sha256")  # fmt: skip
    dates.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                       help="processes (default: one a core, 4 at most)")  # fmt: skip
    decision = commands.add_parser(
        "decision-judge", help="ADR-025's test: Decision 1 against Gemma as judge (Seif runs it)"
    )
    decision.add_argument("--check", action="store_true", help="print what's cached; ask nothing")
    commands.add_parser("label-sample", help="draw and export the judge's calibration sample")
    commands.add_parser("kappa", help=f"the judge's agreement with Seif ({AGREEMENT_PATH})")
    said_cli.register(commands)
    report = commands.add_parser("report", help="write the eval report from the stored runs")
    report.add_argument("--date", help="the report's date (default: today, UTC)")
    report.add_argument("--mlflow", action="store_true", help="also log it to MLflow (DagsHub)")
    args = parser.parse_args(argv)
    configure_logging()
    try:
        if args.command == "data":
            pin = fetch_data(http_fetch(AGENT_DATA_URL))
            print(f"Data version {pin.data_version} pinned in {DATA_PIN}.")
            return 0
        if args.command == "judge":
            return _judge(args.arms, key_number=args.key)
        if args.command == "keygen":
            print(keygen())
            return 0
        if args.command == "bundle":
            return _bundle(args.version, encoder_dir=args.encoder_dir)
        if args.command == "smoke":
            return _smoke(args.bundle, args.out, qdrant_url=args.qdrant_url, champion=args.champion)
        if args.command == "pin":
            return _pin(args.thresholds)
        if args.command == "gate":
            return _gate(args.pr, args.base, args.comment, args.thresholds)
        if args.command == "verdict-dates":
            return _verdict_dates(args.out, args.comment, args.main, args.workers)
        if args.command == "decision-judge":
            return _decision_judge(check=args.check)
        if args.command == "said":
            return said_cli.run(args)
        if args.command == "label-sample":
            return _label_sample()
        if args.command == "kappa":
            return _kappa()
        if args.command == "report":
            return _report(date=args.date, to_mlflow=args.mlflow)
        if args.command == "freeze":
            digest = freeze()
            print(f"Frozen in {FROZEN_FILE} (sha256 {digest[:12]}).")
            return 0
        return _run(
            ARMS[args.arm],
            wanted=args.cases,
            mode=args.mode,
            encoder_dir=args.encoder_dir,
            key_number=args.key,
        )
    except ValueError as error:
        print(f"patchpulse-evals: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
