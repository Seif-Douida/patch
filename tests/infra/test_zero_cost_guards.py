"""$0 guardrails for the Bicep templates (ADR-017).

Compiles infra/main.bicep to ARM JSON and asserts every setting that keeps PatchPulse inside
Azure's permanent free tiers. Guard values must be literals in the Bicep modules, so a
parameterised value fails here instead of silently passing.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from patchpulse.monitoring.cost_guard import MAX_JOB_SECONDS
from patchpulse.pipeline.runner import BUNDLE_GRACE_S, NIGHT_RESERVE_S, NIGHT_SECONDS

MAIN_BICEP = Path(__file__).resolve().parents[2] / "infra" / "main.bicep"

# Every resource type the templates may create. Adding a type is a deliberate, reviewed change.
ALLOWED_TYPES = frozenset(
    {
        "microsoft.resources/deployments",
        "microsoft.operationalinsights/workspaces",
        "microsoft.insights/components",
        "microsoft.insights/actiongroups",  # ADR-017 option B
        "microsoft.insights/metricalerts",  # ADR-017 option B
        "microsoft.app/managedenvironments",
        "microsoft.app/containerapps",
        "microsoft.app/jobs",  # ADR-009
        "microsoft.sql/servers",
        "microsoft.sql/servers/databases",
        "microsoft.sql/servers/firewallrules",
        "microsoft.web/staticsites",
    }
)

_JSON_LITERAL = re.compile(r"^\[json\('(-?[0-9.]+)'\)\]$")

# The Container Apps free grant, per subscription per month; pp-api and the jobs share it.
GRANT_VCPU_SECONDS = 180_000
GRANT_GIB_SECONDS = 360_000
# What a month of nights may use at worst: Ask's daily cap below rests on it.
NIGHTS_VCPU_SECONDS = 60_000
# Ask's daily cap (ADR-017 amendment, 4 Nov 2026): the grant under cost-guard's 80% line, less a
# month of nights, the uptime pings to come (6,000) and deploys (1,000), over 30 days, at the
# measured ~49 vCPU-s an isolated question keeps pp-api up: 52.
ASK_DAILY_CAP_MAX = (GRANT_VCPU_SECONDS * 8 // 10 - NIGHTS_VCPU_SECONDS - 6_000 - 1_000) // 30 // 49
# Every job but the nightly stops here (ADR-009).
OTHER_JOBS_SECONDS = 2_700
# "What players say" once it's turned on: a big fall takes about 13 minutes to count.
SAID_MINUTES = 15
# A fixed minute and hour, every day or every other day (ADR-017 amendment, 4 Nov 2026): at most
# one run a day, whatever the timeout math assumes.
_AT_MOST_DAILY_CRON = re.compile(r"^[0-9]{1,2} [0-9]{1,2} (\*|\*/2) \* \*$")
_RUNS_A_MONTH = {"*": 31, "*/2": 16}  # at most: 31 days, or its odd ones
_TRIGGER_CONFIG = {
    "Schedule": "scheduleTriggerConfig",
    "Manual": "manualTriggerConfig",
    "Event": "eventTriggerConfig",
}


def bicep_build_command(main: Path) -> list[str] | None:
    """Command that compiles `main` to ARM JSON on stdout, or None when no compiler is installed."""
    bicep = shutil.which("bicep")
    if bicep:
        return [bicep, "build", str(main), "--stdout"]
    az = shutil.which("az")
    if az:
        return [az, "bicep", "build", "--file", str(main), "--stdout"]
    return None


def require_compiler(command: list[str] | None, *, ci: bool) -> list[str]:
    """Fail in CI (the guard must run there) but skip on a dev machine without Bicep."""
    if command is not None:
        return command
    if ci:
        pytest.fail("Bicep compiler not found in CI; the $0 guard must run.")
    pytest.skip("Bicep not installed locally (install Azure CLI, then run `az bicep install`).")


def literal_number(value: Any) -> float:
    """Read a number Bicep compiled either as a JSON number or as "[json('0.5')]"."""
    if isinstance(value, bool):
        raise AssertionError(f"expected a number, got {value!r}")
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str) and (match := _JSON_LITERAL.match(value)):
        return float(match.group(1))
    raise AssertionError(f"guard value must be a literal in Bicep, got {value!r}")


def gibibytes(memory: Any) -> float:
    match = re.fullmatch(r"([0-9.]+)Gi", memory) if isinstance(memory, str) else None
    if match is None:
        raise AssertionError(f"memory must be a literal like '2Gi', got {memory!r}")
    return float(match.group(1))


def trigger_config(job: dict[str, Any]) -> dict[str, Any]:
    config: dict[str, Any] = job["properties"]["configuration"]
    trigger: dict[str, Any] = config[_TRIGGER_CONFIG[config["triggerType"]]]
    return trigger


def iter_resources(template: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Yield every resource in an ARM template, descending into nested module deployments."""
    resources = template.get("resources", [])
    for resource in resources.values() if isinstance(resources, dict) else resources:
        yield resource
        nested = resource.get("properties", {}).get("template")
        if resource["type"].lower() == "microsoft.resources/deployments" and nested:
            yield from iter_resources(nested)


def of_type(resources: list[dict[str, Any]], resource_type: str) -> list[dict[str, Any]]:
    found = [r for r in resources if r["type"].lower() == resource_type]
    assert found, f"no {resource_type} in the template"
    return found


@pytest.fixture(scope="module")
def resources() -> list[dict[str, Any]]:
    command = require_compiler(bicep_build_command(MAIN_BICEP), ci=bool(os.environ.get("CI")))
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return list(iter_resources(json.loads(result.stdout)))


def test_only_allowlisted_resource_types(resources: list[dict[str, Any]]) -> None:
    unexpected = {r["type"] for r in resources if r["type"].lower() not in ALLOWED_TYPES}
    assert not unexpected, f"new resource types need an ADR and an allowlist entry: {unexpected}"


def test_sql_database_is_free_offer_that_pauses_when_exhausted(
    resources: list[dict[str, Any]],
) -> None:
    (database,) = of_type(resources, "microsoft.sql/servers/databases")
    props = database["properties"]
    assert props["useFreeLimit"] is True
    assert props["freeLimitExhaustionBehavior"] == "AutoPause"
    assert database["sku"]["name"] == "GP_S_Gen5"
    assert literal_number(database["sku"]["capacity"]) <= 2
    assert literal_number(props["minCapacity"]) == 0.5
    # Azure only allows the default delay (60 min) on a free database with AutoPause
    # (ProvisioningDisabled on 2026-09-28 with 15). Each wake costs >= 60 x 0.5 = 1,800 vCore-s.
    assert literal_number(props["autoPauseDelay"]) == 60
    assert literal_number(props["maxSizeBytes"]) <= 32 * 1024**3
    assert props["requestedBackupStorageRedundancy"] == "Local"
    assert props["zoneRedundant"] is False


def test_sql_firewall_rules_open_single_addresses_only(resources: list[dict[str, Any]]) -> None:
    for rule in of_type(resources, "microsoft.sql/servers/firewallrules"):
        props = rule["properties"]
        assert props["startIpAddress"] == props["endIpAddress"], rule["name"]


def test_log_analytics_daily_cap_fits_free_ingestion(resources: list[dict[str, Any]]) -> None:
    (workspace,) = of_type(resources, "microsoft.operationalinsights/workspaces")
    props = workspace["properties"]
    # A commitment tier (CapacityReservation) bills its reservation whatever the daily cap says.
    assert props["sku"]["name"] == "PerGB2018"
    assert "capacityReservationLevel" not in props["sku"]
    cap_gb = literal_number(props["workspaceCapping"]["dailyQuotaGb"])
    assert 0 < cap_gb <= 0.15
    assert cap_gb * 31 < 5  # 5 GB free ingestion per billing account per month
    assert literal_number(props["retentionInDays"]) <= 31


def test_container_apps_environment_is_consumption_only(resources: list[dict[str, Any]]) -> None:
    (environment,) = of_type(resources, "microsoft.app/managedenvironments")
    profiles = environment["properties"]["workloadProfiles"]
    assert [p["workloadProfileType"] for p in profiles] == ["Consumption"]
    assert environment["properties"]["zoneRedundant"] is False


def test_container_apps_scale_to_zero_with_capped_size(resources: list[dict[str, Any]]) -> None:
    for app in of_type(resources, "microsoft.app/containerapps"):
        template = app["properties"]["template"]
        assert literal_number(template["scale"]["minReplicas"]) == 0
        assert literal_number(template["scale"]["maxReplicas"]) <= 1
        # One revision at a time, of one container: two would run, and be metered, side by side.
        assert app["properties"]["configuration"]["activeRevisionsMode"] == "Single"
        assert len(template["containers"]) == 1
        for container in template["containers"]:
            assert literal_number(container["resources"]["cpu"]) <= 0.5
            assert container["resources"]["memory"] == "1Gi"


def test_jobs_have_capped_size_timeout_and_no_retries(resources: list[dict[str, Any]]) -> None:
    for job in of_type(resources, "microsoft.app/jobs"):
        config = job["properties"]["configuration"]
        # The cost guard counts no execution beyond MAX_JOB_SECONDS, the nightly's timeout.
        longest = MAX_JOB_SECONDS if job["name"] == "pp-nightly" else OTHER_JOBS_SECONDS
        assert literal_number(config["replicaTimeout"]) <= longest, job["name"]
        # A retry doubles a failed night's usage; the next night catches up instead (ADR-009).
        assert literal_number(config["replicaRetryLimit"]) == 0, job["name"]
        assert literal_number(trigger_config(job)["parallelism"]) == 1, job["name"]
        assert literal_number(trigger_config(job)["replicaCompletionCount"]) == 1, job["name"]
        assert len(job["properties"]["template"]["containers"]) == 1, job["name"]
        for container in job["properties"]["template"]["containers"]:
            assert literal_number(container["resources"]["cpu"]) <= 1, job["name"]
            assert gibibytes(container["resources"]["memory"]) <= 2, job["name"]


def test_jobs_run_only_on_a_schedule_or_by_hand(resources: list[dict[str, Any]]) -> None:
    # An event trigger scales out with its queue; nothing would bound how often it runs.
    for job in of_type(resources, "microsoft.app/jobs"):
        config = job["properties"]["configuration"]
        assert config["triggerType"] in {"Schedule", "Manual"}, job["name"]
        assert "eventTriggerConfig" not in config, job["name"]


@pytest.mark.parametrize(
    ("cron", "allowed"),
    [
        ("0 3 * * *", True),  # every day
        ("0 3 */2 * *", True),  # every other day (ADR-017 amendment, 4 Nov 2026)
        ("0 */12 * * *", False),  # twice a day
        ("0 3,15 * * *", False),
        ("*/30 3 * * *", False),
        ("0 3 */2,15 * *", False),
    ],
)
def test_the_schedule_rule_allows_at_most_one_run_a_day(cron: str, allowed: bool) -> None:
    assert bool(_AT_MOST_DAILY_CRON.match(cron)) is allowed


def most_runs_a_month(cron: str) -> int:
    match = _AT_MOST_DAILY_CRON.match(cron)
    assert match, f"{cron!r} runs more than daily"
    return _RUNS_A_MONTH[match[1]]


def test_a_night_this_long_may_not_run_every_day() -> None:
    # ADR-017 amendment, 27 Dec 2026: 60 minutes fit because the job runs every other day.
    assert most_runs_a_month("0 3 */2 * *") * NIGHT_SECONDS <= NIGHTS_VCPU_SECONDS
    assert most_runs_a_month("0 3 * * *") * NIGHT_SECONDS > GRANT_VCPU_SECONDS / 2


def test_scheduled_jobs_run_at_most_once_a_day(resources: list[dict[str, Any]]) -> None:
    scheduled = [
        job
        for job in of_type(resources, "microsoft.app/jobs")
        if job["properties"]["configuration"]["triggerType"] == "Schedule"
    ]
    assert scheduled, "expected the nightly job"
    for job in scheduled:
        cron = trigger_config(job)["cronExpression"]
        assert _AT_MOST_DAILY_CRON.match(cron), f"{job['name']}: {cron!r} runs more than daily"


def test_worst_case_scheduled_job_usage_is_under_half_the_grant(
    resources: list[dict[str, Any]],
) -> None:
    # Every scheduled run of the longest month hits its timeout.
    vcpu_seconds = gib_seconds = 0.0
    for job in of_type(resources, "microsoft.app/jobs"):
        config = job["properties"]["configuration"]
        if config["triggerType"] != "Schedule":
            continue
        runs = most_runs_a_month(trigger_config(job)["cronExpression"])
        month = runs * literal_number(config["replicaTimeout"])
        for container in job["properties"]["template"]["containers"]:
            vcpu_seconds += month * literal_number(container["resources"]["cpu"])
            gib_seconds += month * gibibytes(container["resources"]["memory"])

    assert vcpu_seconds <= GRANT_VCPU_SECONDS / 2
    assert gib_seconds <= GRANT_GIB_SECONDS / 2
    assert vcpu_seconds <= NIGHTS_VCPU_SECONDS  # what Ask's cap leaves for the nights


def test_job_credentials_come_from_container_app_secrets(resources: list[dict[str, Any]]) -> None:
    for job in of_type(resources, "microsoft.app/jobs"):
        for container in job["properties"]["template"]["containers"]:
            for variable in container.get("env", []):
                if re.search(r"PASSWORD|SALT|_KEY|QDRANT|GEMINI", variable["name"]):
                    assert "secretRef" in variable, f"{job['name']}: {variable['name']}"
                    assert "value" not in variable, f"{job['name']}: {variable['name']}"
    # Phase 3 (design D5): the Qdrant server's URL is a secret too; with the key, it's the
    # cluster's only door.
    (nightly,) = [j for j in of_type(resources, "microsoft.app/jobs") if j["name"] == "pp-nightly"]
    (container,) = nightly["properties"]["template"]["containers"]
    env = {variable["name"]: variable for variable in container["env"]}
    assert env["PP_QDRANT_URL"]["secretRef"] == "qdrant-url"
    assert env["PP_QDRANT_API_KEY"]["secretRef"] == "qdrant-api-key"
    # Phase 5 (design D8): the free-tier Gemini key for the nightly reports, and Langfuse's keys
    # for their traces (Task 18; the host isn't a secret).
    assert env["PP_GEMINI_API_KEY"]["secretRef"] == "gemini-api-key"
    assert env["PP_LANGFUSE_PUBLIC_KEY"]["secretRef"] == "langfuse-public-key"
    assert env["PP_LANGFUSE_SECRET_KEY"]["secretRef"] == "langfuse-secret-key"
    assert env["PP_LANGFUSE_HOST"]["value"] == "https://cloud.langfuse.com"


def test_nightly_job_publishes_with_the_github_app(resources: list[dict[str, Any]]) -> None:
    # ADR-018: the key reaches the job only as a Container Apps secret; --publish makes a missing
    # setting fail the night instead of skipping the publish.
    (nightly,) = [j for j in of_type(resources, "microsoft.app/jobs") if j["name"] == "pp-nightly"]
    (container,) = nightly["properties"]["template"]["containers"]
    assert container["args"] == ["nightly", "--publish"]
    env = {variable["name"]: variable for variable in container["env"]}
    assert "secretRef" in env["PP_GITHUB_APP_PRIVATE_KEY"]
    assert env["PP_GITHUB_REPOSITORY"]["value"] == "Seif-Douida/patch"
    assert "PP_GITHUB_APP_ID" in env


def test_nightly_job_has_the_score_budget(resources: list[dict[str, Any]]) -> None:
    # Design D8: 5 minutes of scoring while the backfill runs keeps a night well inside its
    # timeout, with up to 5 more for one Steam rate-limit pause (ingest/http.py).
    (nightly,) = [j for j in of_type(resources, "microsoft.app/jobs") if j["name"] == "pp-nightly"]
    (container,) = nightly["properties"]["template"]["containers"]
    env = {variable["name"]: variable.get("value") for variable in container["env"]}
    assert env["PP_SCORE_BUDGET_MINUTES"] == "5"
    minutes = int(env["PP_BACKFILL_BUDGET_MINUTES"]) + int(env["PP_SCORE_BUDGET_MINUTES"]) + 5
    assert minutes * 60 <= literal_number(nightly["properties"]["configuration"]["replicaTimeout"])


def nightly_env(resources: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    (nightly,) = [j for j in of_type(resources, "microsoft.app/jobs") if j["name"] == "pp-nightly"]
    (container,) = nightly["properties"]["template"]["containers"]
    return nightly, {variable["name"]: variable.get("value") for variable in container["env"]}


def test_nightly_job_has_the_index_budget(resources: list[dict[str, Any]]) -> None:
    # Design D5: the index stage syncs Qdrant within 5 minutes; what's left waits a night.
    _, env = nightly_env(resources)
    assert env["PP_INDEX_BUDGET_MINUTES"] == "5"


def test_nightly_job_has_the_effects_budget(resources: list[dict[str, Any]]) -> None:
    # Phase 4 design D10: the effects stage estimates within 2 minutes; what's left waits a night.
    _, env = nightly_env(resources)
    assert env["PP_EFFECTS_BUDGET_MINUTES"] == "2"


def test_the_runner_ends_the_night_before_the_job_timeout(resources: list[dict[str, Any]]) -> None:
    # The runner's night deadline (budgeted stages stop at NIGHT_SECONDS - NIGHT_RESERVE_S) is only
    # safe if it knows the timeout Azure kills the job at.
    nightly, _ = nightly_env(resources)
    assert literal_number(nightly["properties"]["configuration"]["replicaTimeout"]) == NIGHT_SECONDS
    assert NIGHT_RESERVE_S >= 8 * 60
    # The index's last batch and reconciliation (110 s with 12 games) must not cost the bundle.
    assert BUNDLE_GRACE_S >= 180


def test_stage_budgets_leave_time_for_the_rest(resources: list[dict[str, Any]]) -> None:
    # Design D9: backfill, scoring, indexing, the effects and the reports leave at least 8 of the
    # job's minutes for the incremental stages, dbt, the reconciliation and the export.
    nightly, env = nightly_env(resources)
    budgets = sum(
        int(env[name])
        for name in (
            "PP_BACKFILL_BUDGET_MINUTES",
            "PP_SCORE_BUDGET_MINUTES",
            "PP_INDEX_BUDGET_MINUTES",
            "PP_EFFECTS_BUDGET_MINUTES",
            "PP_REPORTS_BUDGET_MINUTES",
            # Phase 7 (design D1): the spot-check, the online evals and the weekly drift check.
            "PP_SPOTCHECK_BUDGET_MINUTES",
            "PP_ONLINE_EVAL_BUDGET_MINUTES",
            "PP_MONITOR_BUDGET_MINUTES",
        )
    )
    timeout_minutes = literal_number(nightly["properties"]["configuration"]["replicaTimeout"]) / 60
    # "What players say" is off (0) until its first real sections are read; its time is kept.
    said = max(int(env["PP_SAID_BUDGET_MINUTES"]), SAID_MINUTES)
    assert budgets + said <= timeout_minutes - 8


def test_metric_alerts_stay_inside_the_free_time_series(resources: list[dict[str, Any]]) -> None:
    # The first 10 monitored metric time series a month are free. One resource, one metric and no
    # dimension split is one time series; a dimension would multiply them.
    series = 0
    for alert in of_type(resources, "microsoft.insights/metricalerts"):
        properties = alert["properties"]
        assert len(properties["scopes"]) == 1, alert["name"]
        criteria = properties["criteria"]["allOf"]
        for criterion in criteria:
            assert not criterion.get("dimensions"), alert["name"]
        series += len(criteria)
    assert series <= 10


def test_action_groups_only_send_email(resources: list[dict[str, Any]]) -> None:
    # SMS and voice calls are billed from the first one; email is free up to 1,000 a month.
    for group in of_type(resources, "microsoft.insights/actiongroups"):
        receivers = {
            name
            for name, value in group["properties"].items()
            if name.endswith("Receivers") and value
        }
        assert receivers == {"emailReceivers"}, group["name"]


def test_backup_alert_matches_the_cost_guard_burn_rate_rule(
    resources: list[dict[str, Any]],
) -> None:
    # cost-guard runs only every few hours (measured 2026-10-05), so Azure itself watches the same
    # rule and emails: a pp-api replica up for 45 of the last 60 minutes (max 1 replica).
    (alert,) = of_type(resources, "microsoft.insights/metricalerts")
    properties = alert["properties"]
    (criterion,) = properties["criteria"]["allOf"]
    assert criterion["metricName"] == "Replicas"
    assert criterion["timeAggregation"] == "Average"
    assert criterion["operator"] == "GreaterThanOrEqual"
    assert literal_number(criterion["threshold"]) == 0.75
    assert properties["windowSize"] == "PT1H"
    assert properties["enabled"] is True
    assert properties["actions"], "the alert must notify someone"


def test_static_web_app_is_free_plan(resources: list[dict[str, Any]]) -> None:
    (site,) = of_type(resources, "microsoft.web/staticsites")
    assert site["sku"]["name"] == "Free"


def test_literal_number_reads_bicep_decimal_expressions() -> None:
    assert literal_number("[json('0.15')]") == 0.15
    assert literal_number(2) == 2.0


def test_gibibytes_reads_literal_memory_only() -> None:
    assert gibibytes("2Gi") == 2.0
    assert gibibytes("0.5Gi") == 0.5
    with pytest.raises(AssertionError, match="literal"):
        gibibytes("[parameters('memory')]")


def test_literal_number_rejects_parameterised_guard_values() -> None:
    with pytest.raises(AssertionError, match="literal"):
        literal_number("[parameters('minReplicas')]")


def test_missing_compiler_fails_in_ci_and_skips_locally() -> None:
    with pytest.raises(pytest.fail.Exception):
        require_compiler(None, ci=True)
    with pytest.raises(pytest.skip.Exception):
        require_compiler(None, ci=False)


def test_nightly_job_has_the_reports_budget(resources: list[dict[str, Any]]) -> None:
    # Phase 5 design D10: the reports stage writes the due reports within 3 minutes, newest first;
    # what's left waits a night. The refill is over, so backfill gives up 5 of its 25 minutes.
    _, env = nightly_env(resources)
    assert env["PP_REPORTS_BUDGET_MINUTES"] == "3"
    assert env["PP_BACKFILL_BUDGET_MINUTES"] == "10"  # Phase 7: 20 to 10 (design D1)


def api_app(resources: list[dict[str, Any]]) -> dict[str, Any]:
    (api,) = [a for a in of_type(resources, "microsoft.app/containerapps") if a["name"] == "pp-api"]
    return api


def test_api_scales_down_after_a_minute(resources: list[dict[str, Any]]) -> None:
    # Phase 5 design D9: a question that wakes pp-api keeps it up for the scale-down wait plus the
    # answer; a minute instead of the default five makes an isolated question about 2
    # replica-minutes instead of 6 (and the uptime pings cheaper). Size and replicas unchanged.
    scale = api_app(resources)["properties"]["template"]["scale"]
    assert literal_number(scale["cooldownPeriod"]) == 60
    assert literal_number(scale["minReplicas"]) == 0
    assert literal_number(scale["maxReplicas"]) == 1


def test_api_credentials_come_from_container_app_secrets(resources: list[dict[str, Any]]) -> None:
    # Phase 5: Ask's Gemini key, the Qdrant cluster (search and the limits' counters) and
    # Langfuse's keys (Ask's traces).
    api = api_app(resources)
    (container,) = api["properties"]["template"]["containers"]
    env = {variable["name"]: variable for variable in container["env"]}
    for name, secret in (
        ("PP_GEMINI_API_KEY", "gemini-api-key"),
        ("PP_QDRANT_URL", "qdrant-url"),
        ("PP_QDRANT_API_KEY", "qdrant-api-key"),
        ("PP_LANGFUSE_PUBLIC_KEY", "langfuse-public-key"),
        ("PP_LANGFUSE_SECRET_KEY", "langfuse-secret-key"),
    ):
        assert env[name] == {"name": name, "secretRef": secret}
    assert env["PP_LANGFUSE_HOST"]["value"] == "https://cloud.langfuse.com"
    for name, variable in env.items():
        if re.search(r"KEY|QDRANT|PASSWORD|SECRET", name):
            assert "value" not in variable, name
    assert 1 <= int(env["PP_ASK_DAILY_CAP"]["value"]) <= ASK_DAILY_CAP_MAX
    assert "PP_SITE_ORIGIN" in env
    # Browsers may call it from the site only; Ask posts JSON.
    cors = api["properties"]["configuration"]["ingress"]["corsPolicy"]
    assert cors["allowedMethods"] == ["GET", "POST"]
    assert cors["allowedHeaders"] == ["Content-Type"]
    assert len(cors["allowedOrigins"]) == 1


def test_the_api_allows_the_sites_own_domain(resources: list[dict[str, Any]]) -> None:
    # The site's address is its custom domain, set as pp-web's default in the portal so the
    # generated *.azurestaticapps.net address redirects to it: browsers only ever call from there.
    deployments = of_type(resources, "microsoft.resources/deployments")
    (deployment,) = [r for r in deployments if r["name"] == "containerapps"]
    origin = deployment["properties"]["parameters"]["allowedOrigin"]
    assert origin == {"value": "https://patchpulse.seifdouida.me"}


def test_api_holds_only_the_ask_key_of_the_cluster(resources: list[dict[str, Any]]) -> None:
    # The review's I4: pp-api is public, so its Qdrant key reads the review index and writes Ask's
    # counters only (Seif's restricted key, checked on the cluster 26 Oct); pp-nightly keeps the
    # read-write key its index stage needs.
    nightly, _ = nightly_env(resources)
    secrets = {
        "pp-api": api_app(resources)["properties"]["configuration"]["secrets"],
        "pp-nightly": nightly["properties"]["configuration"]["secrets"],
    }
    keys = {app: next(s["value"] for s in found if s["name"] == "qdrant-api-key")
            for app, found in secrets.items()}  # fmt: skip
    assert keys == {
        "pp-api": "[parameters('qdrantAskApiKey')]",
        "pp-nightly": "[parameters('qdrantApiKey')]",
    }


def test_the_teacher_server_reaches_the_nightly_only(resources: list[dict[str, Any]]) -> None:
    # ADR-020, amended 19 Nov: the spot-check and the online judge ask the friend's server first.
    # Its address is as secret as its key, and no other app or job gets either.
    nightly, _ = nightly_env(resources)
    secrets = {s["name"]: s["value"] for s in nightly["properties"]["configuration"]["secrets"]}
    assert secrets["llm-server-url"] == "[parameters('llmServerUrl')]"
    assert secrets["llm-server-key"] == "[parameters('llmServerKey')]"
    (container,) = nightly["properties"]["template"]["containers"]
    env = {variable["name"]: variable for variable in container["env"]}
    assert env["PP_LLM_SERVER_URL"] == {"name": "PP_LLM_SERVER_URL", "secretRef": "llm-server-url"}
    assert env["PP_LLM_SERVER_KEY"] == {"name": "PP_LLM_SERVER_KEY", "secretRef": "llm-server-key"}
    jobs = [j for j in of_type(resources, "microsoft.app/jobs") if j["name"] != "pp-nightly"]
    for other in [api_app(resources), *jobs]:
        names = {s["name"] for s in other["properties"]["configuration"].get("secrets", [])}
        assert not names & {"llm-server-url", "llm-server-key"}, other["name"]
        for box in other["properties"]["template"]["containers"]:
            variables = [variable["name"] for variable in box.get("env", [])]
            assert not [v for v in variables if v.startswith("PP_LLM_SERVER")], other["name"]


def retrain_job(resources: list[dict[str, Any]]) -> dict[str, Any]:
    (job,) = [j for j in of_type(resources, "microsoft.app/jobs") if j["name"] == "pp-retrain"]
    return job


def test_the_retrain_job_is_manual_capped_and_never_retried(
    resources: list[dict[str, Any]],
) -> None:
    # Phase 7 (design D5): retrain.yml starts it; six S0 trainings fit well inside 45 min
    # (the spec's 60 would pass cost-guard's 2,700 s cap on every execution).
    job = retrain_job(resources)
    config = job["properties"]["configuration"]
    assert config["triggerType"] == "Manual"
    assert literal_number(config["replicaTimeout"]) == 2700
    assert literal_number(config["replicaRetryLimit"]) == 0
    (container,) = job["properties"]["template"]["containers"]
    assert container["args"] == ["retrain"]
    assert literal_number(container["resources"]["cpu"]) == 1
    assert gibibytes(container["resources"]["memory"]) == 2


def test_the_retrain_credentials_come_from_secrets(resources: list[dict[str, Any]]) -> None:
    job = retrain_job(resources)
    secrets = {s["name"]: s["value"] for s in job["properties"]["configuration"]["secrets"]}
    assert secrets == {
        "writer-password": "[parameters('sqlWriterPassword')]",
        "dagshub-token": "[parameters('dagshubToken')]",
    }
    (container,) = job["properties"]["template"]["containers"]
    env = {variable["name"]: variable for variable in container["env"]}
    assert env["PP_DB_USER"]["value"] == "pp_writer"
    assert env["PP_DB_PASSWORD"]["secretRef"] == "writer-password"
    assert env["MLFLOW_TRACKING_PASSWORD"]["secretRef"] == "dagshub-token"
    assert env["MLFLOW_TRACKING_URI"]["value"] == "[parameters('mlflowTrackingUri')]"
    assert env["MLFLOW_TRACKING_USERNAME"]["value"] == "[parameters('mlflowTrackingUsername')]"
    assert env["PP_MODEL_DIR"]["value"] == "/app/model"
    # The DagsHub token writes to the registry: pp-retrain only (design D5), never the nightly.
    for other in of_type(resources, "microsoft.app/jobs"):
        if other["name"] != "pp-retrain":
            names = {s["name"] for s in other["properties"]["configuration"].get("secrets", [])}
            assert "dagshub-token" not in names, other["name"]


def test_the_connection_string_is_a_container_app_secret(resources: list[dict[str, Any]]) -> None:
    # Phase 7 (design D8): App Insights on pp-api, workspace-based, so what it ingests counts
    # against the capped Log Analytics workspace, not a cap of its own.
    (insights,) = of_type(resources, "microsoft.insights/components")
    assert insights["name"] == "appi-patchpulse"
    assert insights["properties"]["IngestionMode"] == "LogAnalytics"
    assert "workspaces" in insights["properties"]["WorkspaceResourceId"]
    api = api_app(resources)
    secrets = {s["name"]: s["value"] for s in api["properties"]["configuration"]["secrets"]}
    assert "appinsights-connection-string" in secrets
    assert "ConnectionString" in secrets["appinsights-connection-string"]
    (container,) = api["properties"]["template"]["containers"]
    env = {variable["name"]: variable for variable in container["env"]}
    assert env["APPLICATIONINSIGHTS_CONNECTION_STRING"] == {
        "name": "APPLICATIONINSIGHTS_CONNECTION_STRING",
        "secretRef": "appinsights-connection-string",
    }
    # The jobs don't send to it: their console logs already reach the workspace.
    for job in of_type(resources, "microsoft.app/jobs"):
        names = {s["name"] for s in job["properties"]["configuration"].get("secrets", [])}
        assert "appinsights-connection-string" not in names, job["name"]
