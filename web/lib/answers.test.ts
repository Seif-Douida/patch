import { describe, expect, it } from "vitest";

import {
  type DataInputs,
  dataAnswer,
  modelAnswer,
  openRuleIds,
  reportsAnswer,
  retrainSentence,
  reviewsAnswer,
  staleHours,
} from "./answers";
import { driftShare } from "./monitoring";
import type { AlertRule, AgreementWeek, DriftSection, MonitoringFile, OnlineNight } from "./types";

// Copied from config/alerts.yaml: the ids, titles and thresholds these tests touch.
const RULES: AlertRule[] = [
  ["nightly_failed", "pipeline failed: nightly", null],
  ["basic_reports", "Basic reports published", null],
  ["drift_language", "drift: language mix", 0.3557],
  ["drift_length", "drift: text length", 0.3538],
  ["drift_embedding", "drift: embeddings", 0.9009],
  ["drift_aspects", "drift: aspect shares", 26.23],
  ["drift_confidence", "drift: confidence", 6.369],
  ["agreement_dropped", "teacher-student agreement dropped", 0.05],
  ["teacher_unavailable", "teacher unavailable", 7],
  ["verifier_dropped", "verifier pass rate dropped", 0.8],
  ["data_stale", "data stale", 60],
].map(([id, title, threshold]) => ({
  id: id as string,
  title: title as string,
  label: (id as string).startsWith("drift_") ? "drift" : "alert",
  threshold: threshold as number | null,
  meaning: "",
}));

function rule(id: string): AlertRule {
  const found = RULES.find((r) => r.id === id);
  if (found === undefined) throw new Error(`no rule ${id}`);
  return found;
}

/** The sections with the one at `index` changed. */
function replaced(sections: DriftSection[], index: number, change: Partial<DriftSection>) {
  return sections.map((section, i) => (i === index ? { ...section, ...change } : section));
}

const GENERATED = "2026-12-05T03:00:00Z";

function file(overrides: Partial<MonitoringFile> = {}): MonitoringFile {
  return {
    schema_version: 1,
    generated_at: GENERATED,
    pipeline: [],
    freshness: { last_success: null, age_hours: null },
    data_quality: [],
    drift: [],
    agreement: { reference: null, threshold: null, weeks: [] },
    online: { nights: [] },
    retrain: { last_request: null, last_decision: null },
    rules: RULES,
    champion: null,
    ...overrides,
  };
}

function run(run_id: number, status: string) {
  return { run_id, started_at: null, status, duration_s: null, stages_s: {} };
}

function inputs(overrides: Partial<DataInputs> = {}): DataInputs {
  return {
    runs: [run(40, "failed"), run(41, "succeeded")],
    generatedAt: GENERATED,
    dataVersion: 42,
    staleHours: 60,
    open: [],
    ...overrides,
  };
}

function hoursAfter(hours: number): Date {
  return new Date(Date.parse(GENERATED) + hours * 3_600_000);
}

const FIRST = "The last night ran on 5 Dec 2026 and published this page.";
const STALE = "Nothing new since 5 Dec 2026; nights run every other day.";

describe("dataAnswer", () => {
  it("data_yes_counts_the_nights_before_it", () => {
    expect(dataAnswer(inputs(), null)).toEqual({
      answer: "yes",
      line: `${FIRST} 1 of the 2 nights before it succeeded.`,
    });
  });

  it("data_yes_when_all_succeeded", () => {
    const runs = [run(40, "succeeded"), run(41, "succeeded")];
    expect(dataAnswer(inputs({ runs }), null)).toEqual({
      answer: "yes",
      line: `${FIRST} All 2 nights before it succeeded.`,
    });
  });

  it("the_publishing_night_is_not_counted_before_itself", () => {
    const runs = [run(41, "succeeded"), run(42, "succeeded")];
    expect(dataAnswer(inputs({ runs }), null)).toEqual({
      answer: "yes",
      line: `${FIRST} The night before it succeeded.`,
    });
  });

  it("data_no_when_the_browser_finds_it_stale", () => {
    expect(dataAnswer(inputs(), hoursAfter(61))).toEqual({ answer: "no", line: STALE });
    expect(dataAnswer(inputs(), hoursAfter(59)).answer).toBe("yes");
  });

  it("data_no_when_a_night_failed", () => {
    expect(dataAnswer(inputs({ open: ["nightly_failed"] }), null)).toEqual({
      answer: "no",
      line: "A night failed; its issue is open below.",
    });
  });

  it("a_stale_issue_forces_no", () => {
    expect(dataAnswer(inputs({ open: ["data_stale"] }), null)).toEqual({
      answer: "no",
      line: STALE,
    });
  });

  it("a_clock_behind_the_data_still_says_yes", () => {
    // Review Focus 4: a visitor's clock behind the data's time is no reason to say "No".
    expect(dataAnswer(inputs(), hoursAfter(-5)).answer).toBe("yes");
  });

  it("stale_hours_default_to_sixty", () => {
    expect(staleHours(RULES.filter((rule) => rule.id !== "data_stale"))).toBe(60);
    expect(staleHours([{ ...rule("data_stale"), threshold: 48 }])).toBe(48);
  });
});

const METRICS: [string, string][] = [
  ["drift_language", "language_psi"],
  ["drift_length", "length_psi"],
  ["drift_embedding", "embedding_auc"],
  ["drift_aspects", "aspect_max_change"],
  ["drift_confidence", "uncertain_change"],
];
const UNDER = [0.085, 0.039, 0.672, 10.8, 1.53];

function drift(values: number[], end = "2026-11-30"): DriftSection[] {
  return METRICS.map(([id, metric], i) => {
    const value = values[i] ?? 0;
    return {
      rule: id,
      metric,
      threshold: rule(id).threshold,
      points: [
        { window_end: "2026-11-24", value: value / 2, drill: false },
        { window_end: end, value, drill: false },
      ],
    };
  });
}

describe("reviewsAnswer", () => {
  const YES = {
    answer: "yes",
    line: "In the week to 30 Nov 2026, all five checks were under their alert lines; the closest was Overall wording, at 43% of the way.",
  };

  it("reviews_yes_names_the_closest_check", () => {
    expect(reviewsAnswer(file({ drift: drift(UNDER) }), [])).toEqual(YES);
  });

  it("drill_weeks_are_ignored", () => {
    const sections = drift(UNDER).map((section, i) =>
      i === 0
        ? {
            ...section,
            points: [...section.points, { window_end: "2026-11-30", value: 3.5, drill: true }],
          }
        : section,
    );
    expect(reviewsAnswer(file({ drift: sections }), [])).toEqual(YES);
  });

  it("negative_unsure_calls_count_as_zero", () => {
    expect(driftShare("uncertain_change", -1.2, 6.369)).toBe(0);
  });

  it("reviews_no_names_the_checks_over_their_line", () => {
    const both = drift([0.4, 0.039, 0.95, 10.8, 1.53]);
    expect(reviewsAnswer(file({ drift: both }), [])).toEqual({
      answer: "no",
      line: "In the week to 30 Nov 2026, Languages and Overall wording crossed their alert line.",
    });
    const one = drift([0.4, 0.039, 0.672, 10.8, 1.53]);
    expect(reviewsAnswer(file({ drift: one }), []).line).toBe(
      "In the week to 30 Nov 2026, Languages crossed its alert line.",
    );
  });

  it("a_drift_issue_forces_no", () => {
    expect(reviewsAnswer(file({ drift: drift(UNDER) }), ["drift_length"])).toEqual({
      answer: "no",
      line: "A drift issue is open.",
    });
  });

  it("reviews_cant_tell_without_a_week", () => {
    const sections = drift(UNDER).map((section) => ({
      ...section,
      points: [{ window_end: "2026-11-30", value: 3.5, drill: true }],
    }));
    expect(reviewsAnswer(file({ drift: sections }), [])).toEqual({
      answer: "unknown",
      line: "No weekly check yet.",
    });
  });

  it("reviews_cant_tell_without_every_line", () => {
    const sections = replaced(drift(UNDER), 3, { threshold: null });
    expect(reviewsAnswer(file({ drift: sections }), [])).toEqual({
      answer: "unknown",
      line: "Not every check has an alert line yet.",
    });
  });

  it("a_check_missing_the_latest_week_uses_its_own", () => {
    // Review Focus 5: Review length's latest week is a week older than the others'.
    const sections = replaced(drift(UNDER), 1, {
      points: [{ window_end: "2026-11-24", value: 0.4, drill: false }],
    });
    expect(reviewsAnswer(file({ drift: sections }), [])).toEqual({
      answer: "no",
      line: "In the week to 30 Nov 2026, Review length crossed its alert line.",
    });
  });

  it("an_old_week_cant_tell", () => {
    // Weekly checks can stop while the nights go on: a "Yes" doesn't rest on a week this old.
    const old = drift(UNDER).map((section) => ({
      ...section,
      points: section.points.map((point, i) => ({
        ...point,
        window_end: i === 0 ? "2026-11-08" : "2026-11-15",
      })),
    }));
    expect(reviewsAnswer(file({ drift: old }), [])).toEqual({
      answer: "unknown",
      line: "No week has been checked since 15 Nov 2026.",
    });
  });

  it("an_issue_matching_no_rule_changes_no_answer", () => {
    // Review Focus 1: drill issues and issues opened by hand match no rule.
    const alert = (title: string) => ({
      number: 1,
      title,
      label: "drift" as const,
      opened_at: "2026-11-30T03:00:00Z",
    });
    expect(
      openRuleIds([alert("[drill] drift: language mix"), alert("dashboard note")], RULES),
    ).toEqual([]);
    expect(openRuleIds([alert("drift: language mix")], RULES)).toEqual(["drift_language"]);
  });
});

function week(window_end: string, value: number, lo: number, hi: number, n: number): AgreementWeek {
  return { window_end, value, lo, hi, n };
}

const EARLIER = week("2026-11-24", 0.5004, 0.4203, 0.5751, 280);
const WEEKS = [EARLIER, week("2026-11-30", 0.474, 0.289, 0.591, 40)];
const KEPT: MonitoringFile["retrain"] = {
  last_request: { date: "2026-12-01", reason: "monthly" },
  last_decision: { date: "2026-12-01", decision: "keep", recent_gain: -0.004, n: 812 },
};
const KEPT_LINE = "Retrained on 1 Dec 2026; the current model was kept.";

function model(weeks = WEEKS, reference: number | null = 0.5518): MonitoringFile {
  return file({ agreement: { reference, threshold: 0.05, weeks }, retrain: KEPT });
}

describe("modelAnswer", () => {
  it("model_yes_states_the_count", () => {
    expect(modelAnswer(model(), [])).toEqual({
      answer: "yes",
      line: `No clear drop in the week to 30 Nov 2026 (40 reviews checked). ${KEPT_LINE}`,
    });
  });

  it("model_no_when_the_range_is_under_the_line", () => {
    const weeks = [EARLIER, week("2026-11-30", 0.42, 0.35, 0.49, 40)];
    expect(modelAnswer(model(weeks), [])).toEqual({
      answer: "no",
      line: `Agreement dropped in the week to 30 Nov 2026: 0.42 against 0.55 when it was trained. ${KEPT_LINE}`,
    });
  });

  it("an_agreement_issue_forces_no", () => {
    expect(modelAnswer(model(), ["agreement_dropped"])).toEqual({
      answer: "no",
      line: `An agreement issue is open. ${KEPT_LINE}`,
    });
  });

  it("a_teacher_outage_cant_tell", () => {
    expect(modelAnswer(model(), ["teacher_unavailable"])).toEqual({
      answer: "unknown",
      line: `No week has been checked since 30 Nov 2026. ${KEPT_LINE}`,
    });
  });

  it("an_old_week_cant_tell", () => {
    const weeks = [week("2026-11-15", 0.474, 0.289, 0.591, 40)];
    expect(modelAnswer(model(weeks), [])).toEqual({
      answer: "unknown",
      line: `No week has been checked since 15 Nov 2026. ${KEPT_LINE}`,
    });
  });

  it("no_week_yet", () => {
    expect(modelAnswer(file(), [])).toEqual({
      answer: "unknown",
      line: "No week has been checked yet. No retrain yet.",
    });
  });

  it("another_labellers_latest_week_cant_tell", () => {
    // ADR-025: a week labelled by another model than the reference's is never compared with it.
    const weeks = [{ ...week("2026-11-30", 0.42, 0.35, 0.49, 40), labeller: "gemma-4-31b" }];
    const agreement = {
      reference: 0.5518,
      reference_labeller: "gemini-decision-1",
      threshold: 0.05,
      weeks,
    };
    expect(modelAnswer(file({ agreement, retrain: KEPT }), [])).toEqual({
      answer: "unknown",
      line: `No week labelled by Gemini Decision 1 has been checked yet. ${KEPT_LINE}`,
    });
  });

  it("no_reference_cant_tell", () => {
    expect(modelAnswer(model(WEEKS, null), [])).toEqual({
      answer: "unknown",
      line: `Its agreement when trained isn't recorded yet. ${KEPT_LINE}`,
    });
  });

  it("retrain_sentences", () => {
    const decision = { date: "2026-12-01", decision: "promote", recent_gain: 0.026, n: 812 };
    expect(retrainSentence({ last_request: null, last_decision: decision })).toBe(
      "Retrained on 1 Dec 2026; a new model was proposed as a pull request.",
    );
    expect(
      retrainSentence({
        last_request: { date: "2026-12-01", reason: "drift" },
        last_decision: null,
      }),
    ).toBe("A retrain was asked for on 1 Dec 2026; no decision yet.");
  });
});

function night(date: string, pass_rate: number | null, reports: number | null = 2): OnlineNight {
  return {
    date,
    reports,
    gemini_errors: 0,
    pass_rate,
    withheld: {},
    reworded: 0,
    judge: { uncalibrated: true, scores: {} },
  };
}

const OLD_NIGHTS = [night("2026-09-25", 0.8281), night("2026-09-27", 0.7676)];

function reports(online: MonitoringFile["online"]): MonitoringFile {
  return file({ online });
}

describe("reportsAnswer", () => {
  const FINE = { nights: [], recent: { reports: 10, claims: 61, pass_rate: 0.8361 } };

  it("reports_yes_pools_the_last_ten", () => {
    expect(reportsAnswer(reports(FINE), [])).toEqual({
      answer: "yes",
      line: "84% of the claims drafted for the last 10 reports passed the fact check. The others were withheld before publishing.",
    });
  });

  it("reports_no_under_the_line", () => {
    const online = { nights: [], recent: { reports: 10, claims: 96, pass_rate: 0.7708 } };
    expect(reportsAnswer(reports(online), [])).toEqual({
      answer: "no",
      line: "Only 77% of the claims drafted for the last 10 reports passed the fact check; the alert line is 80%.",
    });
  });

  it("a_fact_check_issue_forces_no", () => {
    expect(reportsAnswer(reports(FINE), ["verifier_dropped"])).toEqual({
      answer: "no",
      line: "A fact-check issue is open.",
    });
  });

  it("fewer_than_ten_reports_cant_tell", () => {
    expect(reportsAnswer(reports({ nights: OLD_NIGHTS, recent: null }), [])).toEqual({
      answer: "unknown",
      line: "Fewer than 10 reports have been checked so far.",
    });
  });

  it("old_data_falls_back_to_the_last_night", () => {
    expect(reportsAnswer(reports({ nights: OLD_NIGHTS }), [])).toEqual({
      answer: "yes",
      line: "77% of the claims drafted on 27 Sep 2026 passed the fact check.",
    });
  });

  it("old_data_with_the_issue_says_no", () => {
    expect(reportsAnswer(reports({ nights: OLD_NIGHTS }), ["verifier_dropped"])).toEqual({
      answer: "no",
      line: "A fact-check issue is open.",
    });
  });

  it("no_report_yet", () => {
    const nights = [night("2026-09-27", null, 0)];
    expect(reportsAnswer(reports({ nights }), [])).toEqual({
      answer: "unknown",
      line: "No report has been checked yet.",
    });
  });

  it("basic_reports_change_no_answer", () => {
    expect(reportsAnswer(reports(FINE), ["basic_reports"]).answer).toBe("yes");
  });
});
