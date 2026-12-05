// What opens an issue, in plain words (design M8), and which question each rule belongs to.
// The numbers come from each rule's threshold in config/alerts.yaml.

import type { Question } from "./answers";
import { checkOf } from "./monitoring";
import { formatCount } from "./series";
import type { AlertRule, OpenAlert } from "./types";

// Each drift rule's statistic, as patchpulse.monitoring.drift.DRIFT_RULES maps them.
export const DRIFT_METRICS: Record<string, string> = {
  drift_language: "language_psi",
  drift_length: "length_psi",
  drift_embedding: "embedding_auc",
  drift_aspects: "aspect_max_change",
  drift_confidence: "uncertain_change",
};

/** 0.005 as "0.5%", 0.8 as "80%": at most one decimal. */
function percent(share: number): string {
  return `${Number((share * 100).toFixed(1))}%`;
}

type Words = (threshold: number | null) => string | null;

function fixed(text: string): Words {
  return () => text;
}

function needs(write: (threshold: number) => string): Words {
  return (threshold) => (threshold === null ? null : write(threshold));
}

function drift(id: string): Words {
  return needs((t) => `${checkOf(DRIFT_METRICS[id] ?? id).name} crosses its alert line (${t}).`);
}

// One entry per rule id. An entry gives null when its words need a threshold and there is none.
export const RULE_WORDS: Record<string, Words> = {
  nightly_failed: fixed("A night fails, or doesn't report back."),
  data_stale: needs((t) => `The published data is more than ${t} hours old.`),
  index_skipped: fixed("The search index couldn't be updated."),
  qdrant_unreachable: fixed("The search index couldn't be reached."),
  qdrant_out_of_sync: needs(
    (t) => `The search index and the database differ by more than ${percent(t)}.`,
  ),
  basic_reports: fixed("A report had to be written without the LLM."),
  drift_language: drift("drift_language"),
  drift_length: drift("drift_length"),
  drift_embedding: drift("drift_embedding"),
  drift_aspects: drift("drift_aspects"),
  drift_confidence: drift("drift_confidence"),
  agreement_dropped: needs(
    (t) => `A week's whole range falls more than ${t} below the agreement when trained.`,
  ),
  teacher_unavailable: needs(
    (t) => `The language model that labels reviews hasn't labelled any for ${t} days.`,
  ),
  verifier_dropped: needs(
    (t) => `Fewer than ${percent(t)} of the claims in the last 10 reports pass.`,
  ),
  langfuse_units: needs(
    (t) =>
      `The month's tracing use passes ${formatCount(t)} units (the free plan allows 50,000).`,
  ),
  api_down: needs((t) => `Ask's server fails ${t} health checks in a row.`),
  sql_allowance: fixed("The free database allowance runs low."),
  cost_guard_trip: fixed("The $0 kill switch stopped the app."),
};

/** The rule's plain words; an unknown rule, or one missing its number, falls back to its meaning. */
export function opensWhen(rule: AlertRule): string {
  return RULE_WORDS[rule.id]?.(rule.threshold) ?? rule.meaning;
}

// The question each rule's issue is listed under. The service rules (api_down, cost_guard_trip,
// sql_allowance, langfuse_units) have none: they show in the "Open alerts" row only.
export const RULE_SECTION: Record<string, Question> = {
  nightly_failed: "data",
  data_stale: "data",
  index_skipped: "data",
  qdrant_unreachable: "data",
  qdrant_out_of_sync: "data",
  drift_language: "reviews",
  drift_length: "reviews",
  drift_embedding: "reviews",
  drift_aspects: "reviews",
  drift_confidence: "reviews",
  agreement_dropped: "model",
  teacher_unavailable: "model",
  verifier_dropped: "reports",
  basic_reports: "reports",
};

/** The open issues titled exactly like a rule of the question's section. */
export function issuesFor(
  question: Question,
  alerts: readonly OpenAlert[],
  rules: readonly AlertRule[],
): OpenAlert[] {
  const titles = new Set(
    rules.filter((rule) => RULE_SECTION[rule.id] === question).map((rule) => rule.title),
  );
  return alerts.filter((alert) => titles.has(alert.title));
}
