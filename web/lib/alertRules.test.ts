import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

import { issuesFor, opensWhen, RULE_WORDS } from "./alertRules";
import type { AlertRule, OpenAlert } from "./types";

const TITLES: Record<string, string> = {
  data_stale: "data stale",
  qdrant_unreachable: "Qdrant unreachable",
  drift_embedding: "drift: embeddings",
  api_down: "pp-api down",
};

function rule(id: string, threshold: number | null, meaning = `meaning of ${id}`): AlertRule {
  return { id, title: TITLES[id] ?? id, label: "alert", threshold, meaning };
}

function issue(number: number, title: string): OpenAlert {
  return { number, title, label: "alert", opened_at: "2026-11-30T03:00:00Z" };
}

describe("RULE_WORDS", () => {
  it("every_rule_in_alerts_yaml_has_plain_words", () => {
    const yaml = readFileSync(path.resolve(__dirname, "../../config/alerts.yaml"), "utf-8");
    const ids = [...yaml.matchAll(/^- id: (\w+)$/gm)].map((match) => match[1]);

    expect(ids).toHaveLength(18);
    for (const id of ids) expect(Object.keys(RULE_WORDS)).toContain(id);
  });
});

describe("opensWhen", () => {
  it("opens_when_reads_each_threshold", () => {
    const cases: [string, number | null, string][] = [
      ["data_stale", 60, "The published data is more than 60 hours old."],
      [
        "qdrant_out_of_sync",
        0.005,
        "The search index and the database differ by more than 0.5%.",
      ],
      ["verifier_dropped", 0.8, "Fewer than 80% of the claims in the last 10 reports pass."],
      [
        "langfuse_units",
        40000,
        "The month's tracing use passes 40,000 units (the free plan allows 50,000).",
      ],
      ["drift_embedding", 0.9009, "Overall wording crosses its alert line (0.9009)."],
      [
        "agreement_dropped",
        0.05,
        "A week's whole range falls more than 0.05 below the agreement when trained.",
      ],
      [
        "teacher_unavailable",
        7,
        "The AI model that labels reviews hasn't labelled any for 7 days.",
      ],
      ["api_down", 2, "Ask's server fails 2 health checks in a row."],
      ["nightly_failed", null, "A night fails, or doesn't report back."],
    ];
    for (const [id, threshold, text] of cases) expect(opensWhen(rule(id, threshold))).toBe(text);
  });

  it("a_rule_without_its_number_falls_back_to_its_meaning", () => {
    expect(opensWhen(rule("drift_language", null, "PSI of languages"))).toBe("PSI of languages");
    expect(opensWhen(rule("brand_new_rule", 3, "Something new"))).toBe("Something new");
  });
});

describe("issuesFor", () => {
  it("issues_go_to_their_question", () => {
    const rules = Object.keys(TITLES).map((id) => rule(id, null));
    const alerts = [
      issue(1, "data stale"),
      issue(2, "Qdrant unreachable"),
      issue(3, "drift: embeddings"),
      issue(4, "pp-api down"),
      issue(5, "[drill] drift: embeddings"),
    ];
    const numbers = (question: Parameters<typeof issuesFor>[0]) =>
      issuesFor(question, alerts, rules).map((alert) => alert.number);

    expect(numbers("data")).toEqual([1, 2]);
    expect(numbers("reviews")).toEqual([3]);
    expect(numbers("model")).toEqual([]);
    expect(numbers("reports")).toEqual([]);
    expect([...numbers("data"), ...numbers("reviews")]).not.toContain(4);
  });
});
