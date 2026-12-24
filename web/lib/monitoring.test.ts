import { describe, expect, it } from "vitest";

import {
  dataCheckRows,
  durationSentence,
  labellerLine,
  modelName,
  retrainDecision,
} from "./monitoring";
import type { AgreementWeek, PipelineRun } from "./types";

function night(run_id: number, minutes: number | null, status = "succeeded"): PipelineRun {
  return {
    run_id,
    started_at: null,
    status,
    duration_s: minutes === null ? null : minutes * 60,
    stages_s: {},
  };
}

describe("durationSentence", () => {
  it("durations_give_the_range_of_the_last_ten_nights", () => {
    const twelve = [
      night(1, 30),
      night(2, 30),
      ...Array.from({ length: 10 }, (_, i) => night(i + 3, 15 + ((i + 3) % 6))),
      night(13, 99, "failed"),
    ];
    expect(durationSentence(twelve)).toBe("The last 10 nights took 15 to 20 minutes.");

    const equal = Array.from({ length: 10 }, (_, i) => night(i + 1, 17));
    expect(durationSentence(equal)).toBe("The last 10 nights took about 17 minutes.");

    const three = [night(1, 15), night(2, 16), night(3, 17)];
    expect(durationSentence(three)).toBe("The last 3 nights took 15 to 17 minutes.");

    expect(durationSentence([night(1, 17)])).toBe("The last night took 17 minutes.");
    expect(durationSentence([night(1, 17, "failed"), night(2, null)])).toBeNull();
  });
});

describe("dataCheckRows", () => {
  it.each([
    "topics_pending",
    "spotcheck_failed",
    "monitor_failed",
    "online_eval_failed",
    "monitoring_export_failed",
  ])("explains %s in words", (check) => {
    const [row] = dataCheckRows([{ check, severity: "warning", count: 1 }]);
    expect(row?.name).not.toBe(check.replaceAll("_", " "));
    expect(row?.meaning).not.toBe("");
  });

  it("data_checks_sum_their_severities_and_read_plainly", () => {
    const rows = dataCheckRows([
      { check: "game_failed", severity: "error", count: 1 },
      { check: "game_failed", severity: "warn", count: 2 },
      { check: "new_check", severity: "warn", count: 1 },
      { check: "qdrant_mismatch", severity: "warn", count: 8 },
    ]);

    expect(rows.map((row) => [row.check, row.count])).toEqual([
      ["qdrant_mismatch", 8],
      ["game_failed", 3],
      ["new_check", 1],
    ]);
    expect(rows[0]?.name).toBe("Search index out of step");
    expect(rows[1]?.name).not.toBe("game_failed");
    expect(rows[1]?.meaning).not.toBe("");
    expect(rows[2]).toMatchObject({ name: "new check", meaning: "" });
  });
});

describe("retrainDecision", () => {
  const monthly = { date: "2026-12-01", reason: "monthly" };

  it("retrain_keep_names_the_gain_and_the_reason", () => {
    const decision = { date: "2026-12-01", decision: "keep", recent_gain: 0.026, n: 61 };
    expect(retrainDecision({ last_request: monthly, last_decision: decision })).toBe(
      "1 Dec 2026 (monthly): kept the current model. The new one scored +0.026 on 61 recent reviews and didn't pass every check.",
    );
  });

  it("retrain_promote_is_a_pull_request_not_a_promotion", () => {
    const decision = { date: "2026-12-01", decision: "promote", recent_gain: 0.031, n: 61 };
    const text = retrainDecision({ last_request: monthly, last_decision: decision });
    expect(text).toBe(
      "1 Dec 2026 (monthly): the new model passed every check and was proposed as a pull request.",
    );
    expect(text).not.toMatch(/Promoted/);
  });

  it("a_drift_retrain_reads_after_a_drift_alert", () => {
    const request = { date: "2026-11-23", reason: "drift" };
    const decision = { date: "2026-11-23", decision: "keep", recent_gain: -0.004, n: 812 };
    expect(retrainDecision({ last_request: request, last_decision: decision })).toMatch(
      /^23 Nov 2026 \(after a drift alert\): kept the current model\./,
    );
  });

  it("a_request_without_a_decision", () => {
    expect(retrainDecision({ last_request: monthly, last_decision: null })).toBe(
      "A retrain was asked for on 1 Dec 2026 (monthly); no decision yet.",
    );
  });
});

describe("modelName", () => {
  it("model_names_map_the_known_ids_and_keep_the_rest", () => {
    expect(modelName("gemma-31b")).toBe("Gemma 4 31B");
    expect(modelName("gemma-4-31b-it")).toBe("Gemma 4 31B");
    expect(modelName("gemma-4-31b")).toBe("Gemma 4 31B");
    expect(modelName("gemini-decision-1")).toBe("Gemini Decision 1");
    expect(modelName("some-new-model")).toBe("some-new-model");
    expect(modelName(undefined)).toBe("Gemma 4 31B"); // files from before Dec 2026
  });
});

describe("labellerLine", () => {
  function labelled(window_end: string, labeller?: string): AgreementWeek {
    return { window_end, value: 0.7, lo: 0.65, hi: 0.75, n: 600, labeller };
  }

  it("labeller_line_is_null_for_one_labeller", () => {
    const weeks = [labelled("2026-11-29"), labelled("2026-12-06", "gemma-4-31b")];
    expect(labellerLine({ reference: 0.7, threshold: 0.05, weeks })).toBeNull();
  });

  it("labeller_line_names_the_switch_for_two", () => {
    const weeks = [
      labelled("2026-12-20", "gemini-decision-1"),
      labelled("2026-12-06"),
      labelled("2026-12-13", "gemini-decision-1"),
    ];
    expect(labellerLine({ reference: 0.7, threshold: 0.05, weeks })).toBe(
      "Labelled by Gemma 4 31B until the week ending 6 Dec 2026; by Gemini Decision 1 since.",
    );
  });
});
