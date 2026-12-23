import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { AgreementWeek, MonitoringFile } from "@/lib/types";

import { StatusChip } from "./CheckSummary";
import { ModelSection } from "./ModelSection";

afterEach(cleanup);

function week(window_end: string, value: number, lo: number | null, hi: number | null, n: number) {
  return { window_end, value, lo, hi, n };
}

const WEEKS: AgreementWeek[] = [
  week("2026-11-24", 0.5004, 0.4203, 0.5751, 280),
  week("2026-11-30", 0.474, 0.289, 0.591, 40),
];
const RETRAIN: MonitoringFile["retrain"] = {
  last_request: { date: "2026-12-01", reason: "monthly" },
  last_decision: { date: "2026-12-01", decision: "keep", recent_gain: 0.026, n: 61 },
};
const CHAMPION = { version: 3, family: "s0", model_version: "20261012T223218Z" };

function section(weeks: AgreementWeek[] = WEEKS) {
  return render(
    <ModelSection
      chip={<StatusChip answer="yes" />}
      agreement={{ reference: 0.5518, threshold: 0.05, weeks }}
      retrain={RETRAIN}
      champion={CHAMPION}
      issues={[]}
    />,
  );
}

function rows(): HTMLElement[] {
  const table = screen.getByRole("table", { name: "Agreement by week" });
  return within(table).getAllByRole("row").slice(1); // the header row first
}

function cells(row: HTMLElement | undefined): string[] {
  if (row === undefined) throw new Error("no row");
  return within(row)
    .getAllByRole("cell")
    .map((cell) => cell.textContent ?? "");
}

describe("ModelSection", () => {
  it("rows_show_each_week_newest_first", () => {
    section();

    const first = cells(rows()[0]);
    expect(first).toContain("30 Nov 2026");
    expect(first).toContain("0.47, 0.29 to 0.59");
    expect(first).toContain("40 reviews");
  });

  it("the_reviews_count_carries_its_unit_in_the_singular_too", () => {
    // On phones the header row is hidden, so the count names its unit: "1 review", never "1 reviews".
    section([week("2026-11-30", 0.5, 0.4, 0.6, 1)]);

    expect(cells(rows()[0])).toContain("1 review");
  });

  it("a_week_whose_range_is_under_the_line_is_a_clear_drop", () => {
    section([WEEKS[0] as AgreementWeek, week("2026-11-30", 0.42, 0.35, 0.49, 40)]);

    const [newest, older] = rows();
    expect(within(newest as HTMLElement).getByText("Clear drop")).toBeTruthy();
    expect(within(older as HTMLElement).queryByText("Clear drop")).toBeNull();
  });

  it("only_the_last_eight_weeks_are_rows", () => {
    const ten = Array.from({ length: 10 }, (_, i) => {
      const end = new Date(Date.UTC(2026, 8, 7 + i * 7)).toISOString().slice(0, 10);
      return week(end, 0.5, 0.45, 0.55, 100);
    });
    section(ten);

    expect(rows()).toHaveLength(8);
    const table = screen.getByRole("table", { name: "Agreement weeks" });
    expect(within(table).getAllByRole("row")).toHaveLength(11);
  });

  it("the_paragraph_states_the_reference_and_the_line", () => {
    section();

    expect(screen.getByText(/agreed with it at 0\.55/)).toBeTruthy();
    expect(screen.getByText(/falls below 0\.50/)).toBeTruthy();
  });

  it("a_week_without_its_range_shows_the_value_alone", () => {
    // Review Focus 3: a week without lo or hi is never a clear drop.
    section([week("2026-11-30", 0.474, null, null, 40)]);

    const first = cells(rows()[0]);
    expect(first).toContain("0.47");
    expect(first.join(" ")).not.toMatch(/ to /);
    expect(screen.queryByText("Clear drop")).toBeNull();
  });

  it("the_axis_drops_only_a_label_that_would_overlap", () => {
    // 5 Dec: "alert 0.50" ends at 0.50 and clears 0.25; "trained 0.55" starts at 0.55 and covers 0.75.
    const { container } = section();

    const labels = [...container.querySelectorAll(".agreement-axis text")].map((t) => t.textContent);
    expect(labels).toEqual(["0", "0.25", "1", "alert 0.50", "trained 0.55"]);
  });

  it("no_week_yet", () => {
    section([]);

    expect(screen.getByText("No week has been checked yet.")).toBeTruthy();
  });

  it("retraining_is_an_h3_with_the_current_model", () => {
    section();

    expect(screen.getByRole("heading", { level: 3, name: "Retraining" })).toBeTruthy();
    expect(screen.getByText("The current model is version 3, trained on 12 Oct 2026.")).toBeTruthy();
  });
});

describe("ModelSection after a change of labeller", () => {
  const SWITCHED: AgreementWeek[] = [
    { ...week("2026-11-24", 0.42, 0.35, 0.49, 280), labeller: "gemma-4-31b" },
    { ...week("2026-11-30", 0.81, 0.76, 0.86, 120), labeller: "gemini-decision-1" },
  ];

  function switched(reference_labeller?: string) {
    return render(
      <ModelSection
        chip={<StatusChip answer="yes" />}
        agreement={{ reference: 0.8, reference_labeller, threshold: 0.05, weeks: SWITCHED }}
        retrain={RETRAIN}
        champion={CHAMPION}
        issues={[]}
      />,
    );
  }

  it("other_labeller_week_is_faded_and_never_a_drop", () => {
    switched("gemini-decision-1");

    const [newest, older] = rows();
    expect(older?.classList.contains("is-other-labeller")).toBe(true);
    expect(newest?.classList.contains("is-other-labeller")).toBe(false);
    expect(screen.queryByText("Clear drop")).toBeNull(); // 0.49 is under the 0.75 line
    expect(
      within(older as HTMLElement).getByText(/labelled by Gemma 4 31B, not compared with the line/),
    ).toBeTruthy();
    expect(
      screen.getByText(
        "Labelled by Gemma 4 31B until the week ending 24 Nov 2026; by Gemini Decision 1 since.",
      ),
    ).toBeTruthy();
  });

  it("method_note_names_the_reference_labeller", () => {
    switched("gemini-decision-1");
    expect(
      screen.getByText(
        /against the labels of Gemini Decision 1 \(the model was distilled from Gemma 4 31B's labels\)/,
      ),
    ).toBeTruthy();
    cleanup();

    switched("gemini-decision-2");
    expect(
      screen.getByText(
        /against the labels of Gemini Decision 2 \(the teacher the model was distilled from\)/,
      ),
    ).toBeTruthy();
    cleanup();

    section(); // a file from before Dec 2026: no reference_labeller, Gemma's labels
    expect(
      screen.getByText(/against the labels of Gemma 4 31B \(the teacher the model was distilled from\)/),
    ).toBeTruthy();
  });
});
