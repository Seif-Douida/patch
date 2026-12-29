import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { TOPIC_COUNT } from "@/lib/aspects";
import type { DriftPoint, DriftSection } from "@/lib/types";

import { StatusChip } from "./CheckSummary";
import { ReviewsSection } from "./ReviewsSection";

afterEach(cleanup);

// config/alerts.yaml's thresholds; the latest week is 2026-11-30 unless a test says otherwise.
const SECTIONS: [string, string, number][] = [
  ["drift_language", "language_psi", 0.3557],
  ["drift_length", "length_psi", 0.3538],
  ["drift_embedding", "embedding_auc", 0.9009],
  ["drift_aspects", "aspect_max_change", 26.23],
  ["drift_confidence", "uncertain_change", 6.369],
];
const UNDER = [0.085, 0.039, 0.672, 10.8, 1.53];

function point(window_end: string, value: number, drill = false): DriftPoint {
  return { window_end, value, drill };
}

function drift(change: Partial<Record<string, Partial<DriftSection>>> = {}): DriftSection[] {
  return SECTIONS.map(([rule, metric, threshold], i) => ({
    rule,
    metric,
    threshold,
    points: [point("2026-11-30", UNDER[i] ?? 0)],
    ...change[metric],
  }));
}

function section(sections: DriftSection[], trainedOn: string | null = "12 Oct 2026") {
  return render(
    <ReviewsSection
      chip={<StatusChip answer="yes" />}
      drift={sections}
      trainedOn={trainedOn}
      issues={[]}
    />,
  );
}

function row(name: string): HTMLElement {
  const found = screen.getByText(name, { selector: "strong" }).closest("li");
  if (found === null) throw new Error(`no row for ${name}`);
  return found;
}

describe("ReviewsSection", () => {
  it("each_check_reads_as_a_share_of_its_line", () => {
    section(drift());

    const languages = row("Languages");
    expect(within(languages).getByText("24%")).toBeTruthy();
    expect(
      within(languages).getByText(
        "Languages: 24% of the way to its alert line in the week to 30 Nov 2026 (0.085 against 0.356)",
      ),
    ).toBeTruthy();
  });

  it("counts_the_topics_the_model_looks_for", () => {
    expect(TOPIC_COUNT).toBe(15);
    render(<ReviewsSection chip={null} drift={[]} trainedOn={null} issues={[]} />);
    expect(screen.getByText(/performance, bugs, monetization and twelve more/)).toBeTruthy();
  });

  it("topics_count_from_half", () => {
    section(drift());

    expect(within(row("Overall wording")).getByText("43%")).toBeTruthy();
  });

  it("negative_unsure_calls_show_zero", () => {
    section(drift({ uncertain_change: { points: [point("2026-11-30", -1.2)] } }));

    expect(within(row("Unsure calls")).getByText("0%")).toBeTruthy();
  });

  it("a_check_over_its_line_says_so_in_words", () => {
    section(drift({ language_psi: { points: [point("2026-11-30", 0.4)] } }));

    const languages = row("Languages");
    expect(languages.getAttribute("data-over")).toBe("true");
    expect(within(languages).getByText("Over its line")).toBeTruthy();
    expect(
      within(languages).getByText(
        "Languages: over its alert line in the week to 30 Nov 2026 (0.400 against 0.356)",
      ),
    ).toBeTruthy();
  });

  it("earlier_weeks_are_ticks_with_titles", () => {
    const weeks = [
      "2026-09-28",
      "2026-10-05",
      "2026-10-12",
      "2026-10-19",
      "2026-10-26",
      "2026-11-02",
      "2026-11-09",
      "2026-11-23",
      "2026-11-30",
    ].map((end) => point(end, end === "2026-11-23" ? 0.082 : 0.085));
    section(drift({ language_psi: { points: weeks } }));

    const titles = row("Languages").querySelectorAll("svg title");
    expect(titles).toHaveLength(7);
    expect([...titles].map((title) => title.textContent)).toContain(
      "Week to 23 Nov 2026: 23% (0.082)",
    );
  });

  it("drill_points_leave_the_gauges_for_a_sentence", () => {
    const points = [point("2026-11-28", 3.55, true), point("2026-11-30", 0.085)];
    section(drift({ language_psi: { points } }));

    expect(within(row("Languages")).getByText("24%")).toBeTruthy();
    expect(
      screen.getByText(
        "On 28 Nov 2026 we tested the alarm with a week skewed on purpose: Languages reached about 10 times its alert line, which opens an issue. Test weeks aren't drawn above; they're in the table.",
      ),
    ).toBeTruthy();
    expect(screen.getByRole("cell", { name: "28 Nov 2026 (test)" })).toBeTruthy();
  });

  it("a_check_without_a_line_says_so", () => {
    section(drift({ aspect_max_change: { threshold: null } }));

    const aspects = row("Topics mentioned");
    expect(within(aspects).getByText("No alert line yet")).toBeTruthy();
    expect(aspects.querySelector("svg")).toBeNull();
  });

  it("a_gauge_names_its_own_week", () => {
    // Review Focus 5: one check's latest week is a week older than the others'.
    section(drift({ length_psi: { points: [point("2026-11-24", 0.039)] } }));

    expect(
      within(row("Review length")).getByText(/in the week to 24 Nov 2026 \(/),
    ).toBeTruthy();
    expect(screen.getByText("Week to 30 Nov 2026")).toBeTruthy();
  });

  it("the_section_explains_and_notes_the_method", () => {
    section(drift());

    expect(screen.getByText(/It was trained on 12 Oct 2026\./)).toBeTruthy();
    const link = screen.getByRole("link", { name: "How the alert lines were set" });
    expect(link.getAttribute("href")?.endsWith("reports/monitoring/calibration.md")).toBe(true);
  });
});
