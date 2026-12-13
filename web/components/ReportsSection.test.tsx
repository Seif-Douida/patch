import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { OnlineNight } from "@/lib/types";

import { StatusChip } from "./CheckSummary";
import { ReportsSection } from "./ReportsSection";

afterEach(cleanup);

function night(date: string, change: Partial<OnlineNight> = {}): OnlineNight {
  return {
    date,
    reports: 2,
    gemini_errors: 0,
    pass_rate: 0.75,
    claims: 8,
    withheld: {},
    reworded: 0,
    judge: { uncalibrated: true, scores: { citation_support: 0.9 } },
    ...change,
  };
}

function section(nights: OnlineNight[]) {
  return render(
    <ReportsSection
      chip={<StatusChip answer="yes" />}
      online={{ nights }}
      threshold={0.8}
      issues={[]}
    />,
  );
}

function rows(): HTMLElement[] {
  const table = screen.getByRole("table", { name: "Fact check by night" });
  return within(table).getAllByRole("row").slice(1);
}

function only<T>(items: T[]): T {
  expect(items).toHaveLength(1);
  return items[0] as T;
}

describe("ReportsSection", () => {
  it("a_night_reads_passed_of_claims", () => {
    section([night("2026-11-30", { pass_rate: 0.5, claims: 4, withheld: { V2: 2 } })]);

    const row = only(rows());
    expect(within(row).getByText("2 of 4")).toBeTruthy();
    expect(within(row).getByText("A number didn't match the data (2)")).toBeTruthy();
  });

  it("the_reports_count_carries_its_unit_in_the_singular_too", () => {
    // On phones the header row is hidden, so the count names its unit: "1 report", never "1 reports".
    section([night("2026-11-30", { reports: 1 }), night("2026-11-28", { reports: 2 })]);

    const counts = rows().map((row) => row.querySelector(".fact-reports")?.textContent);
    expect(counts).toEqual(["1 report", "2 reports"]);
  });

  it("reworded_claims_count_as_passed_and_nothing_says_as_written", () => {
    // The pass rate counts a reworded claim as passed (it's published), as on the live 21 Nov row.
    const { container } = section([night("2026-11-21", { pass_rate: 1, claims: 4, reworded: 1 })]);

    const table = screen.getByRole("table", { name: "Fact check by night" });
    expect(
      within(table).getByRole("columnheader", { name: "Withheld or reworded, and why" }),
    ).toBeTruthy();
    const row = only(rows());
    expect(within(row).getByText("4 of 4")).toBeTruthy();
    expect(within(row).getByText('Reworded to drop "caused" (1)')).toBeTruthy();
    expect(screen.getByText(/reworded to drop "caused" instead/)).toBeTruthy();
    expect(container.textContent).not.toMatch(/as written/);
  });

  it("old_data_reads_a_percent", () => {
    const old = night("2026-09-27", { pass_rate: 0.7676 });
    delete old.claims;
    section([old]);

    expect(within(only(rows())).getByText("77%")).toBeTruthy();
  });

  it("nights_without_reports_are_left_out_and_ten_at_most", () => {
    const nights = Array.from({ length: 14 }, (_, i) =>
      night(`2026-11-${String(i + 1).padStart(2, "0")}`, {
        reports: i === 12 || i === 5 ? 0 : 2,
      }),
    );
    section(nights);

    const shown = rows().map((row) => within(row).getAllByRole("cell")[0]?.textContent);
    expect(shown).toHaveLength(10);
    expect(shown[0]).toBe("14 Nov 2026");
    expect(shown).not.toContain("13 Nov 2026");
  });

  it("reasons_read_in_words_in_rule_order", () => {
    section([night("2026-11-30", { withheld: { V4: 1, V1: 1 }, reworded: 1 })]);

    expect(
      within(only(rows())).getByText(
        'Cited data it hadn\'t fetched (1); Said "caused" without an estimate to back it (1); Reworded to drop "caused" (1)',
      ),
    ).toBeTruthy();
  });

  it("a_night_without_drafted_claims_shows_a_dash", () => {
    // Review Focus 2: reports, but no drafted claim, so no pass rate.
    const { container } = section([
      night("2026-11-30", { reports: 1, pass_rate: null, claims: 0 }),
    ]);

    const row = only(rows());
    expect(within(row).getByText("–")).toBeTruthy();
    expect(row.querySelector("svg")).toBeNull();
    expect(container.textContent).not.toMatch(/NaN/);
  });

  it("the_judge_is_in_the_table_only", () => {
    section([night("2026-11-30")]);

    const table = screen.getByRole("table", { name: "Reports by night" });
    expect(
      within(table).getByRole("columnheader", { name: "Cited reviews support the claim (judge)" }),
    ).toBeTruthy();
    expect(within(only(rows())).queryByText("0.90")).toBeNull();
    expect(within(table).getByText("0.90")).toBeTruthy();
  });

  it("nights_table_has_judged_by", () => {
    section([
      night("2026-12-06", { judge: { uncalibrated: true, scores: {}, model: null } }),
      night("2026-12-05", {
        judge: { uncalibrated: true, scores: { citation_support: 0.8 }, model: "gemini-decision-1" },
      }),
      night("2026-12-04"), // a file from before Dec 2026: judged, with no model named
    ]);

    const table = screen.getByRole("table", { name: "Reports by night" });
    const headers = within(table).getAllByRole("columnheader").map((h) => h.textContent);
    const column = headers.indexOf("Judged by");
    expect(column).toBeGreaterThan(-1);
    const judged = within(table)
      .getAllByRole("row")
      .slice(1)
      .map((row) => within(row).getAllByRole("cell")[column]?.textContent);
    expect(judged).toEqual(["–", "Gemini Decision 1", "Gemma 4 31B"]);
  });

  it("the_paragraph_reads_the_threshold", () => {
    section([night("2026-11-30")]);

    expect(screen.getByText(/fewer than 80% of the claims/)).toBeTruthy();
  });
});
