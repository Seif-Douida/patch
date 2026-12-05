import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { OpenAlert, PipelineRun } from "@/lib/types";

import { StatusChip } from "./CheckSummary";
import { DataSection } from "./DataSection";

afterEach(cleanup);

// Nights 12 to 41: night 33 failed on 11 Sep 2026; each took 15 to 20 minutes.
const RUNS: PipelineRun[] = Array.from({ length: 30 }, (_, i) => {
  const run_id = i + 12;
  const started = new Date(Date.UTC(2026, 7, 9 + run_id, 3, 0));
  return {
    run_id,
    started_at: started.toISOString().replace(".000", ""),
    status: run_id === 33 ? "failed" : "succeeded",
    duration_s: (15 + (run_id % 6)) * 60,
    stages_s: {},
  };
});

const ISSUE: OpenAlert = {
  number: 104,
  title: "data stale",
  label: "alert",
  opened_at: "2026-09-28T12:17:00Z",
};

function section(runId: number, issues: OpenAlert[] = []) {
  return render(
    <DataSection
      chip={<StatusChip answer="yes" />}
      runs={RUNS}
      publishing={{ runId, date: "2026-09-29" }}
      dataQuality={[{ check: "qdrant_mismatch", severity: "warn", count: 8 }]}
      issues={issues}
    />,
  );
}

const PUBLISHED = "Night 42, 29 Sep 2026: published this page; its result shows after the next night";

describe("DataSection", () => {
  it("the_strip_ends_with_the_night_that_published_the_page", () => {
    section(42);

    const strip = screen.getByRole("list", {
      name: "The last 30 nights and the one that published this page",
    });
    const items = within(strip).getAllByRole("listitem");
    expect(items).toHaveLength(31);
    expect(items[30]?.getAttribute("aria-label")).toBe(PUBLISHED);
  });

  it("the_publishing_night_is_never_shown_twice", () => {
    section(41);

    const strip = screen.getByRole("list", { name: "The last 30 nights" });
    expect(within(strip).getAllByRole("listitem")).toHaveLength(30);
    expect(screen.queryByText("Published this page")).toBeNull();
  });

  it("a_failed_night_is_named_in_words", () => {
    section(42);

    expect(screen.getAllByText("failed")).toHaveLength(1);
    expect(screen.getByText("Failed: 11 Sep 2026 (night 33).")).toBeTruthy();
  });

  it("the_paragraph_gives_the_nights_durations", () => {
    section(42);

    const paragraph = screen.getByText(/^Every other night at 03:00 UTC/);
    expect(paragraph.textContent?.endsWith("The last 10 nights took 15 to 20 minutes.")).toBe(
      true,
    );
  });

  it("the_data_checks_fold_reads_plainly", () => {
    section(42);

    expect(screen.getByText("Data checks that warned in these nights")).toBeTruthy();
    const headers = screen.getAllByRole("columnheader").map((cell) => cell.textContent);
    expect(headers).toEqual(["Check", "Warnings", "What it means"]);
  });

  it("open_issues_are_listed_under_the_paragraph", () => {
    section(42, [ISSUE]);

    const issues = screen.getByRole("list", { name: "Open issues" });
    expect(within(issues).getByRole("link", { name: "#104 data stale" })).toBeTruthy();
  });
});
