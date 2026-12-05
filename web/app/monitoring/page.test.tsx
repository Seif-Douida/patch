import { copyFileSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { QUESTIONS } from "@/lib/answers";
import type { MonitoringFile } from "@/lib/types";

const FIXTURES = path.resolve(__dirname, "../../fixtures");

async function renderPage(dataDir: string) {
  vi.stubEnv("SITE_DATA_DIR", dataDir);
  vi.resetModules(); // the data folder is read when lib/data loads
  const { default: MonitoringPage } = await import("./page");
  return render(<MonitoringPage />);
}

/** A temporary data folder with the sample's index.json and the given files. */
function dataDir(files: Record<string, unknown> = {}): string {
  const dir = mkdtempSync(path.join(tmpdir(), "monitoring-"));
  copyFileSync(path.join(FIXTURES, "index.json"), path.join(dir, "index.json"));
  for (const [name, content] of Object.entries(files)) {
    writeFileSync(path.join(dir, name), JSON.stringify(content));
  }
  return dir;
}

function sample(): MonitoringFile {
  return JSON.parse(readFileSync(path.join(FIXTURES, "monitoring.json"), "utf8")) as MonitoringFile;
}

function summaryRows(): HTMLElement[] {
  const list = screen.getByRole("list", { name: "Where each check stands" });
  return [...list.querySelectorAll<HTMLElement>(":scope > li")];
}

function chips(): string[] {
  return summaryRows().map((row) => row.querySelector(".chip")?.textContent ?? "");
}

function lines(): string[] {
  return summaryRows().map((row) => row.querySelector(".check-line")?.textContent ?? "");
}

function section(id: string): HTMLElement {
  const found = document.getElementById(id);
  if (found === null) throw new Error(`no section ${id}`);
  return found;
}

function issueNumbers(list: HTMLElement): string[] {
  return within(list)
    .getAllByRole("link")
    .map((link) => link.textContent?.split(" ")[0] ?? "");
}

const EMPTY = {
  schema_version: 1,
  generated_at: "2026-11-18T03:40:00Z",
  pipeline: [],
  freshness: { last_success: null, age_hours: null },
  data_quality: [],
  drift: [{ rule: "drift_language", metric: "language_psi", threshold: null, points: [] }],
  agreement: { reference: null, threshold: 0.05, weeks: [] },
  online: { nights: [] },
  retrain: { last_request: null, last_decision: null },
  rules: [],
  champion: null,
};

describe("Monitoring", () => {
  beforeEach(() => {
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(new Date("2026-09-29T12:00:00Z"));
  });

  afterEach(() => {
    cleanup();
    vi.unstubAllEnvs();
    vi.useRealTimers();
  });

  it("the_headings_follow_the_questions", async () => {
    await renderPage(FIXTURES);

    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe(
      "How PatchPulse checks itself",
    );
    const headings = screen.getAllByRole("heading", { level: 2 }).map((h) => h.textContent);
    expect(headings).toEqual([
      QUESTIONS.data,
      QUESTIONS.reviews,
      QUESTIONS.model,
      QUESTIONS.reports,
      "What opens an issue",
    ]);
  });

  it("the_summary_answers_each_question_from_the_sample", async () => {
    await renderPage(FIXTURES);

    expect(summaryRows()).toHaveLength(5);
    expect(chips()).toEqual(["No", "No", "Yes", "No", "3 open"]);
    expect(lines().slice(0, 4)).toEqual([
      "Nothing new since 29 Sep 2026; nights run every other day.",
      "A drift issue is open.",
      "No clear drop in the week to 21 Sep 2026 (700 reviews checked). Retrained on 15 Sep 2026; the current model was kept.",
      "Only 77% of the claims drafted for the last 10 reports passed the fact check; the alert line is 80%.",
    ]);
  });

  it("open_issues_show_in_the_summary_and_under_their_section", async () => {
    await renderPage(FIXTURES);

    const summary = screen.getByRole("list", { name: "Open alerts" });
    expect(issueNumbers(summary)).toEqual(["#101", "#104", "#107"]);
    const data = within(section("data")).getByRole("list", { name: "Open issues" });
    expect(issueNumbers(data)).toEqual(["#104"]);
    const reviews = within(section("reviews")).getByRole("list", { name: "Open issues" });
    expect(issueNumbers(reviews)).toEqual(["#101"]);
    // Review Focus 1: an issue matching no rule is in the summary only.
    for (const list of screen.getAllByRole("list", { name: "Open issues" })) {
      expect(issueNumbers(list)).not.toContain("#107");
    }
  });

  it("every_section_has_its_table_view", async () => {
    await renderPage(FIXTURES);

    expect(screen.getByText("Data checks that warned in these nights")).toBeTruthy();
    expect(screen.getAllByText("Show the weeks as a table")).toHaveLength(2);
    expect(screen.getByText("Show the nights as a table")).toBeTruthy();
    expect(screen.getByText("Show the alert rules")).toBeTruthy();
  });

  it("the_strip_shows_the_publishing_night", async () => {
    await renderPage(FIXTURES);

    const strip = screen.getByRole("list", {
      name: "The last 30 nights and the one that published this page",
    });
    const items = within(strip).getAllByRole("listitem");
    expect(items).toHaveLength(31);
    expect(items[30]?.getAttribute("aria-label")).toBe(
      "Night 42, 29 Sep 2026: published this page; its result shows after the next night",
    );
  });

  it("the_generated_line_is_gone_and_no_recharts_remain", async () => {
    const { container } = await renderPage(FIXTURES);

    expect(screen.queryByText(/^Generated/)).toBeNull();
    expect(container.querySelector(".recharts-wrapper")).toBeNull();
  });

  it("old_data_without_claims_or_recent_still_renders", async () => {
    const old = sample();
    delete old.online.recent;
    for (const night of old.online.nights) delete night.claims;
    const alerts = JSON.parse(readFileSync(path.join(FIXTURES, "alerts.json"), "utf8"));
    await renderPage(dataDir({ "monitoring.json": old, "alerts.json": alerts }));

    expect(chips()[3]).toBe("Yes");
    expect(lines()[3]).toBe("77% of the claims drafted on 27 Sep 2026 passed the fact check.");
    const table = screen.getByRole("table", { name: "Fact check by night" });
    const newest = within(table).getAllByRole("row")[1] as HTMLElement;
    expect(within(newest).getByText("77%")).toBeTruthy();
  });

  it("an_empty_file_cant_tell_yet", async () => {
    await renderPage(dataDir({ "monitoring.json": EMPTY }));

    expect(chips()).toEqual(["Yes", "Can't tell yet", "Can't tell yet", "Can't tell yet", "None"]);
    expect(lines()[2]).toBe("No week has been checked yet. No retrain yet.");
    expect(lines()[3]).toBe("No report has been checked yet.");
  });

  it("without_any_monitoring_file_the_page_still_builds", async () => {
    await renderPage(dataDir());

    expect(screen.getByText("No issue is open.")).toBeTruthy();
    expect(screen.getByText(/monitoring data appears after the next night/i)).toBeTruthy();
    expect(screen.queryAllByRole("heading", { level: 2 })).toHaveLength(0);
  });
});
