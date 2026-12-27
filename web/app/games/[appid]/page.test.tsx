import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { reviewDays } from "@/lib/level.fixture";
import { dayName } from "@/lib/levelWords";
import { addDays } from "@/lib/series";
import type { AspectModel, AspectSeries, DayPoint, Patch, Verdict } from "@/lib/types";
import { quietVerdict, sampleVerdict } from "@/lib/verdict.fixture";

// The charts need a browser layout engine (recharts measures its container); these tests are about
// the page's data, so they only leave a mark here.
vi.mock("@/components/GameCharts", () => ({ GameCharts: () => <p>The daily charts</p> }));

const END = "2026-12-23";
const MODEL: AspectModel = {
  family: "s0",
  version: "20261223T000000Z",
  test_macro_f1: 0.7,
  aspect_f1: { performance: 0.85, developer_trust: 0.6, access_drm: 0.41 },
};

function topics(share: number[]): AspectSeries {
  return {
    codes: ["performance", "developer_trust", "access_drm"],
    days: Array.from({ length: 400 }, (_, i) => ({
      date: addDays(END, i - 399),
      scored: [100, 100],
      neg: share,
      pos: [0, 0, 0],
    })),
  };
}

type Data = {
  series?: DayPoint[];
  aspects?: AspectSeries | null;
  model?: AspectModel | null;
  updates?: Patch[];
  verdicts?: Record<string, Verdict>; // in each report's file
};

function update(date: string, extra: Partial<Patch> = {}): Patch {
  return {
    date,
    title: `Update of ${dayName(date)}`,
    url: `https://example.com/${date}`,
    type: "major_update",
    treatment: true,
    effect: null,
    bundle: date,
    report: null,
    verdict: null,
    ...extra,
  };
}

function siteData(
  schema: number,
  { series = [], aspects = null, model = null, updates = [], verdicts = {} }: Data,
): string {
  const dir = mkdtempSync(path.join(tmpdir(), "site-data-"));
  const header = {
    schema_version: schema,
    data_version: 7,
    generated_at: "2026-12-23T03:30:00Z",
    attribution: "Data from Steam",
  };
  const game = { appid: 900001, name: "Example Arena (sample data)", genres: ["Action"] };
  const causal = { default_method: "its", effects_version: "e2", benchmark_report: null };
  writeFileSync(
    path.join(dir, "index.json"),
    JSON.stringify({ ...header, games: [game], aspect_model: model, causal, reports: 0 }),
  );
  const post = {
    date: "2026-10-12",
    title: "Dev blog (sample data)",
    url: "https://example.com/blog",
    type: "other",
    treatment: false,
  };
  mkdirSync(path.join(dir, "games"));
  writeFileSync(
    path.join(dir, "games", "900001.json"),
    JSON.stringify({
      ...header,
      ...game,
      series,
      patches: [...updates, { ...post, effect: null, report: null }],
      aspects,
    }),
  );
  mkdirSync(path.join(dir, "reports"));
  for (const [bundle, verdict] of Object.entries(verdicts)) {
    writeFileSync(
      path.join(dir, "reports", `${bundle}.json`),
      JSON.stringify({ ...header, report: { bundle_id: bundle }, verdict }),
    );
  }
  return dir;
}

async function renderGame(schema: number, data: Data) {
  vi.stubEnv("SITE_DATA_DIR", siteData(schema, data));
  vi.resetModules(); // the data folder is read when lib/data loads
  const { default: GamePage } = await import("./page");
  return render(await GamePage({ params: Promise.resolve({ appid: "900001" }) }));
}

const FELL = reviewDays(END, 500, (back, date) =>
  date >= "2026-11-23" && date <= "2026-11-30" ? 95 : back < 30 ? 45 : 77,
);

describe("GamePage", () => {
  afterEach(() => {
    cleanup();
    vi.unstubAllEnvs();
  });

  it("the_title_names_the_game_and_its_level", async () => {
    await renderGame(5, { series: FELL });
    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe(
      "Example Arena (sample data): Far below its usual level",
    );
    expect(
      screen.getByText(
        "45% of the reviews recommend the game over the last 30 days. In a typical month it is " +
          "77%. Steam Awards week made it look better: 57% with that week counted.",
      ),
    ).toBeTruthy();
    expect(screen.getByRole("heading", { level: 2, name: "The last four months" })).toBeTruthy();
  });

  it("topics_stand_against_their_typical_month", async () => {
    await renderGame(5, { series: FELL, aspects: topics([20, 56, 70]), model: MODEL });
    const title = "Negative reviews often mention developer trust, about as much as in a typical month";
    const section = screen.getByRole("heading", { level: 2, name: title }).closest("section");
    if (!section) throw new Error("no topics section");
    // Access and DRM is mentioned more, but the model finds it poorly.
    expect(within(section).getAllByRole("listitem").map((li) => li.textContent)).toEqual([
      "Developer trust 56% usually 56%",
      "Performance 20% usually 20%",
    ]);
  });

  it("renders_without_topics_or_reviews", async () => {
    for (const schema of [4, 5]) {
      await renderGame(schema, {});
      expect(screen.getByRole("heading", { level: 1 }).textContent).toBe(
        "Example Arena (sample data): Too few reviews to tell",
      );
      expect(screen.getByText("No reviews in the last 30 days.")).toBeTruthy();
      expect(screen.queryByText(/Negative reviews mention/)).toBeNull();
      expect(screen.queryByRole("list", { name: "What happened" })).toBeNull();
      expect(screen.getByText("See every post")).toBeTruthy();
      cleanup();
    }
  });

  it("numbers_what_came_out_and_says_when_a_change_started_late", async () => {
    const fell = sampleVerdict({ start_first: "2026-10-28", start_last: "2026-10-28" });
    await renderGame(6, {
      series: FELL,
      updates: [
        update("2026-12-08", { verdict: quietVerdict() }),
        update("2026-10-20", { report: "7001", verdict: fell }),
      ],
      verdicts: { "7001": fell },
    });
    const rows = within(screen.getByRole("list", { name: "What happened" })).getAllByRole("listitem");
    expect(rows.map((row) => row.textContent)).toEqual([
      "1Update of 20 October20 October 2026. Fell from 85% to 65%, starting 8 days after the " +
        "update.Clear change",
      "2Steam Awards week23 to 30 November 2026. 95% that week, 45% the week after. Reviews earn " +
        "a Steam badge then, so most games rise.Not about the game",
      "3Update of 8 December8 December 2026. Rose from 62% to 63%.No clear change",
    ]);
    expect(screen.getByText("See all 2 updates")).toBeTruthy();
  });

  it("a_report_written_before_the_verdicts_gives_no_start", async () => {
    const dir = siteData(6, {
      series: FELL,
      updates: [update("2026-10-20", { report: "7001", verdict: sampleVerdict() })],
    });
    writeFileSync(
      path.join(dir, "reports", "7001.json"),
      JSON.stringify({ schema_version: 6, report: { bundle_id: "7001" } }),
    );
    vi.stubEnv("SITE_DATA_DIR", dir);
    vi.resetModules();
    const { default: GamePage } = await import("./page");
    render(await GamePage({ params: Promise.resolve({ appid: "900001" }) }));
    expect(screen.getByText("20 October 2026. Fell from 85% to 65%.")).toBeTruthy();
  });

  it("the_proof_is_one_click_away", async () => {
    await renderGame(5, { series: FELL, aspects: topics([20, 56, 70]), model: MODEL });
    expect(screen.queryByText("The daily charts")).toBeNull(); // drawn only once it's opened
    const summary = screen.getByText("See it day by day, with sales and every topic");
    const details = summary.closest("details");
    if (!details) throw new Error("no details element");
    details.open = true;
    fireEvent(details, new Event("toggle"));
    expect(screen.getByText("The daily charts")).toBeTruthy();

    const numbers = screen.getByText("Where do the numbers come from?").closest("details");
    expect(numbers?.open).toBe(false);
    // Reviews are collected from a first day on, not since every game's launch.
    expect(numbers?.textContent).toMatch(/^Where.*every Steam review of the game since 11 Aug 2025,/);
    expect(numbers?.textContent).toContain("macro-F1 0.70");
    expect(numbers?.textContent).toContain(
      "Fun and enjoyment is left out of the topics: it doesn't say what is wrong. " +
        "So are the ones the model finds poorly (Access and DRM).",
    );
    const tests = numbers?.querySelector('a[href^="/how-we-know"]');
    expect(tests?.textContent).toBe("How we test our reports");
  });

  it("nothing_before_a_click_uses_a_method_word", async () => {
    const days = ["2026-09-05", "2026-09-20", "2026-10-05", "2026-10-20", "2026-11-10"];
    const { container } = await renderGame(6, {
      series: FELL,
      aspects: topics([20, 56, 70]),
      model: MODEL,
      updates: days.map((day) => update(day, { verdict: sampleVerdict() })),
    });
    expect(container.querySelectorAll(".update-rows li")).toHaveLength(5);
    const parts = [...container.querySelectorAll(".answer, .picture, .topics")];
    expect(parts).toHaveLength(3);
    const above = parts
      .map((part) => part.textContent)
      .join(" ");
    expect(above).not.toMatch(/F1|90% range|estimate|interval|caus|patch/i);
    expect(above.split(/\s+/).length).toBeLessThanOrEqual(300); // site design, rule 3
  });
});
