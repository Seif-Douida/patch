import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { reviewDays } from "@/lib/level.fixture";
import type { DayPoint } from "@/lib/types";

const FIXTURES = path.resolve(__dirname, "../fixtures");
const END = "2026-12-23";
const awards = (date: string) => date >= "2026-11-23" && date <= "2026-11-30";

/** Site data with these games; only what the games list reads. */
function siteData(games: Record<string, DayPoint[]>): string {
  const dir = mkdtempSync(path.join(tmpdir(), "site-data-"));
  const header = {
    schema_version: 6,
    data_version: 93,
    generated_at: "2026-12-23T03:30:00Z",
    attribution: "Data from Steam",
  };
  const list = Object.entries(games).map(([name, series], i) => ({ appid: i + 1, name, series }));
  writeFileSync(
    path.join(dir, "index.json"),
    JSON.stringify({ ...header, games: list.map(({ appid, name }) => ({ appid, name, genres: [] })) }),
  );
  mkdirSync(path.join(dir, "games"));
  for (const { appid, name, series } of list) {
    writeFileSync(
      path.join(dir, "games", `${appid}.json`),
      JSON.stringify({ ...header, appid, name, genres: [], series, patches: [], aspects: null }),
    );
  }
  return dir;
}

async function renderHome(dir: string) {
  vi.stubEnv("SITE_DATA_DIR", dir);
  vi.resetModules(); // the data folder is read when lib/data loads
  const { default: Home } = await import("./page");
  return render(<Home />);
}

const names = (heading: string) => {
  const section = screen.getByRole("heading", { level: 2, name: heading }).closest("section");
  if (!section) throw new Error(`no section ${heading}`);
  return within(section)
    .getAllByRole("link")
    .map((link) => link.textContent?.replace(/\s*\d+%.*$/, ""));
};

const LIST = {
  Zephyr: reviewDays(END, 500, () => 80),
  "Slightly up": reviewDays(END, 500, (back) => (back < 30 ? 78 : 70)),
  "Far down": reviewDays(END, 500, (back, date) => (awards(date) ? 95 : back < 30 ? 40 : 80)),
  Aurora: reviewDays(END, 500, () => 60),
  Newcomer: reviewDays(END, 50, () => 87),
};

describe("Home", () => {
  afterEach(() => {
    cleanup();
    vi.unstubAllEnvs();
  });

  it("the_title_answers_which_games_need_a_look", async () => {
    await renderHome(siteData(LIST));
    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe(
      "Two games are away from their usual level",
    );
    expect(
      screen.getByText(
        "Far down is far below it and Slightly up is above. " +
          "Two are where they usually are, and one can't be judged yet.",
      ),
    ).toBeTruthy();
  });

  it("says_how_many_games_it_covers", async () => {
    await renderHome(siteData(LIST));
    expect(screen.getByText("Steam reviews of 5 games, read every other night")).toBeTruthy();
  });

  it("games_away_come_furthest_first_and_the_others_by_name", async () => {
    await renderHome(siteData(LIST));
    expect(names("Away from their usual level")).toEqual(["Far down", "Slightly up"]);
    expect(names("At their usual level")).toEqual(["Aurora", "Zephyr"]);
    expect(names("Can't be judged yet")).toEqual(["Newcomer"]);
    expect(screen.getByText("40 points below a typical month")).toBeTruthy();
    expect(screen.getByRole("link", { name: /Far down/ }).getAttribute("href")).toMatch(
      /^\/games\/3\/?$/,
    );
  });

  it("names_steam_awards_week_as_the_reason", async () => {
    await renderHome(siteData(LIST));
    expect(
      screen.getByText("Steam Awards week, 23 to 30 November, lifted 1 of these 5 games."),
    ).toBeTruthy();
  });

  it("shows_only_the_sections_it_needs", async () => {
    await renderHome(siteData({ Zephyr: LIST.Zephyr, Aurora: LIST.Aurora }));
    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe(
      "Every game is at its usual level",
    );
    expect(screen.queryByRole("heading", { name: "Away from their usual level" })).toBeNull();
    expect(screen.queryByRole("heading", { name: "Can't be judged yet" })).toBeNull();
    expect(screen.queryByText(/Steam Awards week/)).toBeNull();
  });

  it("stays_short_and_free_of_method_words", async () => {
    const fifteen = Object.fromEntries(
      Array.from({ length: 13 }, (_, i) => [
        `A Game With Some Name ${i}`,
        reviewDays(END, 200, () => 80),
      ]),
    );
    const { container } = await renderHome(
      siteData({ ...fifteen, "Far down": LIST["Far down"], "Slightly up": LIST["Slightly up"] }),
    );
    const text = container.textContent ?? "";
    expect(text).not.toMatch(/F1|90% range|estimate|interval|macro|caus|patch/i);
    const words = [...container.querySelectorAll("h1, h2, p, span, strong")]
      .filter((el) => el.children.length === 0)
      .flatMap((el) => (el.textContent ?? "").split(/\s+/).filter(Boolean));
    expect(words.length).toBeLessThanOrEqual(300);
  });

  it("renders_the_sample_data", async () => {
    await renderHome(FIXTURES);
    expect(screen.getAllByRole("link")).toHaveLength(2);
  });
});
