import { mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import ReportPage, { generateMetadata, generateStaticParams } from "./page";

// The fixtures with every patch's report link removed: the live data before the first report.
function withoutReports(): string {
  const dir = mkdtempSync(path.join(tmpdir(), "site-data-"));
  const index = JSON.parse(readFileSync("fixtures/index.json", "utf8"));
  writeFileSync(path.join(dir, "index.json"), JSON.stringify({ ...index, reports: 0 }));
  mkdirSync(path.join(dir, "games"));
  for (const file of readdirSync("fixtures/games")) {
    const game = JSON.parse(readFileSync(path.join("fixtures/games", file), "utf8"));
    for (const patch of game.patches) patch.report = null;
    writeFileSync(path.join(dir, "games", file), JSON.stringify(game));
  }
  return dir;
}

// The invented sample in fixtures/: Example Colony's two patches each link their bundle's report.
describe("ReportPage", () => {
  afterEach(() => {
    cleanup();
    vi.unstubAllEnvs();
  });

  it("a_page_per_linked_report", async () => {
    // Both params come from here: the game's segment sets its params in its page, not a layout.
    expect(generateStaticParams()).toEqual([
      { appid: "900001", bundle: "5001" },
      { appid: "900002", bundle: "5011" },
      { appid: "900002", bundle: "5012" },
    ]);

    render(await ReportPage({ params: Promise.resolve({ appid: "900002", bundle: "5011" }) }));

    // Written before reports had a verdict: the page shows the last night's.
    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe("No clear change");
    const game = screen.getByRole("link", { name: "Example Colony (sample data)" });
    expect(game.getAttribute("href")).toMatch(/^\/games\/900002\/?$/); // the build adds the slash
    expect(game.parentElement?.textContent).toBe(
      "Example Colony (sample data), 2 Jul to 15 Jul 2026",
    );
    expect(screen.getByRole("img").getAttribute("aria-label")).toContain("It was 62% in the");
    // Nothing is listed without a clear change, so the page itself names the update.
    const update = screen.getByText(/^The update:/);
    expect(within(update).getByRole("link").getAttribute("href")).toBe(
      "https://example.com/news/5011",
    );
  });

  it("a_clear_change_links_the_update_it_came_close_to", async () => {
    render(await ReportPage({ params: Promise.resolve({ appid: "900001", bundle: "5001" }) }));

    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe(
      "Positive reviews fell from 78% to 64%",
    );
    const around = screen.getByRole("region", { name: "What came out around then" });
    const post = within(around).getByRole("link", { name: "Update 2.0: new progression system" });
    expect(post.getAttribute("href")).toBe("https://example.com/news/5001");
    expect(screen.getByRole("region", { name: "Complaints that grew" })).toBeTruthy();
    expect(await generateMetadata({ params: Promise.resolve({ appid: "900001", bundle: "5001" }) }))
      .toEqual({ title: "After Update 2.0: new progression system, Example Arena (sample data)" });
  });

  it("builds_before_the_first_report", async () => {
    // A static export needs one page per dynamic route: a placeholder that is a 404.
    vi.stubEnv("SITE_DATA_DIR", withoutReports());
    vi.resetModules(); // the data folder is read when lib/data loads
    const page = await import("./page");

    const params = page.generateStaticParams();

    expect(params).toEqual([{ appid: "900001", bundle: page.NO_REPORTS }]);
    const only = params[0];
    if (!only) throw new Error("no placeholder");
    await expect(page.default({ params: Promise.resolve(only) })).rejects.toThrow(
      /NEXT_HTTP_ERROR_FALLBACK;404/,
    );
  });
});
