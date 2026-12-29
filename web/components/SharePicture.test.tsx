import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { gameEvents } from "@/lib/events";
import { reviewDay, reviewDays } from "@/lib/level.fixture";
import { recentShare } from "@/lib/recent";
import type { DayPoint } from "@/lib/types";
import { sampleVerdict } from "@/lib/verdict.fixture";

import { SharePicture } from "./SharePicture";

const END = "2026-12-23";

function draw(series: DayPoint[], usual: number | null = 77, updates: string[] = []) {
  const recent = recentShare(series);
  if (!recent) throw new Error("nothing to draw");
  const all = updates.map((start) => ({
    start,
    title: `Patch of ${start}`,
    url: "https://example.com",
    bundle: null,
    report: null,
    verdict: sampleVerdict(),
  }));
  const { numbered } = gameEvents(recent, series, all, () => null);
  return render(
    <SharePicture recent={recent} usual={usual} events={numbered}>
      <p>The rows</p>
    </SharePicture>,
  ).container;
}

const numbers = (root: ParentNode) => [...root.querySelectorAll<HTMLElement>(".event-number")];

describe("SharePicture", () => {
  afterEach(cleanup);

  it("says_what_it_shows_in_words", () => {
    draw(reviewDays(END, 400, () => 80));
    expect(screen.getByRole("heading", { level: 2 }).textContent).toBe("The last four months");
    expect(screen.getByText(/^Share of each day's reviews that recommend the game/).textContent).toBe(
      "Share of each day's reviews that recommend the game, 1 September to 23 December 2026.",
    );
    expect(screen.getByRole("img").getAttribute("aria-label")).toMatch(
      /^From 1 September to 23 December 2026, the share went from 80% to 80%\./,
    );
  });

  it("a_small_game_says_it_pools_seven_days", () => {
    draw(reviewDays(END, 400, () => 80, 20));
    expect(
      screen.getByText(
        "Share of the reviews that recommend the game, 1 September to 23 December 2026. " +
          "Each point covers seven days, because the game has few reviews a day.",
      ),
    ).toBeTruthy();
  });

  it("a_newer_game_starts_at_its_first_reviews", () => {
    draw(reviewDays(END, 40, () => 80));
    expect(screen.getByRole("heading", { level: 2 }).textContent).toBe("Since its first reviews");
  });

  it("a_day_without_enough_reviews_breaks_the_line", () => {
    const series = reviewDays(END, 400, () => 80).map((d) =>
      d.date === "2026-10-10" ? reviewDay(d.date, 0, 0) : d,
    );
    const paths = [...draw(series).querySelectorAll(".picture-share")];
    expect(paths).toHaveLength(2);
    expect(paths[0]?.getAttribute("d")).toMatch(/^M0\.44 20\.00L/); // the middle of the first day
  });

  it("labels_the_usual_level_and_shades_the_awards_week", () => {
    const container = draw(reviewDays(END, 400, () => 80));
    expect(screen.getByText("usually 77%")).toBeTruthy();
    expect(container.querySelector(".picture-usual")?.getAttribute("y1")).toBe("23");
    expect(container.querySelector(".picture-awards")).toBeTruthy();
  });

  it("numbers_each_event_over_its_line_or_its_band", () => {
    const container = draw(reviewDays(END, 400, () => 80), 77, ["2026-12-08", "2026-10-20"]);
    expect(numbers(container).map((n) => [n.textContent, n.dataset.kind])).toEqual([
      ["1", "update"],
      ["2", "awards"],
      ["3", "update"],
    ]);
    const lines = [...container.querySelectorAll(".picture-update")];
    expect(lines.map((line) => Number(line.getAttribute("x1")).toFixed(2))).toEqual([
      ((100 * 49) / 114).toFixed(2),
      ((100 * 98) / 114).toFixed(2),
    ]);
    // The rows under the picture say the same to a screen reader.
    expect(numbers(container)[0]?.closest('[aria-hidden="true"]')).toBeTruthy();
    expect(screen.getByText("The rows").closest("section")?.className).toBe("picture");
  });

  it("makes_room_for_a_number_that_stands_above_another", () => {
    const room = (updates: string[]) => {
      const frame = draw(reviewDays(END, 400, () => 80), 77, updates).querySelector<HTMLElement>(
        ".picture-frame",
      );
      return ["--lanes", "--lanes-narrow"].map((name) => frame?.style.getPropertyValue(name));
    };
    expect(room(["2026-10-20"])).toEqual(["0", "0"]);
    expect(room(["2026-12-08", "2026-10-20"])).toEqual(["0", "1"]);
    expect(room(["2026-11-26"])).toEqual(["1", "1"]);
  });

  it("leaves_out_what_it_doesnt_have", () => {
    const container = draw(reviewDays("2026-09-28", 400, () => 80), null);
    expect(screen.queryByText(/usually/)).toBeNull();
    expect(container.querySelector(".picture-usual")).toBeNull();
    expect(container.querySelector(".picture-awards")).toBeNull();
    expect(numbers(container)).toEqual([]);
  });
});
