import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { reviewDay, reviewDays } from "@/lib/level.fixture";
import { recentShare } from "@/lib/recent";
import type { DayPoint } from "@/lib/types";

import { SharePicture } from "./SharePicture";

const END = "2026-12-23";

function draw(series: DayPoint[], usual: number | null = 77) {
  const recent = recentShare(series);
  if (!recent) throw new Error("nothing to draw");
  return render(<SharePicture recent={recent} usual={usual} />).container;
}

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

  it("labels_the_usual_level_and_the_awards_week", () => {
    const container = draw(reviewDays(END, 400, () => 80));
    expect(screen.getByText("usually 77%")).toBeTruthy();
    expect(screen.getByText("Steam Awards week")).toBeTruthy();
    expect(container.querySelector(".picture-usual")?.getAttribute("y1")).toBe("23");
  });

  it("leaves_out_what_it_doesnt_have", () => {
    const container = draw(reviewDays("2026-09-28", 400, () => 80), null);
    expect(screen.queryByText(/usually/)).toBeNull();
    expect(container.querySelector(".picture-usual")).toBeNull();
    expect(screen.queryByText("Steam Awards week")).toBeNull();
  });
});
