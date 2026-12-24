import { describe, expect, it } from "vitest";

import { gameLevel } from "./level";
import { reviewDay, reviewDays } from "./level.fixture";
import { addDays } from "./series";

const END = "2026-09-28"; // a year with no Steam Awards week in the last 30 days

/** Two years of reviews: `now` percent in the last 30 days, `before` until then. */
function moved(now: number, before: number) {
  return gameLevel(reviewDays(END, 700, (back) => (back < 30 ? now : before)));
}

describe("gameLevel", () => {
  it.each([
    [74, "usual"],
    [75, "above"],
    [84, "above"],
    [85, "far_above"],
    [66, "usual"],
    [65, "below"],
    [56, "below"],
    [55, "far_below"],
  ])("70_percent_usually_and_%i_now_is_%s", (now, state) => {
    expect(moved(now, 70)).toMatchObject({ state, now, usual: 70 });
  });

  it("the_shown_numbers_decide", () => {
    // 74.6 against 70.4 is 4.2 points apart, but the page shows 75% and 70%.
    const series = reviewDays(END, 700, (back) => (back < 30 ? 74.6 : 70.4), 1000);
    expect(gameLevel(series)).toMatchObject({ now: 75, usual: 70, state: "above" });
  });

  it("usual_is_the_middle_month_not_the_average", () => {
    // Four of the twelve earlier months at 10%: the average would be 63%.
    const series = reviewDays(END, 700, (back) => (back >= 30 && back < 150 ? 10 : 90));
    expect(gameLevel(series)).toMatchObject({ usual: 90, state: "usual" });
  });

  it("only_the_twelve_months_before_count", () => {
    const series = reviewDays(END, 700, (back) => (back < 390 ? 80 : 20));
    expect(gameLevel(series).usual).toBe(80);
  });

  it("a_game_gets_a_usual_level_three_months_after_its_launch", () => {
    expect(gameLevel(reviewDays(END, 90, () => 80))).toMatchObject({
      state: "new",
      now: 80,
      usual: null,
    });
    expect(gameLevel(reviewDays(END, 91, () => 80))).toMatchObject({ state: "usual", usual: 80 });
  });

  it("days_without_reviews_before_the_launch_dont_make_a_game_older", () => {
    const launch = reviewDays(END, 80, () => 80);
    const before = reviewDays(addDays(END, -80), 200, () => 0, 0);
    expect(gameLevel([...before, ...launch]).state).toBe("new");
  });

  it("a_month_needs_a_hundred_reviews", () => {
    const quiet = (last: number) => [
      ...reviewDays(addDays(END, -1), 400, (back) => (back < 29 ? 0 : 80), 20).map((d, i) =>
        i >= 400 - 29 ? reviewDay(d.date, 0, 0) : d,
      ),
      reviewDay(END, last, last),
    ];
    expect(gameLevel(quiet(99))).toMatchObject({ state: "few", now: null, reviews: 99 });
    expect(gameLevel(quiet(100))).toMatchObject({ state: "far_above", now: 100, reviews: 100 });
  });

  it("an_old_game_with_quiet_earlier_months_has_too_few_reviews", () => {
    const series = reviewDays(END, 400, () => 80, 1).map((d, i) =>
      i >= 370 ? reviewDay(d.date, 50, 40) : d,
    );
    expect(gameLevel(series)).toMatchObject({ state: "few", now: 80, usual: null });
  });

  it("a_steam_awards_week_is_left_out_and_reported", () => {
    // 2026's week lifts the last 30 days, 2025's an earlier month.
    const series = reviewDays("2026-12-23", 700, (_, date) =>
      (date >= "2026-11-23" && date <= "2026-11-30") ||
      (date >= "2025-11-24" && date <= "2025-12-01")
        ? 100
        : 50,
    );
    expect(gameLevel(series)).toEqual({
      state: "usual",
      now: 50,
      usual: 50,
      reviews: 2300, // 24 November to 23 December without the week's 7 days
      awards: { from: "2026-11-23", to: "2026-11-30", share: 62 },
    });
  });

  it("a_week_that_changes_nothing_isnt_reported", () => {
    expect(gameLevel(reviewDays("2026-12-23", 700, () => 80)).awards).toBeNull();
    expect(moved(80, 80).awards).toBeNull();
  });

  it("no_reviews_at_all", () => {
    const nothing = { state: "few", now: null, usual: null, reviews: 0, awards: null };
    expect(gameLevel([])).toEqual(nothing);
    expect(gameLevel([reviewDay(END, 0, 0)])).toEqual(nothing);
  });
});
