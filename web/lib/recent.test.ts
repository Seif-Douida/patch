import { describe, expect, it } from "vitest";

import { reviewDay, reviewDays } from "./level.fixture";
import { recentShare } from "./recent";
import { addDays } from "./series";

const END = "2026-12-23";

describe("recentShare", () => {
  it("covers_the_last_four_calendar_months", () => {
    const recent = recentShare(reviewDays(END, 400, () => 80));
    expect(recent?.from).toBe("2026-09-01");
    expect(recent?.to).toBe(END);
    expect(recent?.full).toBe(true);
    expect(recent?.points).toHaveLength(114);
    expect(recent?.months.map((m) => m.label)).toEqual(["Sep", "Oct", "Nov", "Dec"]);
    expect(recent?.months[0]?.at).toBe(0);
  });

  it("crosses_the_new_year", () => {
    expect(recentShare(reviewDays("2027-01-02", 400, () => 80))?.from).toBe("2026-10-01");
  });

  it("starts_at_the_launch_of_a_newer_game", () => {
    const recent = recentShare(reviewDays(END, 40, () => 80));
    expect(recent?.from).toBe("2026-11-14");
    expect(recent?.full).toBe(false);
    expect(recent?.months.map((m) => m.label)).toEqual(["Dec"]);
  });

  it("a_busy_game_is_drawn_day_by_day", () => {
    const recent = recentShare(reviewDays(END, 400, (back) => (back === 0 ? 20 : 80), 50));
    expect(recent?.daily).toBe(true);
    expect(recent?.points.at(-1)?.share).toBeCloseTo(0.2);
  });

  it("a_small_game_is_drawn_over_seven_days", () => {
    const recent = recentShare(reviewDays(END, 400, (back) => (back === 0 ? 0 : 70), 40));
    expect(recent?.daily).toBe(false);
    expect(recent?.points.at(-1)?.share).toBeCloseTo(0.6); // six days at 70%, one at 0%
  });

  it("the_seven_days_never_mix_the_awards_week_with_others", () => {
    const series = reviewDays(
      END,
      400,
      (_, date) => (date >= "2026-11-23" && date <= "2026-11-30" ? 100 : 50),
      40,
    );
    const share = (date: string) => recentShare(series)?.points.find((p) => p.date === date)?.share;
    expect(share("2026-11-23")).toBe(1);
    expect(share("2026-11-30")).toBe(1);
    expect(share("2026-12-01")).toBe(0.5);
  });

  it("a_day_with_hardly_any_reviews_is_a_gap", () => {
    const series = reviewDays(END, 400, () => 80).map((d) =>
      d.date === "2026-12-01" ? reviewDay(d.date, 9, 9) : d,
    );
    const missing = series.filter((d) => d.date !== "2026-12-05");
    const points = recentShare(missing)?.points ?? [];
    expect(points).toHaveLength(114);
    expect(points.filter((p) => p.share === null).map((p) => p.date)).toEqual([
      "2026-12-01",
      "2026-12-05",
    ]);
  });

  it("places_the_awards_week_inside_the_picture", () => {
    const week = recentShare(reviewDays(END, 400, () => 80))?.awards;
    expect(week?.left).toBeCloseTo((83 / 114) * 100); // 23 November is the 84th day
    expect(week?.width).toBeCloseTo((8 / 114) * 100);
    // Its first days fall before a picture that starts on 27 November.
    const cut = recentShare(reviewDays(END, 27, () => 80))?.awards;
    expect(cut?.left).toBe(0);
    expect(cut?.width).toBeCloseTo((4 / 27) * 100);
    expect(recentShare(reviewDays("2026-09-28", 400, () => 80))?.awards).toBeNull();
  });

  it("describes_itself_with_its_own_numbers", () => {
    const series = reviewDays(END, 400, (back) => (back === 60 ? 12 : back < 60 ? 45 : 86));
    expect(recentShare(series)?.description).toBe(
      "From 1 September to 23 December 2026, the share went from 86% to 45%. " +
        "Its lowest point was 12%, on 24 October, and its highest 86%, on 1 September.",
    );
    expect(addDays(END, -60)).toBe("2026-10-24");
  });

  it("no_reviews_no_picture", () => {
    expect(recentShare([])).toBeNull();
    expect(recentShare([reviewDay(END, 0, 0)])).toBeNull();
    // Nine reviews in all: nothing to draw a line with.
    expect(recentShare([reviewDay(END, 9, 9)])).toBeNull();
  });
});
