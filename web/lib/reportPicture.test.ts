import { describe, expect, it } from "vitest";

import { reviewDays } from "./level.fixture";
import { reportShare } from "./reportPicture";
import { quietVerdict, sampleVerdict } from "./verdict.fixture";

const WINDOW = { start: "2026-07-02", end: "2026-07-15" };
// 85% up to 2 July, 65% from the 3rd on, 100 reviews a day (or `n`), for 200 days.
const fell = (n = 100) =>
  reviewDays("2026-08-30", 200, (_, date) => (date >= "2026-07-03" ? 65 : 85), n);

function shareOf(series = fell(), verdict = sampleVerdict(), window = WINDOW) {
  const share = reportShare(series, window, verdict);
  if (!share) throw new Error("nothing to draw");
  return share;
}

describe("reportShare", () => {
  it("shows_four_weeks_before_and_the_days_compared", () => {
    const share = shareOf();
    expect([share.from, share.to]).toEqual(["2026-06-04", "2026-07-15"]);
    expect(share.points).toHaveLength(42);
    expect(share.window.left).toBeCloseTo((100 * 28) / 42);
    expect(share.window.left + share.window.width).toBeCloseTo(100);
    // The two weeks before, right up to the update.
    expect(share.before.left).toBeCloseTo((100 * 14) / 42);
    expect(share.before.left + share.before.width).toBeCloseTo(share.window.left);
    expect(share.description).toBe(
      "The share of positive reviews from 4 June to 15 July. It was 85% in the two weeks before " +
        "2 July and 65% from that day on.",
    );
  });

  it("marks_the_start_only_when_it_isnt_the_updates_day", () => {
    expect(shareOf().start?.left).toBeCloseTo((100 * 29) / 42);
    expect(shareOf().start?.width).toBeCloseTo(100 / 42);
    const sameDay = { start_first: "2026-07-01", start_last: "2026-07-03" };
    expect(shareOf(fell(), sampleVerdict(sameDay)).start).toBeNull();
    expect(shareOf(fell(), quietVerdict()).start).toBeNull();
  });

  it("few_reviews_a_day_are_pooled_but_never_across_the_change", () => {
    const share = shareOf(fell(20));
    expect(share.daily).toBe(false);
    const values = new Map(share.points.map((p) => [p.date, p.share]));
    expect(values.get("2026-07-02")).toBeCloseTo(0.85);
    expect(values.get("2026-07-03")).toBeCloseTo(0.65);
  });

  it("the_days_before_skip_the_steam_awards_week", () => {
    const window = { start: "2026-12-04", end: "2026-12-17" };
    const share = shareOf(
      reviewDays("2026-12-20", 200, () => 80),
      quietVerdict(),
      window,
    );
    // 1 to 3 December, then 12 to 22 November.
    const first = Math.round((share.before.left * share.points.length) / 100);
    expect(share.points[first]?.date).toBe("2026-11-12");
    expect(share.awards).not.toBeNull();
  });

  it("the_number_before_goes_where_the_share_isnt", () => {
    const over = (extra: number, level: number) =>
      shareOf(
        reviewDays("2026-08-30", 200, (_, date) =>
          date >= "2026-06-18" && date < "2026-06-27" ? level + extra : level,
        ),
        sampleVerdict({ before: level }),
      ).under;
    expect(over(10, 42)).toBe(true); // the share runs above its line there
    expect(over(-10, 60)).toBe(false);
    expect([over(0, 42), over(0, 60)]).toEqual([false, true]);
    // Near an end of the scale there is room on one side only.
    expect([over(-10, 95), over(10, 10)]).toEqual([true, false]);
  });

  it("starts_with_the_game_and_needs_days_before", () => {
    const young = reviewDays("2026-07-20", 24, () => 80); // first reviews on 27 June
    expect(shareOf(young).from).toBe("2026-06-27");
    expect(reportShare(young, { start: "2026-06-27", end: "2026-07-03" }, null)).toBeNull();
    expect(reportShare([], WINDOW, null)).toBeNull();
  });
});
