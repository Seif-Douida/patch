import { describe, expect, it } from "vitest";

import { gameEvents, lanes, restLine, startWords } from "./events";
import { reviewDays } from "./level.fixture";
import type { Update } from "./patches";
import { recentShare } from "./recent";
import type { DayPoint, Verdict } from "./types";
import { quietVerdict, sampleVerdict } from "./verdict.fixture";

const END = "2026-12-23"; // the picture starts on 1 September: 114 days

function update(start: string, extra: Partial<Update> = {}): Update {
  return {
    start,
    title: `Patch of ${start}`,
    url: `https://example.com/${start}`,
    report: `b${start}`,
    verdict: quietVerdict(),
    ...extra,
  };
}

const moved = (before: number, after: number) => ({ verdict: sampleVerdict({ before, after }) });

function events(
  updates: Update[],
  series: DayPoint[] = reviewDays(END, 400, () => 80),
  reports: Record<string, Verdict> = {},
) {
  const recent = recentShare(series);
  if (!recent) throw new Error("nothing to draw");
  return gameEvents(
    recent,
    series,
    [...updates].sort((a, b) => b.start.localeCompare(a.start)),
    (report) => reports[report] ?? null,
  );
}

describe("gameEvents", () => {
  it("numbers_the_clear_changes_the_latest_update_and_the_awards_week", () => {
    const { numbered, others } = events([
      update("2026-08-20", moved(80, 40)), // before the picture
      update("2026-09-22"),
      update("2026-10-20", moved(86, 16)),
      update("2026-11-11"),
      update("2026-12-08"),
    ]);
    expect(numbered.map((e) => [e.number, e.kind, e.name])).toEqual([
      [1, "update", "Patch of 2026-10-20"],
      [2, "awards", "Steam Awards week"],
      [3, "update", "Patch of 2026-12-08"],
    ]);
    expect(others.map((u) => u.start)).toEqual(["2026-09-22", "2026-11-11"]);
  });

  it("a_latest_update_with_a_clear_change_has_one_row", () => {
    const { numbered } = events([update("2026-12-08", moved(86, 16))]);
    expect(numbered.map((e) => e.name)).toEqual(["Steam Awards week", "Patch of 2026-12-08"]);
  });

  it("five_rows_at_most_keep_the_largest_changes", () => {
    const { numbered, others } = events([
      update("2026-09-05", moved(80, 74)),
      update("2026-09-20", moved(80, 60)),
      update("2026-10-05", moved(60, 72)),
      update("2026-10-20", moved(72, 63)),
      update("2026-11-10", moved(63, 80)),
      update("2026-12-08"),
    ]);
    expect(numbered.map((e) => e.name)).toEqual([
      "Patch of 2026-09-20",
      "Patch of 2026-10-05",
      "Patch of 2026-11-10",
      "Steam Awards week",
      "Patch of 2026-12-08",
    ]);
    expect(others.map((u) => u.start)).toEqual(["2026-09-05", "2026-10-20"]);
  });

  it("stands_where_the_day_starts_and_the_week_at_its_middle", () => {
    const { numbered } = events([update("2026-10-20")]);
    expect(numbered[0]?.at).toBeCloseTo((49 / 114) * 100);
    expect(numbered[1]?.at).toBeCloseTo((87 / 114) * 100);
  });

  it("the_numbers_go_from_left_to_right", () => {
    // The Witcher 3's case: an update inside the awards week, before the week's middle.
    const { numbered } = events([update("2026-11-26", moved(92, 98))]);
    expect(numbered.map((e) => [e.number, e.kind])).toEqual([
      [1, "update"],
      [2, "awards"],
    ]);
    expect(numbered[0]?.lane).toBe(0);
    expect(numbered[1]?.lane).toBe(1);
  });

  it("numbers_that_touch_on_a_phone_only_are_raised_there_only", () => {
    // Helldivers 2's case: eleven days between the week's middle and the next update.
    const [, week, next] = events([
      update("2026-10-20", moved(86, 16)),
      update("2026-12-08"),
    ]).numbered;
    expect([week?.lane, next?.lane]).toEqual([0, 0]);
    expect([week?.laneNarrow, next?.laneNarrow]).toEqual([0, 1]);
  });

  it("a_row_says_what_the_reviews_did", () => {
    const { numbered } = events(
      [
        update("2026-09-15", moved(70, 27)),
        update("2026-10-20", moved(86, 16)),
        update("2026-12-08", { verdict: quietVerdict({ before: 31, after: 44 }) }),
      ],
      undefined,
      {
        "b2026-09-15": sampleVerdict({ start_first: "2026-09-23", start_last: "2026-09-23" }),
        "b2026-10-20": sampleVerdict({ start_first: null, start_last: null }),
      },
    );
    expect(numbered.filter((e) => e.kind === "update").map((e) => [e.line, e.chip])).toEqual([
      ["15 September 2026. Fell from 70% to 27%, starting 8 days after the update.", "Clear change"],
      ["20 October 2026. Fell from 86% to 16%.", "Clear change"],
      [
        "8 December 2026. Rose from 31% to 44%, but this game can move that much by itself.",
        "No clear change",
      ],
    ]);
  });

  it("a_small_move_needs_no_reason", () => {
    const line = (before: number, after: number) =>
      events([update("2026-12-08", { verdict: quietVerdict({ before, after }) })]).numbered.at(-1)
        ?.line;
    expect(line(76, 72)).toBe("8 December 2026. Fell from 76% to 72%.");
    expect(line(48, 48)).toBe("8 December 2026. Stayed at 48%.");
  });

  it("a_rise_with_the_awards_week_in_its_days_says_so", () => {
    const words = ", but Steam Awards week was in those days.";
    const line = (start: string, before: number, after: number, marks: string[] = []) =>
      events([update(start, moved(before, after))], undefined, {
        [`b${start}`]: sampleVerdict({ start_first: null, start_last: null, marks }),
      }).numbered.find((e) => e.kind === "update")?.line;
    expect(line("2026-11-26", 46, 68)).toBe(`26 November 2026. Rose from 46% to 68%${words}`);
    // At least seven days are compared, so six before the week are enough.
    expect(line("2026-11-17", 46, 68)).toContain(words);
    expect(line("2026-11-16", 46, 68)).not.toContain(words);
    expect(line("2026-11-16", 46, 68, ["awards_week"])).toContain(words); // fourteen were
    expect(line("2026-12-01", 46, 68)).not.toContain(words);
    // The week lifts most games: it doesn't explain a fall.
    expect(line("2026-11-26", 68, 46, ["awards_week"])).not.toContain(words);
  });

  it("too_little_data_doesnt_hide_the_awards_week", () => {
    const line = (after: number, level: "no_data" | "none") =>
      events([
        update("2026-11-26", { verdict: quietVerdict({ level, before: 90, after }) }),
      ]).numbered.find((e) => e.kind === "update")?.line;
    expect(line(97, "no_data")).toMatch(/but Steam Awards week was in those days\.$/);
    expect(line(97, "none")).toMatch(/but this game can move that much by itself\.$/);
    expect(line(92, "no_data")).toMatch(/to 92%\.$/);
  });

  it("the_awards_week_shows_its_share_and_the_week_after", () => {
    const series = reviewDays(END, 400, (_, date) =>
      date >= "2026-11-23" && date <= "2026-11-30" ? 75 : 43,
    );
    const [week] = events([], series).numbered;
    expect(week).toMatchObject({
      line:
        "23 to 30 November 2026. 75% that week, 43% the week after. " +
        "Reviews earn a Steam badge then, so most games rise.",
      chip: "Not about the game",
      href: null,
    });
  });

  it("an_awards_week_still_open_or_just_over_says_only_what_it_knows", () => {
    const line = (end: string) =>
      events([], reviewDays(end, 400, () => 75)).numbered[0]?.line;
    expect(line("2026-11-26")).toMatch(/^23 to 30 November 2026\. 75% so far\. Reviews/);
    expect(line("2026-12-03")).toMatch(/^23 to 30 November 2026\. 75% that week\. Reviews/);
  });

  it("links_its_report_or_the_studios_post", () => {
    const { numbered } = events([
      update("2026-10-20", moved(86, 16)),
      update("2026-12-20", { report: null, verdict: null }),
    ]);
    expect(numbered.map((e) => [e.report, e.href, e.chip])).toEqual([
      ["b2026-10-20", "https://example.com/2026-10-20", "Clear change"],
      [null, null, "Not about the game"],
      [null, "https://example.com/2026-12-20", "Too soon to tell"],
    ]);
  });

  it("data_from_before_the_verdicts_numbers_the_latest_update_without_a_level", () => {
    const { numbered, others } = events([
      update("2026-10-20", { verdict: undefined }),
      update("2026-12-08", { verdict: undefined }),
    ]);
    expect(numbered.map((e) => [e.name, e.line, e.chip])[1]).toEqual([
      "Patch of 2026-12-08",
      "8 December 2026.",
      null,
    ]);
    expect(others).toHaveLength(1);
  });

  it("an_update_after_the_last_review_waits", () => {
    const { numbered } = events([update("2026-12-08"), update("2026-12-24", { verdict: null })]);
    expect(numbered.map((e) => e.name)).toEqual(["Steam Awards week", "Patch of 2026-12-08"]);
  });

  it("nothing_in_view_has_no_numbers", () => {
    const series = reviewDays("2026-09-28", 400, () => 80);
    expect(events([update("2026-03-02", moved(80, 40))], series)).toEqual({
      numbered: [],
      others: [],
    });
  });
});

describe("startWords", () => {
  it("speaks_only_when_the_change_didnt_start_with_the_update", () => {
    const words = (from: string, to = from) => startWords("2026-10-08", { from, to });
    expect(words("2026-10-08")).toBe("");
    expect(words("2026-10-10")).toBe(""); // the players' own two days
    expect(words("2026-10-06", "2026-10-09")).toBe("");
    expect(words("2026-10-03", "2026-10-05")).toBe(", starting before the update came out");
    expect(words("2026-10-11")).toBe(", starting 3 days after the update");
    expect(words("2026-10-13", "2026-10-15")).toBe(", starting 5 to 7 days after the update");
  });
});

describe("restLine", () => {
  it("counts_the_updates_without_a_number", () => {
    const quiet = (...days: string[]) => days.map((day) => update(day));
    expect(restLine([])).toBeNull();
    expect(restLine(quiet("2026-09-22"))).toBe(
      "Another update, on 22 September, had no clear change after it.",
    );
    expect(restLine(quiet("2026-11-11", "2026-10-29", "2026-09-22"))).toBe(
      "Three other updates, on 22 September, 29 October and 11 November, had no clear change after " +
        "them.",
    );
    expect(restLine(quiet("2026-11-10", "2026-09-30", "2026-09-15", "2026-09-01"))).toBe(
      "Four other updates had no clear change after them.",
    );
  });

  it("names_the_clear_changes_it_left_out", () => {
    expect(restLine([update("2026-10-20", moved(72, 63)), update("2026-09-22")])).toBe(
      "One smaller clear change is in the full list. " +
        "Another update, on 22 September, had no clear change after it.",
    );
    expect(restLine([update("2026-10-20", moved(72, 63)), update("2026-09-05", moved(80, 74))])).toBe(
      "Two smaller clear changes are in the full list.",
    );
  });

  it("says_nothing_of_updates_we_cant_judge", () => {
    expect(
      restLine([
        update("2026-10-20", { verdict: null }),
        update("2026-10-10", { verdict: undefined }),
        update("2026-10-01", { verdict: quietVerdict({ level: "no_data" }) }),
      ]),
    ).toBeNull();
  });
});

describe("lanes", () => {
  it("raises_a_number_only_when_it_would_touch_another", () => {
    expect(lanes([], 6)).toEqual([]);
    expect(lanes([10, 20, 30], 6)).toEqual([0, 0, 0]);
    expect(lanes([10, 12, 30], 6)).toEqual([0, 1, 0]);
    expect(lanes([10, 12, 14, 17], 6)).toEqual([0, 1, 2, 0]);
  });
});
