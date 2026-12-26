import { describe, expect, it } from "vitest";

import type { Around, Patch } from "./types";
import { answerLine, aroundWords, howSure, postUrl, rowWords } from "./verdict";
import { quietVerdict, sampleVerdict } from "./verdict.fixture";

describe("the line under a report's title", () => {
  it("a_clear_changes_line_says_since_when_and_not_the_title_again", () => {
    expect(answerLine(sampleVerdict())).toBe(
      "It started on 3 July 2026, 1 day after the update. " +
        "Its usual level is 84%, so it is now 19 points below that.",
    );
  });

  it("a_game_without_a_usual_level_says_only_since_when", () => {
    const [first = ""] = sampleVerdict().reasons;
    expect(answerLine(sampleVerdict({ reasons: [first] }))).toBe(
      "It started on 3 July 2026, 1 day after the update.",
    );
  });

  it("the_other_levels_give_the_numbers_their_title_leaves_out", () => {
    const back = sampleVerdict({ level: "back", title: "Back to its usual level", lede: "Up." });
    expect(answerLine(back)).toBe("Up. It started on 3 July 2026, 1 day after the update.");
    expect(answerLine(quietVerdict())).toBe(
      "Positive reviews went from 62% to 63% in the 14 days from the update of 2 July 2026. " +
        "The share moved by 1 point. We call a change clear from 5.",
    );
  });

  it("no_sentence_is_lost_or_said_twice", () => {
    for (const verdict of [sampleVerdict(), sampleVerdict({ level: "back" })]) {
      const said = `${answerLine(verdict)} ${howSure(verdict).join(" ")}`;
      for (const line of [...verdict.reasons, verdict.started ?? "", verdict.limit ?? ""]) {
        expect(said.split(line)).toHaveLength(2);
      }
    }
    expect(howSure(sampleVerdict({ limit: null }))).toHaveLength(1);
  });
});

describe("what came out", () => {
  const item = (extra: Partial<Around>): Around => ({
    kind: "update",
    day: "2026-07-02",
    ends: false,
    last: null,
    title: null,
    gid: null,
    percent: null,
    ...extra,
  });

  it("each_kind_has_its_words", () => {
    expect(aroundWords(item({}))).toBe("Update");
    expect(aroundWords(item({ kind: "sale", percent: 40 }))).toBe("Steam sale, 40% off");
    expect(aroundWords(item({ kind: "sale" }))).toBe("Steam sale");
    expect(aroundWords(item({ kind: "awards_week" }))).toBe("Steam Awards week starts");
    expect(aroundWords(item({ kind: "awards_week", ends: true }))).toBe("Steam Awards week ends");
  });

  it("a_post_is_found_by_its_steam_id", () => {
    const post = (id: string): Patch => ({
      date: "2026-07-02",
      title: "Post",
      url: `https://example.com/news/${id}`,
      type: "patch",
      treatment: true,
    });
    expect(postUrl([post("15011"), post("5011")], "5011")).toBe("https://example.com/news/5011");
    expect(postUrl([post("15011")], "5011")).toBeNull();
    expect(postUrl([post("5011")], null)).toBeNull();
  });
});

describe("an update's row", () => {
  it("says_the_change_and_how_sure_we_are", () => {
    expect(rowWords(sampleVerdict())).toEqual({
      change: "Fell from 85% to 65%",
      level: "Clear change",
    });
    expect(rowWords(sampleVerdict({ level: "back", before: 60, after: 84 }))).toEqual({
      change: "Rose from 60% to 84%",
      level: "Back to usual",
    });
    expect(rowWords(quietVerdict({ before: 63 }))).toEqual({
      change: "Stayed at 63%",
      level: "No clear change",
    });
    expect(rowWords(quietVerdict({ level: "no_data", before: null }))).toEqual({
      change: null,
      level: "Not enough data",
    });
  });

  it("waits_for_the_days_to_be_over_and_says_nothing_before_the_verdicts", () => {
    expect(rowWords(null)).toEqual({ change: null, level: "Too soon to tell" });
    expect(rowWords(undefined)).toBeNull();
  });
});
