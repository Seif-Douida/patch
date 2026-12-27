import type { Verdict } from "./types";

/** An invented verdict: a fall that started a day after the update. */
export function sampleVerdict(extra: Partial<Verdict> = {}): Verdict {
  return {
    version: "v3",
    level: "clear",
    title: "Positive reviews fell from 85% to 65%",
    lede: "Positive reviews fell from 85% to 65% in the 14 days from the update of 2 July 2026.",
    before: 85,
    after: 65,
    usual: 84,
    reasons: [
      "This game rarely moves that much by itself in weeks without an update.",
      "Its usual level is 84%, so it is now 19 points below that.",
    ],
    started: "It started on 3 July 2026, 1 day after the update.",
    start_first: "2026-07-03",
    start_last: "2026-07-03",
    around: [
      {
        kind: "update",
        day: "2026-07-02",
        ends: false,
        last: null,
        title: "Patch 0.9.4",
        gid: "5011",
        percent: null,
      },
      {
        kind: "sale",
        day: "2026-07-03",
        ends: false,
        last: null,
        title: null,
        gid: null,
        percent: 40,
      },
    ],
    around_more: 0,
    around_note: "Being close to a change doesn't make something its cause.",
    complaints: [{ aspect: "stability_bugs", before: 1.5, after: 17.5 }],
    complaints_note: null,
    also: ["31% of negative reviews mention an update, against 9% before."],
    marks: [],
    limit: "We don't name a cause.",
    ...extra,
  };
}

/** One with nothing to add: no clear change. */
export function quietVerdict(extra: Partial<Verdict> = {}): Verdict {
  return sampleVerdict({
    level: "none",
    title: "No clear change",
    lede: "Positive reviews went from 62% to 63% in the 14 days from the update of 2 July 2026.",
    before: 62,
    after: 63,
    reasons: ["The share moved by 1 point. We call a change clear from 5."],
    started: null,
    start_first: null,
    start_last: null,
    around: [],
    around_note: null,
    complaints: [],
    also: [],
    limit: null,
    ...extra,
  });
}
