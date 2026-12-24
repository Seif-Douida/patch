// What the last 30 days' negative reviews mention most, against the game's typical month. The
// months are the level's own (lib/level.ts). The model finds what a review is about, not whether
// that part is praise, so the words say "mention" and never "complain".

import { aspectLabel } from "./aspects";
import { isAwardsDay } from "./awards";
import { AWAY, EARLIER_MONTHS, median, MIN_MONTHS, monthEndingAt } from "./level";
import type { AspectSeries } from "./types";

/** Fewer negative reviews than this can't say what they are about. */
export const MIN_NEGATIVE = 50;
export const TOPICS_SHOWN = 3;
// Fun and enjoyment doesn't say what is wrong.
const NOT_A_TOPIC: ReadonlySet<string> = new Set(["enjoyment"]);

export type Topic = { code: string; label: string; now: number; usual: number | null };

export type NegativeTopics = { n: number; title: string; topics: Topic[] };

/** "Developer trust" inside a sentence; "UX and controls" keeps its capitals. */
function inSentence(label: string): string {
  return /^[A-Z][A-Z]/.test(label) ? label : label.charAt(0).toLowerCase() + label.slice(1);
}

function titleOf(top: Topic | undefined, leads: boolean): string {
  if (!top) return "No topic stands out in negative reviews";
  const name = inSentence(top.label);
  const start = leads
    ? `Negative reviews mention ${name} the most`
    : `Negative reviews often mention ${name}`;
  if (top.usual === null) return start;
  const points = top.now - top.usual;
  if (Math.abs(points) < AWAY) return `${start}, about as much as in a typical month`;
  return `${start}, ${points > 0 ? "more" : "less"} than in a typical month`;
}

/** The topics of the 30 days ending on `end`; null on a night without a model. */
export function negativeTopics(
  aspects: AspectSeries | null | undefined,
  end: string,
  weak: ReadonlySet<string>,
): NegativeTopics | null {
  if (!aspects || aspects.days.length === 0) return null;

  const month = (back: number) => {
    const { from, to } = monthEndingAt(end, back);
    const days = aspects.days.filter(
      (day) => day.date >= from && day.date <= to && !isAwardsDay(day.date),
    );
    const n = days.reduce((sum, day) => sum + day.scored[0], 0);
    const share = (i: number) => days.reduce((sum, day) => sum + (day.neg[i] ?? 0), 0) / n;
    return { n, share };
  };

  const current = month(0);
  if (current.n < MIN_NEGATIVE) {
    return {
      n: current.n,
      title: "Too few negative reviews to say what they mention",
      topics: [],
    };
  }
  const earlier = Array.from({ length: EARLIER_MONTHS }, (_, i) => month(i + 1)).filter(
    ({ n }) => n >= MIN_NEGATIVE,
  );
  const mentioned = aspects.codes.map((code, i) => ({ code, i, share: current.share(i) }));
  const hidden = mentioned.filter(({ code }) => NOT_A_TOPIC.has(code) || weak.has(code));
  const shown = mentioned.filter((topic) => topic.share > 0 && !hidden.includes(topic));
  const topShare = Math.max(...shown.map(({ share }) => share));
  const topics = shown
    .sort((a, b) => b.share - a.share)
    .slice(0, TOPICS_SHOWN)
    .map(({ code, i, share }) => ({
      code,
      label: aspectLabel(code),
      now: Math.round(share * 100),
      usual:
        earlier.length >= MIN_MONTHS
          ? Math.round(median(earlier.map((m) => m.share(i))) * 100)
          : null,
    }));
  // "The most" has to hold against the topics the page leaves out, too.
  const leads = hidden.every(({ share }) => share < topShare);
  return { n: current.n, title: titleOf(topics[0], leads), topics };
}
