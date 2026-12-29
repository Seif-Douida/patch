// The game page's updates: the posts that are one update grouped together, newest first. Patches
// within 7 days of the first share one report (the exporter's bundles), so they share one row.

import { joinWords } from "./reports";
import type { Patch, PatchVerdict } from "./types";
import { updateName } from "./updateName";
import { isClear } from "./verdict";

export const FIRST_ROWS = 8; // rows shown before "Show 10 more"
export const MORE_ROWS = 10;

export type Update = {
  start: string; // its first day
  title: string;
  url: string; // its first post
  bundle: string | null;
  report: string | null;
  verdict: PatchVerdict | null;
};

const PATH_OF_EXILE_2 = 2694490;

/** What a game's list of updates can't show, for a studio that posts them elsewhere. */
export function listNote(appid: number): string | null {
  if (appid !== PATH_OF_EXILE_2) return null;
  return (
    "The studio posts most of its small updates on its own forum. We only read its Steam posts, " +
    "so those updates aren't in this list."
  );
}

/** "Devoid of Liberty: 7.2.0 and 7.2.1" for titles that differ only in their last word;
 * otherwise the first title and how many more. An update has its own name (updateName). */
export function windowTitle(posts: readonly string[]): string {
  const titles = posts.map(updateName);
  const [first] = titles;
  if (first === undefined) return "";
  if (titles.length === 1) return first;
  const head = (title: string) => {
    const space = title.lastIndexOf(" ");
    return space > 0 ? title.slice(0, space) : "";
  };
  const shared = head(first);
  if (shared !== "" && titles.every((title) => head(title) === shared)) {
    return `${shared} ${joinWords(titles.map((title) => title.slice(shared.length + 1)))}`;
  }
  return `${first} and ${titles.length - 1} more`;
}

/** The updates, newest first. */
export function updatesOf(patches: readonly Patch[]): Update[] {
  const groups = new Map<string, Patch[]>();
  for (const patch of patches) {
    if (!patch.treatment) continue;
    const key = patch.bundle ?? patch.date;
    groups.set(key, [...(groups.get(key) ?? []), patch]);
  }
  return [...groups.values()]
    .flatMap((group) => {
      const sorted = [...group].sort((a, b) => a.date.localeCompare(b.date));
      const [first] = sorted;
      if (!first) return [];
      return [
        {
          start: first.date,
          title: windowTitle(sorted.map((patch) => patch.title)),
          url: first.url,
          bundle: first.bundle,
          report: sorted.find((patch) => patch.report)?.report ?? null,
          verdict: first.verdict,
        },
      ];
    })
    .sort((a, b) => b.start.localeCompare(a.start));
}

/** Those followed by a clear change. */
export function clearUpdates(updates: readonly Update[]): Update[] {
  return updates.filter(({ verdict }) => verdict !== null && isClear(verdict.level));
}
