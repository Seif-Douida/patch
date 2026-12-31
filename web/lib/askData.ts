// What the browser needs of a game to show an answer the way a report's page does: its days for the
// picture, and the studio's posts to link. The build writes one small file per game, and the Ask
// page reads it beside the question.

import { updatesOf } from "./patches";
import type { DayPoint, GameData } from "./types";

export type AskData = {
  days: [date: string, n: number, pos: number][];
  posts: string[]; // the addresses of the studio's posts
  updates: { bundle: string; title: string; url: string }[];
};

export function askDataPath(appid: number): string {
  return `/ask/data/${appid}.json`;
}

export function askData(game: GameData): AskData {
  return {
    days: game.series.map(({ date, n, pos }) => [date, n, pos]),
    posts: game.patches.map(({ url }) => url),
    updates: updatesOf(game.patches).flatMap(({ bundle, title, url }) =>
      bundle === null ? [] : [{ bundle, title, url }],
    ),
  };
}

/** The days as the picture takes them; it works out its own shares. */
export function seriesOf({ days }: AskData): DayPoint[] {
  return days.map(([date, n, pos]) => ({
    date,
    n,
    pos,
    share: null,
    lo: null,
    hi: null,
    sale: false,
    discount: null,
  }));
}
