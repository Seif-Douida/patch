import { describe, expect, it } from "vitest";

import { askData, askDataPath, seriesOf } from "./askData";
import { loadGame } from "./data";

describe("a game's data for Ask", () => {
  it("holds_its_days_its_posts_and_its_updates_names", () => {
    const game = loadGame(900002);
    const data = askData(game);

    expect(askDataPath(900002)).toBe("/ask/data/900002.json");
    expect(data.days).toHaveLength(game.series.length);
    expect(data.posts).toEqual(game.patches.map((patch) => patch.url));
    expect(data.updates.map(({ bundle }) => bundle)).toEqual(["5012", "5011"]);
    // What the picture reads comes back as it was.
    const read = ({ date, n, pos }: { date: string; n: number; pos: number }) => ({ date, n, pos });
    expect(seriesOf(data).map(read)).toEqual(game.series.map(read));
  });
});
