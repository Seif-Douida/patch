// @vitest-environment node
import { describe, expect, it } from "vitest";

import { askData } from "@/lib/askData";
import { loadGame } from "@/lib/data";

import { GET, generateStaticParams } from "./route";

describe("the Ask page's data files", () => {
  it("there_is_one_for_each_game_ask_offers", async () => {
    expect(generateStaticParams()).toEqual([{ file: "900001.json" }, { file: "900002.json" }]);

    const request = new Request("https://example.test/ask/data/900002.json");
    const response = await GET(request, { params: Promise.resolve({ file: "900002.json" }) });
    expect(await response.json()).toEqual(askData(loadGame(900002)));
  });
});
