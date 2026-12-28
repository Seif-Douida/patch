import { describe, expect, it } from "vitest";

import { updateName } from "./updateName";

describe("updateName", () => {
  it.each([
    ["Path of Exile 2 Fully Releases Soon - What You Need to Know", "Path of Exile 2 Full Release"],
    [
      "Path of Exile 2: Return of the Ancients Launches Soon",
      "Path of Exile 2: Return of the Ancients",
    ],
    [
      "Path of Exile 2: The Last of the Druids Launches Soon",
      "Path of Exile 2: The Last of the Druids",
    ],
    ["The Third Edict Launch Twitch Drops and New Discord Quest", "The Third Edict"],
    ["Path of Exile 2: Dawn of the Hunt Twitch Drops", "Path of Exile 2: Dawn of the Hunt"],
    [
      "Path of Exile 2 Launches in Early Access Soon - What You Need to Know",
      "Path of Exile 2 Early Access Launch",
    ],
  ])("an_update_known_by_an_announcement_gets_its_own_name: %s", (title, name) => {
    expect(updateName(title)).toBe(name);
  });

  it.each([
    "Path of Exile 2: Forbidden Rites Patch Notes and Item Filter Information",
    "0.5.4b Patch Notes",
    "Hades II v1.0 Is Now Available!",
    "v1.0 Launch Update - Patch Notes",
    "Into the Unjust - Out Now!",
    "Twitch Drops",
    "",
  ])("any_other_title_stays_as_the_studio_wrote_it: %s", (title) => {
    expect(updateName(title)).toBe(title);
  });
});
