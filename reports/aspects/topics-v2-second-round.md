# Topics v2 pilot: second round

`online_servers` and `off_topic` failed the pilot (`topics-v2-pilot.md`): Decision 2 said yes too often, with a cut-off tuned for another prompt. The list then changed: `off_topic` is gone, `community` and `enjoyment` are new. Prompt d3 asks about the new list, and the cut-off is tuned again, on the pilot's 500 reviews: 0.45.

Rules fixed before the run: `online_servers` and the two new topics are judged on 300 new reviews (100 with server words, 100 with community words, 100 random) that the cut-off wasn't tuned on, at the same F1 of 0.80. Reviews picked by their words make agreement read a little high. The other topics must still pass on the pilot.

## On 300 new reviews

| Topic | Claude | Decision 2 | F1 | Verdict |
|---|---|---|---|---|
| enjoyment | 80 | 62 | 0.73 | **fail** |
| online_servers | 38 | 36 | 0.92 | pass |
| community | 39 | 43 | 0.78 | **fail** |

Reviews that name no topic: Claude 45, Decision 2 50, F1 0.91.

## On the pilot's 500 reviews

The cut-off was tuned on these same reviews, so the scores read slightly high.

| Topic | Claude | Decision 2 | F1 | Verdict |
|---|---|---|---|---|
| performance | 69 | 65 | 0.96 | pass |
| stability_bugs | 79 | 76 | 0.90 | pass |
| balance_difficulty | 59 | 53 | 0.89 | pass |
| gameplay_design | 141 | 142 | 0.90 | pass |
| content | 141 | 137 | 0.87 | pass |
| mods | 56 | 56 | 0.96 | pass |
| monetization | 59 | 48 | 0.86 | pass |
| story_characters | 109 | 105 | 0.94 | pass |
| graphics_sound | 91 | 95 | 0.94 | pass |
| ux_controls | 41 | 38 | 0.84 | pass |
| access_drm | 35 | 38 | 0.88 | pass |
| developer_trust | 109 | 106 | 0.92 | pass |
