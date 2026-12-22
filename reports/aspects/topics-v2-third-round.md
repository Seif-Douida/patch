# Topics v2 pilot: third round

`enjoyment` and `community` failed the second round (`topics-v2-second-round.md`), mostly because of the prompt's wording. Prompt d4 defines them by meaning. Claude labelled the two again on the second round's 300 reviews, and each has its own cut-off, tuned there. For the other 13 topics Decision 2 still says yes at 0.45.

Rules fixed before the run: the two are judged on 200 new reviews (100 with community words, 100 random), at the same F1 of 0.80. It's their last try: a topic that fails is dropped. Reviews picked by their words make agreement read a little high.

## On 200 new reviews

| Topic | Cut-off | Claude | Decision 2 | F1 | Verdict |
|---|---|---|---|---|---|
| enjoyment | 0.15 | 69 | 66 | 0.84 | pass |
| community | 0.2 | 33 | 32 | 0.83 | pass |

All 15 topics stay.

Reviews that name no topic: Claude 47, Decision 2 53, F1 0.94.

## The other 13 topics

The other 13 topics hold on the second round's 300 reviews: mean F1 0.89 with d4, 0.89 with d3 (d4 may cost them 0.02).

On the 200 new reviews, for information (they passed on the pilot):

| Topic | Claude | Decision 2 | F1 |
|---|---|---|---|
| performance | 27 | 26 | 0.94 |
| stability_bugs | 28 | 22 | 0.88 |
| balance_difficulty | 28 | 19 | 0.81 |
| gameplay_design | 75 | 76 | 0.93 |
| content | 59 | 65 | 0.87 |
| mods | 25 | 23 | 0.96 |
| monetization | 22 | 15 | 0.81 |
| online_servers | 6 | 4 | 0.80 |
| story_characters | 60 | 59 | 0.92 |
| graphics_sound | 49 | 48 | 0.93 |
| ux_controls | 13 | 12 | 0.64 |
| access_drm | 3 | 3 | 1.00 |
| developer_trust | 49 | 50 | 0.85 |
