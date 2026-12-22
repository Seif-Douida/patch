# Topics v2 pilot (500 reviews)

Claude (guidelines v5) and Gemini Decision 2 (prompt d2, yes at a probability of at least 0.15) labelled the same reviews apart: 350 random ones and up to 50 found by keyword for each of access_drm, developer_trust and mods.

Rule fixed before the run: a topic passes at an F1 of 0.80 or more between the two labellers.

| Topic | Claude | Decision 2 | F1 | Verdict |
|---|---|---|---|---|
| performance | 69 | 71 | 0.94 | pass |
| stability_bugs | 79 | 82 | 0.91 | pass |
| balance_difficulty | 59 | 64 | 0.91 | pass |
| gameplay_design | 141 | 170 | 0.89 | pass |
| content | 141 | 169 | 0.86 | pass |
| mods | 56 | 61 | 0.92 | pass |
| monetization | 59 | 59 | 0.86 | pass |
| online_servers | 7 | 16 | 0.61 | **fail** |
| story_characters | 109 | 115 | 0.91 | pass |
| graphics_sound | 91 | 100 | 0.91 | pass |
| ux_controls | 41 | 54 | 0.84 | pass |
| access_drm | 35 | 40 | 0.88 | pass |
| developer_trust | 109 | 123 | 0.90 | pass |
| off_topic | 22 | 36 | 0.69 | **fail** |

Joined, for comparison:

| Topic | Claude | Decision 2 | F1 |
|---|---|---|---|
| gameplay_balance | 153 | 181 | 0.90 |
| story_world | 139 | 152 | 0.91 |
| platform_policy | 126 | 141 | 0.90 |

Gameplay and balance **is split in two**: a split needs both halves to pass.
