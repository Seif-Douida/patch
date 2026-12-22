# Decision 2 against Decision 1: gold test (450 reviews)

Both models answer prompt d1, one yes/no question per aspect. Decision 1 says yes at 0.5, as the nightly uses it. Decision 2 says yes at 0.15, tuned on gold dev (150 reviews). Truth: Claude's gold labels.

Rule fixed before the run (ADR-025's): Decision 2 replaces Decision 1 unless the paired 95% interval of the difference in macro-F1 lies entirely below 0.

Macro-F1: Decision 2 0.815, Decision 1 0.803, difference +0.012 (-0.030 to +0.060). Reviews Decision 2 didn't answer, counted as no aspect: 0.

**Switch**: the interval doesn't lie entirely below 0.

| Aspect | Gold positives | Decision 2 F1 | Decision 1 F1 |
|---|---|---|---|
| performance | 52 | 0.95 | 0.93 |
| stability_bugs | 46 | 0.95 | 0.88 |
| gameplay_balance | 117 | 0.95 | 0.91 |
| content | 88 | 0.89 | 0.88 |
| monetization | 19 | 0.90 | 0.91 |
| online_servers | 6 | 0.86 | 0.71 |
| story_world | 105 | 0.93 | 0.92 |
| ux_controls | 27 | 0.90 | 0.89 |
| platform_policy | 1 | 0.14 | 0.18 |
| off_topic | 26 | 0.68 | 0.81 |
