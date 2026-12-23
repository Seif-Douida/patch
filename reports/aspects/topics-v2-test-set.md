# Topics v2: the test set (1256 reviews)

Claude labelled every review with the 15 topics (guidelines v5.4). They are English and French, two for one, with the same number of ordinary reviews per game: 600 from October's gold set, relabelled, and 150 from the games added in December.

Four topics are too rare to judge on those, so more of their reviews were added: 400 that use a topic's words, and 106 without such words that Gemini Decision 2 gave the topic. Each review is weighted back to its group's share, so the scores describe ordinary reviews.

| Group | Reviews | Share of ordinary reviews |
|---|---|---|
| neither | 668 | 89.3% |
| words:access_drm | 75 | 0.5% |
| words:online_servers | 135 | 1.2% |
| words:mods | 95 | 2.1% |
| words:community | 159 | 4.1% |
| teacher:access_drm | 21 | 0.3% |
| teacher:online_servers | 47 | 0.8% |
| teacher:mods | 7 | 0.1% |
| teacher:community | 49 | 1.6% |

## No person has checked these labels

The plan had a blind audit: Seif labels 150 of these reviews without seeing Claude's labels, and the two are compared. It was dropped on 23 December 2026, after 18 reviews and before any comparison.

So the scores below say how closely two AI models agree. They can't show a mistake that both models make.

## Decision 2 on the test set

Decision 2 (prompt d4) labels the new training set, so this is how good its labels are, with Claude's as the truth. The 95% intervals come from resampling within each group.

| Topic | Test reviews | Share of ordinary reviews | F1 | 95% interval |
|---|---|---|---|---|
| Performance | 178 | 9.8% | 0.96 | 0.92 to 0.98 |
| Stability and bugs | 202 | 9.5% | 0.93 | 0.88 to 0.96 |
| Balance and difficulty | 186 | 8.7% | 0.91 | 0.86 to 0.96 |
| Gameplay and level design | 372 | 23.5% | 0.92 | 0.89 to 0.94 |
| Fun and enjoyment | 373 | 21.7% | 0.82 | 0.78 to 0.85 |
| Content | 290 | 17.3% | 0.90 | 0.86 to 0.93 |
| Mods | 103 | 2.0% | 0.94 | 0.90 to 0.97 |
| Monetization | 112 | 5.1% | 0.87 | 0.79 to 0.93 |
| Online and servers | 183 | 2.6% | 0.81 | 0.73 to 0.89 |
| Community and co-op | 229 | 5.7% | 0.86 | 0.80 to 0.91 |
| Story and characters | 182 | 13.7% | 0.94 | 0.91 to 0.97 |
| Graphics and sound | 195 | 12.3% | 0.94 | 0.90 to 0.97 |
| UX and controls | 82 | 4.7% | 0.87 | 0.79 to 0.93 |
| Access and DRM | 82 | 0.7% | 0.95 | 0.89 to 0.98 |
| Developer trust | 186 | 8.7% | 0.82 | 0.75 to 0.88 |

Mean F1 over the 15 topics: 0.89. Ordinary reviews that name none of the topics: 41%.
