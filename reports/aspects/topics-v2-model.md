# Topics v2: the model

S0 (TF-IDF and logistic regression), version 20261223T124912Z, trained on 26998 reviews labelled by Gemini Decision 2. The test set is Claude's labels (1256 reviews, [report](topics-v2-test-set.md)), weighted back to ordinary reviews; no person has checked them. No test review was trained on, and the cuts were tuned on training reviews.

| Topic | Test reviews | Share of ordinary reviews | Model F1 | 95% interval | Decision 2 F1 | Model F1 against Decision 2 |
|---|---|---|---|---|---|---|
| Performance | 178 | 9.8% | 0.79 | 0.72 to 0.85 | 0.96 | 0.83 |
| Stability and bugs | 202 | 9.5% | 0.79 | 0.72 to 0.85 | 0.93 | 0.74 |
| Balance and difficulty | 186 | 8.7% | 0.68 | 0.59 to 0.75 | 0.91 | 0.67 |
| Gameplay and level design | 372 | 23.5% | 0.81 | 0.77 to 0.85 | 0.92 | 0.81 |
| Fun and enjoyment | 373 | 21.7% | 0.70 | 0.65 to 0.75 | 0.82 | 0.79 |
| Content | 290 | 17.3% | 0.70 | 0.64 to 0.75 | 0.90 | 0.70 |
| Mods | 103 | 2.0% | 0.86 | 0.81 to 0.91 | 0.94 | 0.79 |
| Monetization | 112 | 5.1% | 0.71 | 0.59 to 0.80 | 0.87 | 0.61 |
| Online and servers | 183 | 2.6% | 0.57 | 0.49 to 0.65 | 0.81 | 0.63 |
| Community and co-op | 229 | 5.7% | 0.66 | 0.59 to 0.73 | 0.86 | 0.61 |
| Story and characters | 182 | 13.7% | 0.79 | 0.73 to 0.84 | 0.94 | 0.81 |
| Graphics and sound | 195 | 12.3% | 0.79 | 0.73 to 0.85 | 0.94 | 0.75 |
| UX and controls | 82 | 4.7% | 0.59 | 0.47 to 0.69 | 0.87 | 0.50 |
| Access and DRM | 82 | 0.7% | 0.46 | 0.35 to 0.60 | 0.95 | 0.52 |
| Developer trust | 186 | 8.7% | 0.60 | 0.51 to 0.68 | 0.82 | 0.68 |

Mean F1 over the 15 topics: model 0.70 (0.68 to 0.72), Decision 2 0.89. The last column is on 3000 training reviews held out, with Decision 2's labels as the truth (mean 0.70).

Ordinary reviews that give no reason: 41% by Claude's labels, 47% by the model's.
