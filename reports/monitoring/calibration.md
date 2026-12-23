# Drift thresholds, calibrated on past weeks

164 weeks measured, 0 skipped (fewer than 200 reviews). Each threshold is its statistic's 99th percentile over the weeks measured (Phase 7 design D2).

| Rule | Statistic | p50 | p90 | p95 | p99 | Threshold | Weeks above it | Weeks measured |
|---|---|---|---|---|---|---|---|---|
| drift_language | language_psi | 0.037 | 0.201 | 0.232 | 0.283 | 0.2833 | 2 | 164 |
| drift_length | length_psi | 0.011 | 0.174 | 0.234 | 0.304 | 0.3041 | 2 | 164 |
| drift_embedding | embedding_auc | 0.675 | 0.922 | 0.927 | 0.936 | 0.9362 | 2 | 164 |
| drift_aspects | aspect_max_change | 6.971 | 23.651 | 26.399 | 30.297 | 30.3 | 2 | 164 |
| drift_confidence | uncertain_change | 2.387 | 4.598 | 4.927 | 5.409 | 5.409 | 2 | 164 |

The embedding statistic needs each week's e5 vectors from the review index, which holds the reviews of 20 words or more (ADR-022): it is measured on the weeks the index covers, the other statistics on every week.
