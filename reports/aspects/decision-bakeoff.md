# Decision 1 against Gemma: gold dev (150 reviews)

Decision 1 (`gemini-decision-1`) labels each review with prompt d1 (hash `867ce34a7077`): one yes/no question per aspect, yes at a probability of at least 0.5. The baseline, selfhosted-gemma-4-31b (`gemma-31b`), is scored from its cached prompt v1 labels (hash `8cc55341955d`); it was asked nothing. Truth: Claude's gold labels. Cleaning c1. Macro-F1 averages all 10 aspects; an aspect with no gold positives in dev scores 0 for both. A review without a label counts as no aspect.

Rule fixed before the run (ADR-025): A job switches unless the paired 95% interval of (Decision 1 minus Gemma) lies entirely below 0. Here the measure is macro-F1 on gold dev, with the October bake-off's paired bootstrap.

| Labeller | Model | Macro-F1 (95% CI) | Unlabeled |
|---|---|---|---|
| gemini-decision-1 | `gemini-decision-1` | 0.891 (0.661 to 0.915) | 0 |
| selfhosted-gemma-4-31b | `gemma-31b` | 0.875 (0.638 to 0.906) | 0 |

## Per aspect

| Aspect | Gold positives | gemini-decision-1 P | R | F1 | selfhosted-gemma-4-31b P | R | F1 |
|---|---|---|---|---|---|---|---|
| performance | 14 | 1.00 | 0.93 | 0.96 | 1.00 | 0.93 | 0.96 |
| stability_bugs | 10 | 1.00 | 0.70 | 0.82 | 1.00 | 0.80 | 0.89 |
| gameplay_balance | 41 | 0.94 | 0.83 | 0.88 | 0.95 | 0.90 | 0.93 |
| content | 29 | 0.81 | 0.76 | 0.79 | 0.86 | 0.62 | 0.72 |
| monetization | 3 | 1.00 | 1.00 | 1.00 | 0.75 | 1.00 | 0.86 |
| online_servers | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| story_world | 41 | 0.90 | 0.93 | 0.92 | 0.95 | 0.93 | 0.94 |
| ux_controls | 9 | 0.70 | 0.78 | 0.74 | 0.55 | 0.67 | 0.60 |
| platform_policy | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| off_topic | 11 | 0.89 | 0.73 | 0.80 | 0.90 | 0.82 | 0.86 |

## By language (reported only: it decides nothing)

Each macro-F1 averages all ten aspects, so an aspect with no gold positives in a language scores 0 there for both, and small languages score low.

| Language | Reviews | gemini-decision-1 macro-F1 | selfhosted-gemma-4-31b macro-F1 |
|---|---|---|---|
| english | 102 | 0.798 | 0.757 |
| french | 48 | 0.777 | 0.812 |

## Paired difference in macro-F1

| Pair | Difference | 95% CI |
|---|---|---|
| gemini-decision-1 minus selfhosted-gemma-4-31b | +0.016 | -0.024 to +0.058 |

**Switch**: the interval doesn't lie entirely below 0.
