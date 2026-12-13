# Decision 1 against Gemma as judge: Seif's calibration labels

Decision 1 (`gemini-decision-1`) answers each item as one yes/no question under rubric-decision `6a6b6bfb6fb9`: supported at a probability of at least 0.5. Gemma's verdicts are its cached answers under rubric v2 (`7ded6977a275`); it was asked nothing. The measure is raw agreement with Seif's sure labels, on the items both judges answered.

Rule fixed before the run (ADR-025): A job switches unless the paired 95% interval of (Decision 1 minus Gemma) lies entirely below 0. Here the measure is raw agreement, with a paired bootstrap over items (seed 20261108, 2000 samples).

| Judge | Agreement | Items |
|---|---|---|
| gemini-decision-1 | 87.2% | 47 |
| gemma-4-31b | 85.1% | 47 |

## By question (reported only: it decides nothing)

| Question | Items | gemini-decision-1 | gemma-4-31b |
|---|---|---|---|
| Citation support | 31 | 87.1% | 83.9% |
| Figure faithfulness | 16 | 87.5% | 87.5% |

## Paired difference in agreement

| Pair | Difference | 95% CI |
|---|---|---|
| gemini-decision-1 minus gemma-4-31b | +2.1 points | -6.4 to +10.6 |

**Switch**: the interval doesn't lie entirely below 0.

Seif labelled 46 of the 47 items supported, so this test only catches a large failure (ADR-025). Unsure labels, left out: 13. Sure labels one judge never answered, left out: 0.
