# Phase 4 causal benchmark

Known effects injected into real quiet stretches of review history (design D12): each
method's error and 90% interval behaviour, measured where the truth is known.

| Run | |
|---|---|
| trials per cell | 200 |
| seed | 20261021 |
| snapshot (max run id) | 93 |
| effects version | e4 |
| tracked games | 15 |
| comparison games | 30 |
| quiet windows | 1705 |
| dry run | False |

## The rule (ADR-007, fixed before the first run)

Among methods whose 90% intervals contain the injected effect in 85% to 95% of the
positive-share trials (non-zero effects) and whose false-alarm rate at an injected 0
is at most 10%, the default is the one with the lower RMSE. With none, interrupted time
series, and the method note says its intervals weren't validated.

| Method | Coverage | False alarms at 0 | RMSE (points) |
|---|---|---|---|
| its | 87% | 7% | 2.40 |
| synth | 90% | 7% | 2.44 |

Default method: its (eligible: its, synth; lowest RMSE: its).

## Both methods on the same trials

The 8585 positive-share trials where both methods had an estimate (the rule above counts each method's own).

| Method | Trials | Coverage | False alarms at 0 | RMSE (points) |
|---|---|---|---|---|
| its | 8585 | 87% | 7% | 2.40 |
| synth | 8585 | 90% | 7% | 2.49 |

Synthetic control fell back to interrupted time series in 27% of its trials (another patch in its fit window, fewer than 5 qualifying comparison games, or a twin that didn't track).

Interrupted time series' intervals are calibrated on quiet dates in the game's own past (ADR-007 amendment 1); 10% of its trials had no estimate (too little quiet history to calibrate, or too few reviews).

## Where only synthetic control has a range

Positive-share trials without enough quiet history to calibrate interrupted time series. When that is the default, the site serves these windows synthetic control's estimate.

| Trials | Coverage | False alarms at 0 | RMSE (points) |
|---|---|---|---|
| 601 | 94% | 9% | 1.51 |

## Windows no design was chosen on

The current form of interrupted time series was chosen among four on windows starting before 1 April 2026 (ADR-007 amendment 2). The later ones played no part, so they are the fairer test. Positive share, every effect, shape and horizon.

| Windows | Method | Trials | Coverage | False alarms at 0 | RMSE (points) |
|---|---|---|---|---|---|
| before 1 April 2026 | its | 4657 | 86% | 9% | 2.55 |
| before 1 April 2026 | synth | 5258 | 91% | 7% | 2.56 |
| from 1 April 2026 | its | 3928 | 87% | 5% | 2.21 |
| from 1 April 2026 | synth | 3928 | 90% | 9% | 2.27 |

## Windows with a volume spike

10% of the trials ran on a window with a volume spike: the site's `volume_spike` flag, a day in the horizon with reviews 3 SD above the 28 days before (log scale). Quiet windows avoid patches and Steam's seasonal sales, so these are events neither list holds: a game's own discount before 30 Sep 2026, an anniversary, an update the classifier didn't mark as a patch. The rule above pools them, as the nightly estimates meet them; the table shows how much less a flagged estimate can be trusted. Bias and RMSE in points (positive share) or percent (volume).

| Outcome | Method | Volume spike | Trials | Bias | RMSE | Coverage | False alarms at 0 |
|---|---|---|---|---|---|---|---|
| Positive share | its | no | 7728 | -0.37 | 2.41 | 88% | 6% |
| Positive share | its | yes | 857 | +0.24 | 2.31 | 79% | 19% |
| Positive share | synth | no | 8263 | -0.19 | 2.43 | 91% | 7% |
| Positive share | synth | yes | 923 | +0.35 | 2.50 | 89% | 15% |
| Volume | its | no | 2973 | -6.71 | 19.98 | 99% | 1% |
| Volume | its | yes | 278 | +49.93 | 71.60 | 63% | 28% |
| Volume | synth | no | 3128 | -2.34 | 18.59 | 94% | 3% |
| Volume | synth | yes | 285 | +47.96 | 70.22 | 64% | 30% |

Causal wording on volume-spike windows (Phase 5): blocked. The default method raised false alarms on 19% of 113 spike-window trials at an injected 0 (allowed: at most 10% over at least 20 trials).

## Soon after another update

Dates 1 to 13 days after an update of the game, with none on them or in the 14 days from them, and nothing injected: the site's `close_update` flag. The level before the date rests on the few days since the last update, so ordinary swings look like effects more often. Synthetic control isn't possible there, so both methods serve interrupted time series. These dates aren't in the rule above.

Causal wording on an update that came 1 to 13 days after another: allowed. The default method raised false alarms on 7% of 320 trials (allowed: at most 10% over at least 20 trials).

## After a Steam Awards week

Dates 1 to 28 days after the week Steam Awards nominations open, when almost every game's share rises, with no update on them and nothing injected: the site's `after_awards` flag. The week itself is never counted (ADR-007 amendment 3). The quiet windows hold no sale, so these dates aren't in the rule above. They come from 22 Decembers of a game, so neighbouring dates share their reviews.

| Days | Method | Trials | False alarms | RMSE (points) |
|---|---|---|---|---|
| 7 | its | 110 | 11% | 2.55 |
| 7 | synth | 150 | 7% | 2.36 |
| 14 | its | 108 | 16% | 2.58 |
| 14 | synth | 148 | 11% | 2.24 |

Causal wording on an update 1 to 28 days after a Steam Awards week: blocked. The default method raised false alarms on 13% of 218 trials (allowed: at most 10% over at least 20 trials).

## Just before a Steam Awards week

Dates whose days after run into the week, with no update on them and nothing injected. The estimate rests on the days left, at least half of them; with fewer there is none. They come from 29 Novembers of a game.

| Days | Method | Trials | False alarms | RMSE (points) |
|---|---|---|---|---|
| 7 | its | 61 | 7% | 4.30 |
| 7 | synth | 80 | 10% | 3.78 |
| 14 | its | 136 | 7% | 1.84 |
| 14 | synth | 173 | 6% | 1.97 |

## By the game's reviews a day

Positive share, every effect, shape and horizon.

| Reviews a day | Method | Trials | Coverage | False alarms at 0 | RMSE (points) |
|---|---|---|---|---|---|
| under 50 | its | 2482 | 89% | 4% | 3.21 |
| under 50 | synth | 2551 | 90% | 7% | 3.24 |
| 50-150 | its | 3777 | 85% | 10% | 2.40 |
| 50-150 | synth | 3964 | 89% | 8% | 2.45 |
| over 150 | its | 2326 | 87% | 6% | 0.98 |
| over 150 | synth | 2671 | 93% | 7% | 1.23 |

## Positive share (points)

A range that leaves out 0 is a false alarm at an effect of 0 and a change seen at any other. The true average is what the effect came to over the horizon: a fading drop leaves less than a lasting one, and a share stops at 0% and 100%.

| Method | Horizon | Effect | Shape | True average | n | Bias | RMSE | Coverage | False alarms | Seen |
|---|---|---|---|---|---|---|---|---|---|---|
| its | 7 | -35 | fade | -15.92 | 182 | +0.06 | +2.67 | 81% | - | 99% |
| its | 7 | -35 | ramp | -19.99 | 182 | -0.66 | +3.17 | 75% | - | 100% |
| its | 7 | -35 | step | -34.97 | 181 | -0.26 | +3.35 | 70% | - | 100% |
| its | 7 | -20 | fade | -9.10 | 188 | +0.27 | +2.81 | 82% | - | 81% |
| its | 7 | -20 | ramp | -11.43 | 181 | -0.51 | +3.20 | 86% | - | 92% |
| its | 7 | -20 | step | -20.00 | 184 | -0.27 | +3.08 | 80% | - | 100% |
| its | 7 | -10 | fade | -4.55 | 178 | -0.09 | +2.55 | 89% | - | 58% |
| its | 7 | -10 | ramp | -5.71 | 184 | -0.68 | +2.89 | 85% | - | 77% |
| its | 7 | -10 | step | -10.00 | 180 | -0.38 | +2.70 | 85% | - | 89% |
| its | 7 | -5 | fade | -2.28 | 180 | -0.27 | +2.32 | 93% | - | 43% |
| its | 7 | -5 | ramp | -2.86 | 180 | -0.46 | +2.32 | 90% | - | 54% |
| its | 7 | -5 | step | -5.00 | 182 | -0.19 | +2.75 | 86% | - | 70% |
| its | 7 | -2 | fade | -0.91 | 188 | -0.34 | +2.14 | 93% | - | 19% |
| its | 7 | -2 | ramp | -1.14 | 182 | -0.34 | +2.61 | 92% | - | 16% |
| its | 7 | -2 | step | -2.00 | 184 | -0.50 | +2.52 | 87% | - | 32% |
| its | 7 | +0 | none | +0.00 | 552 | -0.24 | +2.42 | 94% | 6% | - |
| its | 7 | +5 | fade | +2.09 | 180 | -0.43 | +2.62 | 90% | - | 38% |
| its | 7 | +5 | ramp | +2.66 | 183 | -0.27 | +2.50 | 92% | - | 43% |
| its | 7 | +5 | step | +4.36 | 178 | -0.45 | +2.42 | 92% | - | 67% |
| its | 7 | +10 | fade | +3.64 | 180 | -0.28 | +2.48 | 88% | - | 66% |
| its | 7 | +10 | ramp | +4.50 | 181 | +0.10 | +2.09 | 94% | - | 66% |
| its | 7 | +10 | step | +6.76 | 177 | -0.32 | +2.29 | 88% | - | 88% |
| its | 14 | -35 | fade | -8.73 | 178 | -0.30 | +1.78 | 88% | - | 93% |
| its | 14 | -35 | ramp | -27.46 | 178 | -0.49 | +2.67 | 79% | - | 100% |
| its | 14 | -35 | step | -34.96 | 174 | -0.21 | +2.58 | 76% | - | 100% |
| its | 14 | -20 | fade | -4.99 | 184 | -0.07 | +2.13 | 86% | - | 72% |
| its | 14 | -20 | ramp | -15.71 | 176 | -0.25 | +2.36 | 84% | - | 100% |
| its | 14 | -20 | step | -20.00 | 180 | -0.35 | +2.28 | 79% | - | 100% |
| its | 14 | -10 | fade | -2.50 | 169 | -0.49 | +2.30 | 86% | - | 50% |
| its | 14 | -10 | ramp | -7.86 | 177 | -0.32 | +2.30 | 81% | - | 89% |
| its | 14 | -10 | step | -10.00 | 171 | -0.36 | +2.15 | 87% | - | 95% |
| its | 14 | -5 | fade | -1.25 | 173 | -0.24 | +1.68 | 88% | - | 23% |
| its | 14 | -5 | ramp | -3.93 | 175 | -0.28 | +1.86 | 89% | - | 73% |
| its | 14 | -5 | step | -5.00 | 177 | -0.43 | +2.27 | 88% | - | 78% |
| its | 14 | -2 | fade | -0.50 | 180 | -0.42 | +2.00 | 91% | - | 16% |
| its | 14 | -2 | ramp | -1.57 | 168 | -0.43 | +2.07 | 89% | - | 32% |
| its | 14 | -2 | step | -2.00 | 179 | -0.44 | +2.25 | 92% | - | 45% |
| its | 14 | +0 | none | +0.00 | 535 | -0.36 | +2.23 | 92% | 8% | - |
| its | 14 | +5 | fade | +1.15 | 174 | -0.41 | +2.22 | 91% | - | 22% |
| its | 14 | +5 | ramp | +3.53 | 177 | -0.22 | +2.11 | 92% | - | 60% |
| its | 14 | +5 | step | +4.36 | 170 | -0.44 | +1.66 | 89% | - | 71% |
| its | 14 | +10 | fade | +2.04 | 171 | -0.33 | +1.76 | 88% | - | 44% |
| its | 14 | +10 | ramp | +5.68 | 177 | -0.11 | +1.91 | 93% | - | 85% |
| its | 14 | +10 | step | +6.66 | 175 | -0.34 | +1.86 | 90% | - | 94% |
| synth | 7 | -35 | fade | -15.92 | 183 | +0.12 | +2.70 | 87% | - | 97% |
| synth | 7 | -35 | ramp | -19.99 | 183 | -0.47 | +3.32 | 78% | - | 100% |
| synth | 7 | -35 | step | -34.97 | 181 | -0.26 | +3.35 | 70% | - | 100% |
| synth | 7 | -20 | fade | -9.10 | 192 | +0.20 | +2.71 | 96% | - | 77% |
| synth | 7 | -20 | ramp | -11.43 | 194 | -0.23 | +3.16 | 93% | - | 90% |
| synth | 7 | -20 | step | -20.00 | 192 | -0.03 | +3.23 | 82% | - | 99% |
| synth | 7 | -10 | fade | -4.55 | 194 | -0.07 | +2.53 | 95% | - | 54% |
| synth | 7 | -10 | ramp | -5.71 | 193 | -0.46 | +2.87 | 91% | - | 69% |
| synth | 7 | -10 | step | -10.00 | 191 | -0.21 | +2.59 | 93% | - | 90% |
| synth | 7 | -5 | fade | -2.28 | 191 | -0.16 | +2.33 | 92% | - | 31% |
| synth | 7 | -5 | ramp | -2.86 | 194 | -0.33 | +2.33 | 92% | - | 42% |
| synth | 7 | -5 | step | -5.00 | 192 | +0.07 | +2.80 | 92% | - | 69% |
| synth | 7 | -2 | fade | -0.91 | 197 | -0.16 | +2.19 | 94% | - | 14% |
| synth | 7 | -2 | ramp | -1.14 | 193 | -0.06 | +2.57 | 95% | - | 14% |
| synth | 7 | -2 | step | -2.00 | 192 | -0.25 | +2.75 | 92% | - | 23% |
| synth | 7 | +0 | none | +0.00 | 582 | -0.09 | +2.47 | 94% | 6% | - |
| synth | 7 | +5 | fade | +2.09 | 191 | -0.18 | +2.63 | 95% | - | 32% |
| synth | 7 | +5 | ramp | +2.66 | 193 | -0.22 | +2.55 | 95% | - | 31% |
| synth | 7 | +5 | step | +4.36 | 194 | -0.28 | +2.31 | 92% | - | 64% |
| synth | 7 | +10 | fade | +3.64 | 193 | -0.01 | +2.48 | 91% | - | 60% |
| synth | 7 | +10 | ramp | +4.50 | 193 | +0.04 | +2.22 | 95% | - | 65% |
| synth | 7 | +10 | step | +6.76 | 193 | -0.17 | +2.25 | 87% | - | 88% |
| synth | 14 | -35 | fade | -8.73 | 188 | -0.16 | +1.91 | 95% | - | 73% |
| synth | 14 | -35 | ramp | -27.46 | 178 | -0.49 | +2.67 | 79% | - | 100% |
| synth | 14 | -35 | step | -34.96 | 174 | -0.21 | +2.58 | 76% | - | 100% |
| synth | 14 | -20 | fade | -4.99 | 192 | +0.07 | +2.34 | 97% | - | 45% |
| synth | 14 | -20 | ramp | -15.71 | 194 | -0.00 | +2.45 | 92% | - | 96% |
| synth | 14 | -20 | step | -20.00 | 193 | -0.13 | +2.33 | 87% | - | 100% |
| synth | 14 | -10 | fade | -2.50 | 194 | -0.29 | +2.20 | 97% | - | 27% |
| synth | 14 | -10 | ramp | -7.86 | 193 | -0.13 | +2.28 | 92% | - | 80% |
| synth | 14 | -10 | step | -10.00 | 190 | -0.15 | +2.11 | 91% | - | 95% |
| synth | 14 | -5 | fade | -1.25 | 191 | -0.10 | +1.94 | 93% | - | 19% |
| synth | 14 | -5 | ramp | -3.93 | 193 | -0.17 | +2.00 | 94% | - | 58% |
| synth | 14 | -5 | step | -5.00 | 192 | -0.06 | +2.34 | 91% | - | 80% |
| synth | 14 | -2 | fade | -0.50 | 197 | -0.18 | +2.06 | 91% | - | 12% |
| synth | 14 | -2 | ramp | -1.57 | 191 | -0.09 | +2.21 | 89% | - | 21% |
| synth | 14 | -2 | step | -2.00 | 192 | -0.07 | +2.37 | 90% | - | 32% |
| synth | 14 | +0 | none | +0.00 | 580 | -0.18 | +2.26 | 91% | 9% | - |
| synth | 14 | +5 | fade | +1.15 | 191 | -0.05 | +2.41 | 86% | - | 26% |
| synth | 14 | +5 | ramp | +3.53 | 192 | -0.13 | +2.17 | 92% | - | 52% |
| synth | 14 | +5 | step | +4.36 | 193 | -0.27 | +1.82 | 92% | - | 77% |
| synth | 14 | +10 | fade | +2.04 | 192 | -0.07 | +1.84 | 93% | - | 32% |
| synth | 14 | +10 | ramp | +5.68 | 193 | +0.03 | +1.89 | 95% | - | 82% |
| synth | 14 | +10 | step | +6.66 | 192 | -0.01 | +1.91 | 87% | - | 94% |

## Volume (percent)

A range that leaves out 0 is a false alarm at an effect of 0 and a change seen at any other. The true average is what the effect came to over the horizon: a fading drop leaves less than a lasting one, and a share stops at 0% and 100%.

| Method | Horizon | Effect | Shape | True average | n | Bias | RMSE | Coverage | False alarms | Seen |
|---|---|---|---|---|---|---|---|---|---|---|
| its | 7 | -25 | fade | -11.69 | 186 | -1.86 | +25.37 | 97% | - | 16% |
| its | 7 | -25 | ramp | -14.58 | 177 | -3.41 | +25.95 | 96% | - | 24% |
| its | 7 | -25 | step | -25.00 | 184 | -2.39 | +16.69 | 98% | - | 43% |
| its | 7 | -10 | fade | -4.60 | 187 | -2.18 | +31.64 | 95% | - | 7% |
| its | 7 | -10 | ramp | -5.76 | 177 | -0.63 | +34.26 | 96% | - | 7% |
| its | 7 | -10 | step | -10.00 | 186 | +4.04 | +33.35 | 96% | - | 12% |
| its | 7 | +0 | none | +0.00 | 550 | -3.83 | +27.39 | 96% | 4% | - |
| its | 14 | -25 | fade | -6.55 | 184 | -1.79 | +27.55 | 97% | - | 5% |
| its | 14 | -25 | ramp | -19.96 | 173 | -1.83 | +23.27 | 94% | - | 21% |
| its | 14 | -25 | step | -25.00 | 176 | -2.35 | +18.58 | 98% | - | 33% |
| its | 14 | -10 | fade | -2.54 | 178 | -1.82 | +33.53 | 97% | - | 4% |
| its | 14 | -10 | ramp | -7.90 | 172 | -1.31 | +33.54 | 95% | - | 8% |
| its | 14 | -10 | step | -10.00 | 183 | +4.17 | +31.32 | 95% | - | 8% |
| its | 14 | +0 | none | +0.00 | 538 | -3.64 | +28.59 | 97% | 3% | - |
| synth | 7 | -25 | fade | -11.69 | 190 | +1.25 | +23.60 | 92% | - | 17% |
| synth | 7 | -25 | ramp | -14.58 | 188 | +1.04 | +24.62 | 96% | - | 27% |
| synth | 7 | -25 | step | -25.00 | 189 | +0.20 | +15.63 | 93% | - | 54% |
| synth | 7 | -10 | fade | -4.60 | 193 | +1.51 | +29.66 | 92% | - | 13% |
| synth | 7 | -10 | ramp | -5.76 | 185 | +2.28 | +33.16 | 91% | - | 11% |
| synth | 7 | -10 | step | -10.00 | 192 | +7.81 | +32.50 | 92% | - | 15% |
| synth | 7 | +0 | none | +0.00 | 576 | +0.17 | +25.36 | 94% | 6% | - |
| synth | 14 | -25 | fade | -6.55 | 189 | +2.20 | +26.59 | 93% | - | 14% |
| synth | 14 | -25 | ramp | -19.96 | 188 | +1.86 | +21.95 | 93% | - | 19% |
| synth | 14 | -25 | step | -25.00 | 188 | +0.99 | +18.12 | 94% | - | 50% |
| synth | 14 | -10 | fade | -2.54 | 190 | +1.84 | +31.66 | 91% | - | 13% |
| synth | 14 | -10 | ramp | -7.90 | 182 | +2.70 | +32.54 | 88% | - | 12% |
| synth | 14 | -10 | step | -10.00 | 190 | +8.00 | +30.96 | 91% | - | 13% |
| synth | 14 | +0 | none | +0.00 | 573 | +0.43 | +27.15 | 94% | 6% | - |

## Placebo-in-space (comparison games at real patch dates, no injection)

| Method | Trials | False alarms |
|---|---|---|
| its | 3319 | 8% |
| synth | 3769 | 7% |

## Limitations

- The effect-0 trials on tracked games are the placebo-in-time runs: fake patch dates where none happened.
- Aspect shares among negative reviews use the same interrupted time series but aren't benchmarked separately; their counts are thinner, so their intervals are wider.
- Patch dates come from a rules classifier (rules-v1): a missed patch can leave a "quiet" window or a comparison game contaminated.
- Game-specific discounts are known only since 30 Sep 2026; quiet windows avoid Steam's seasonal sales but not earlier game discounts (the volume-spike table shows their weight).
- Steam Awards weeks are left out of every fit. There have been three since the history starts, so how well that works rests on three Decembers.
- Injected effects are level shifts, 7-day ramps or drops and rises that fade within about a week; real ones can take other shapes.
