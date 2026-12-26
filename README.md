# PatchPulse

An analyst agent for game studios. It explains why a game's Steam reviews turned, estimates what each patch did to them, and refuses to state a number it can't verify.

It has run on a nightly schedule since October 2026 and covers 15 games and 2.9 million reviews. Monitoring, drift detection and retraining went live in November 2026.

**Live site:** <https://patchpulse.seifdouida.me>

Data from Steam.

## The problem

A studio ships a patch, and its "Recent Reviews" turn. The team wants three answers quickly:

- What are players complaining about, or praising?
- Did the patch cause it, or something else: a sale that brought in a different crowd, an off-topic review bomb, or plain noise?
- Which reviews show it?

Usually someone reads reviews by hand and argues from anecdotes. PatchPulse answers all three, in a report for every patch and in a live "Ask" box. It checks every number it states against the data and cites the reviews it relies on.

## What it does

- **Reads the reviews.** Each night it fetches new reviews, patch notes and prices from Steam. It tags every review with the topics it mentions, out of 15 (performance, bugs, balance, monetization and so on), using a small model distilled from an LLM.
- **Estimates each patch's effect** on the share of positive reviews, with a 90% interval. It uses interrupted time series (the game against its own four weeks before the patch), or synthetic control (a blend of comparison games that didn't patch) when the game has too few quiet weeks to check the first. Both methods were validated on a benchmark of injected effects.
- **Writes a report for each patch.** It opens with one of four verdicts: the patch caused the change (established), likely the patch, a clear change of unknown cause, or no clear change. Fixed rules set it, each tested on dates when no patch came out; the model never decides. An LLM drafts the detailed claims, and a verifier re-derives every number they state from the tool results and withholds any claim that doesn't match.
- **Watches itself.** It checks for drift in its own model's inputs and outputs. Each night an LLM labels a sample of new reviews to check the model, and online evals score every report. Problems open GitHub issues. A drift triggers a retrain, and a better model arrives as a pull request.

## Results

All results are on held-out data, with 95% intervals unless noted. The full reports are in [`reports/`](reports/).

| Component | Result | Report |
| --- | --- | --- |
| Topic model (TF-IDF + logistic regression) | Mean F1 **0.70** (0.68 to 0.72) over 15 topics on 1,256 test reviews, against **0.89** (0.88 to 0.91) for the LLM it was distilled from. It scores about **3,300 reviews a second** on one CPU core. | [topics-v2-model](reports/aspects/topics-v2-model.md) |
| Review search | Hybrid search (BM25 + e5 embeddings) beats dense-only on NDCG@10 by **+0.028** (+0.012 to +0.044), and ties with BM25 alone. | [phase-3-eval](reports/retrieval/phase-3-eval.md) |
| Patch effects | Interrupted time series' 90% intervals contained the true effect in **87%** of trials, with **7%** false alarms when there was no effect and an error (RMSE) of **2.4 points**. | [benchmark](reports/causal/benchmark.md) |
| The agent | It found the right root cause in **7 of 32** researched incidents (21.9%, 9.4% to 37.5%). **92.5%** of drafted claims passed the verifier, and **0 of 30** prompt injections succeeded. | [2026-11-16](reports/evals/2026-11-16.md) |

What these numbers don't say:

- **No person has checked the topic test labels.** Claude wrote them, and Gemini labelled the training set, so those scores say how closely AI models agree. They can't show a mistake that both make.
- **The topic model trades accuracy for scale.** It scores the whole history in minutes and gives a versioned model to evaluate and monitor, at 0.2 mean F1 below its teacher. Its weakest topics are "Access and DRM" (0.46) and "Online and servers" (0.57), and it does better in English (0.72) than in French (0.65).
- **Intervals are too narrow for very large drops.** When the share fell by 20 points or more and stayed down, they held the true effect in 70% to 80% of trials. The drop itself was always seen.
- **The agent is cautious by design.** When the evidence is thin it says inconclusive rather than guess, and that costs accuracy: it decided 27.5% of explanations. It also blamed a cause on 3 of 12 incidents where nothing happened.

**The eval gate:** every pull request replays all 32 incidents and the injection set from a cache, with no model call. A deliberately weakened verifier ([#40](https://github.com/Seif-Douida/patch/pull/40)) passed the unit tests and was blocked by the gate. It is paused since the move to 15 topics, until its recorded cases are rebuilt with them.

**The verdict check:** a pull request that touches the rules also runs them on [8,998 dates](evals/dates/about.yaml), 8,817 of them without a patch. One wrong "established" there fails the check.

## How it fits together

```mermaid
flowchart LR
  subgraph STEAM["Steam (public endpoints)"]
    R["reviews"]
    N["patch notes"]
    P["prices"]
  end
  subgraph AZ["Azure, free tiers"]
    NJ[["nightly job: ingest, score, estimate, report, monitor"]]
    RJ[["retrain job"]]
    SQL[("Azure SQL")]
    API["Ask API (FastAPI)"]
    SWA["dashboard (static Next.js)"]
  end
  Q[("Qdrant: review search")]
  G["Gemini: reports and answers"]
  T["Gemini Decision: labels and judging"]
  GH["GitHub: site data, alerts, CI/CD"]
  ML["MLflow on DagsHub: models"]
  LF["Langfuse: traces"]

  STEAM --> NJ
  NJ --> SQL
  NJ --> Q
  NJ --> G
  NJ --> T
  NJ --> LF
  NJ -->|"site data, agent bundle, alert issues"| GH
  GH -->|"build"| SWA
  GH -->|"agent bundle"| API
  SWA -->|"Ask"| API
  API --> Q
  API --> G
  API --> LF
  GH -->|"retrain request"| RJ
  RJ --> SQL
  RJ --> ML
```

- **Static first.** The dashboard and the patch reports are static files, rebuilt after each night. Ask works from a data bundle the night publishes, so a visitor never wakes the database.
- **$0 a month.** Everything runs on free tiers: Azure SQL's free offer, Container Apps that scale to zero, a free Static Web App, Qdrant on an Always Free Oracle VM, Gemini's free tier, Langfuse Hobby and DagsHub. A kill switch checks usage and spend every 15 minutes, and stops the app at 80% of the free compute grant or at the first cent of spend. A guard test fails any infrastructure change that breaks a free-tier limit or adds a resource type.
- **CI/CD on GitHub Actions:**
  - 2,388 tests on every pull request: 2,151 Python tests (pytest), 322 of them against SQL Server and Qdrant containers, and 237 dashboard tests (Vitest);
  - the eval gate;
  - Bicep deploys behind the guard test;
  - image deploys with a smoke test and an automatic rollback.

## Design choices

- **Distil, don't call the LLM per review.** The history is too large for a free API, free tiers change, and drift monitoring needs a fixed, versioned model.
- **Rules decide, the model writes.** The verdict and its sentences are set by fixed rules on the evidence, so a report's conclusions don't depend on wording. The verifier checks every number the model writes.
- **Causal wording is earned.** A report says a patch caused a change only when:
  - the share moved by 5 points or more, and by more than the game does in its quiet weeks;
  - the effect's interval excludes zero, and a burst of reviews came with it;
  - the method passed its placebo check and its benchmark;
  - the reviews themselves mention an update much more than before;
  - no sale, discount or review bomb sits in the window;
  - the studio's own posts tell of no free weekend, new price or free-to-play launch beside it.
- **A fixed set of tools.** The agent has no free-form SQL, which keeps verification deterministic and the attack surface small.
- **Alerts are GitHub issues.** They are free, deduplicated by rule, and closed automatically with the numbers when the problem clears.

## Data and privacy

- **Source:** Steam's public endpoints (reviews, news and store prices).
- **Where review text lives:** only the private database and the search index. Reviewers are identified only by a salted hash of their Steam id.
- **What's public:** the site, the reports in this repository, the logs and the model registry carry aggregates, ids and numbers only. The aspect model hashes its n-grams, so it holds no phrase from a review.

## The repository

| Path | What's in it |
| --- | --- |
| `src/patchpulse/` | the Python package: `ingest`, `db`, `labeling`, `models`, `retrieval`, `causal`, `agent`, `api`, `monitoring`, `pipeline`, `export`, `evals`, `publish` |
| `dbt/` | staging, core and mart models, with their tests |
| `web/` | the Next.js static dashboard |
| `infra/` | Bicep for Azure |
| `evals/` | the frozen golden incidents and injection set, the dates the verdicts are checked on, the judge rubric and the gates' thresholds |
| `reports/` | the evaluation, benchmark and calibration reports |
| `.github/workflows/` | CI, the eval gate, deploys, the site publish, retraining, uptime and the cost guard |

## Running the checks

Python 3.12 with [uv](https://docs.astral.sh/uv/):

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
docker compose up -d   # SQL Server and Qdrant, for the integration tests
uv run pytest
```

The dashboard: `cd web && npm ci && npm test`.
