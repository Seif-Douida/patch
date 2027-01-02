# PatchPulse

An analyst agent for game studios. It shows when a game's Steam reviews turned, what came out around then and what players complain about, and refuses to state a number it can't verify.

It has run on a nightly schedule since October 2026 and covers 15 games and 2.9 million reviews. Monitoring, drift detection and retraining went live in November 2026.

**Live site:** <https://patchpulse.seifdouida.me>

Data from Steam.

## The problem

A studio ships an update, and its "Recent Reviews" turn. The team wants three answers quickly:

- Did the reviews really change, or is it noise, and since which day?
- What came out around then: the update, a sale, a free weekend, Steam Awards week?
- Which complaints grew with it?

Usually someone reads reviews by hand and argues from anecdotes. PatchPulse answers all three, in a report for every update and in a live "Ask" box. It checks every number it states against the data.

It doesn't say why the reviews changed. An earlier version did; I [tested its rule on 30 games it had never seen](reports/evals/new-games.md), it failed, and I took it out.

## What it does

- **Reads the reviews.** Each night it fetches new reviews, patch notes and prices from Steam. It tags every review with the topics it mentions, out of 15 (performance, bugs, balance, monetization and so on), using a small model distilled from an LLM.
- **Finds the clear changes.** It compares the share of positive reviews after each update with the two weeks before. A change is clear when it is 5 points or more, and more than the game moves in its quiet weeks.
- **Writes a report for each update:** what changed, the day it started when the data show it, what came out close to that day and how often that happens anyway, and the complaints that grew. Fixed rules set the conclusion; the model never decides. An LLM drafts the detailed claims, and a verifier re-derives every number they state from the tool results and withholds any claim that doesn't match.
- **Watches itself.** It checks for drift in its own model's inputs and outputs. Each night an LLM labels a sample of new reviews to check the model, and online evals score every report. Problems open GitHub issues. A drift triggers a retrain, and a better model arrives as a pull request.

## Results

Results are on held-out data, with 95% intervals, unless noted. The full reports are in [`reports/`](reports/).

| Component | Result | Report |
| --- | --- | --- |
| Topic model (TF-IDF + logistic regression) | Mean F1 **0.70** (0.68 to 0.72) over 15 topics on 1,256 test reviews, against **0.89** (0.88 to 0.91) for the LLM it was distilled from. It scores about **3,300 reviews a second** on one CPU core. | [topics-v2-model](reports/aspects/topics-v2-model.md) |
| Review search | Hybrid search (BM25 + e5 embeddings) beats dense-only on NDCG@10 by **+0.028** (+0.012 to +0.044), and ties with BM25 alone. | [phase-3-eval](reports/retrieval/phase-3-eval.md) |
| Clear changes | One follows **33 of 181** updates (18%), against **404 of 7,358** ordinary days (5.5%). Not held out: these are the 15 games the rule was chosen on. | [dates](evals/dates/about.yaml) |
| Drops we hid | On 1,000 ordinary days, a report calls a clear change for **76%** (72% to 80%) of hidden 10-point drops and **91%** of 20-point ones. A game that swings a lot hides more: 4 of 30 at 10 points in Helldivers 2. Same 15 games. | [hidden-drops](reports/evals/hidden-drops.md) |
| Naming the cause (removed) | On 30 games it had never seen, the rule named only **9 of 389** updates, and too often credited a date up to 10 days before the real one. It failed 4 of its 5 marks. | [new-games](reports/evals/new-games.md) |
| Patch effects (no longer in reports) | Interrupted time series' 90% intervals contained the true effect in **87%** of trials, with **7%** false alarms when there was no effect and an error (RMSE) of **2.4 points**. | [benchmark](reports/causal/benchmark.md) |
| The agent, asked as a visitor would | It gave the right verdict on **25 of 30** researched cases (83.3%, 70.0% to 96.7%): all 15 quiet periods and 10 of 15 events. Two of the 25 come from a fix built while looking at these cases. No report named a cause, and **0 of 30** prompt injections succeeded. | [2027-01-02](reports/evals/2027-01-02.md) |

What these numbers don't say:

- **No person has checked the topic test labels.** Claude wrote them, and Gemini labelled the training set, so those scores say how closely AI models agree. They can't show a mistake that both make.
- **The topic model trades accuracy for scale.** It scores the whole history in minutes and gives a versioned model to evaluate and monitor, at 0.2 mean F1 below its teacher. Its weakest topics are "Access and DRM" (0.46) and "Online and servers" (0.57), and it does better in English (0.72) than in French (0.65).
- **Intervals are too narrow for very large drops.** When the share fell by 20 points or more and stayed down, they held the true effect in 70% to 80% of trials. The drop itself was always seen.
- **A clear change after an update isn't always the update's doing.** Ordinary days have them too, so a report lists what else came out and names no cause.
- **The agent can still miss events when a question is vague.** Asked about "October", it compares the whole month. If that shows no clear change, it looks for an update inside the month whose own page does. Given each event's own days, the same rules are right on 28 of the 30 cases, so the days it picks still cost it three.
- **Some of the changes it finds this way are chance.** On [simulated questions](reports/evals/vague-questions.md), real updates changed the answer 11.0% of the time and pretend ones 3.3%. With the same mix of games in both groups, pretend ones reach 6.3%.
- **November's agent score doesn't compare with this one.** That report ([2026-11-16](reports/evals/2026-11-16.md)) counted the root causes reports used to name, and found 7 of 32.

**The eval gate:** a pull request that touches the agent replays 38 researched incidents and 30 planted attacks from a recording, with no model call, and is compared with `main`. A deliberately weakened verifier ([#40](https://github.com/Seif-Douida/patch/pull/40)) passed the unit tests and was blocked by the gate.

**The verdict check:** a pull request that touches the rules also runs them on [8,998 dates](evals/dates/about.yaml), 8,817 of them without an update. It fails when they find more clear changes on those days than a fixed limit, or too few after real updates.

## How it fits together

```mermaid
flowchart LR
  subgraph STEAM["Steam (public endpoints)"]
    R["reviews"]
    N["patch notes"]
    P["prices"]
  end
  subgraph AZ["Azure, free tiers"]
    NJ[["nightly job: ingest, score, report, monitor"]]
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

- **Static first.** The dashboard and the reports are static files, rebuilt after each night. Ask works from a data bundle the night publishes, so a visitor never wakes the database.
- **$0 a month.** Everything runs on free tiers: Azure SQL's free offer, Container Apps that scale to zero, a free Static Web App, Qdrant on an Always Free Oracle VM, Gemini's free tier, Langfuse Hobby and DagsHub. A kill switch checks usage and spend every 15 minutes, and stops the app at 80% of the free compute grant or at the first cent of spend. A guard test fails any infrastructure change that breaks a free-tier limit or adds a resource type.
- **CI/CD on GitHub Actions:**
  - 2,771 tests on every pull request: 2,454 Python tests (pytest), 338 of them against SQL Server and Qdrant containers, and 317 dashboard tests (Vitest);
  - the eval gate;
  - Bicep deploys behind the guard test;
  - image deploys with a smoke test and an automatic rollback.

## Design choices

- **Distil, don't call the LLM per review.** The history is too large for a free API, free tiers change, and drift monitoring needs a fixed, versioned model.
- **Rules decide, the model writes.** The verdict and its sentences are set by fixed rules on the evidence, so a report's conclusions don't depend on wording. The verifier checks every number the model writes.
- **A rule has to work on games it has never seen.** The one that named causes looked good on the 15 games it was tuned on. Before testing it on others I fixed the games, the dates and the pass marks in a commit. It failed, so reports name no cause until a new rule passes.
- **Being close isn't being the cause.** A report lists what came out near a change and says how often something does anyway, so the reader can judge.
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
