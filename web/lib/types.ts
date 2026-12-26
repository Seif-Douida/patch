// The site data (schema versions 5 and 6), as written by src/patchpulse/export/site.py.
// Schema 2 added the aspect fields (null on a night without a model); schema 3 the patch estimates
// (`causal` in the index, `effect` on each patch); schema 4 the reports (`reports` in the index,
// `report` on each patch, and reports/{bundle_id}.json); schema 5 the reviews that mention no
// aspect; schema 6 adds the verdicts (`verdict` on each patch and beside each report), absent in
// schema 5, so they are optional.

export type Header = {
  schema_version: number;
  data_version: number;
  generated_at: string; // UTC, "2026-09-29T03:32:00Z"
  attribution: string;
};

export type Latest = {
  days: number;
  to: string;
  n: number;
  share: number | null;
};

// Over the last 30 days: the aspect mentioned by the largest share of scored negative reviews.
export type TopComplaint = {
  code: string;
  share: number;
  n: number; // scored negative reviews
};

export type GameSummary = {
  appid: number;
  name: string;
  genres: string[];
  first_date: string | null;
  last_date: string | null;
  latest: Latest | null;
  top_complaint_30d?: TopComplaint | null; // schema 2
};

// The model that detects aspects, with its macro-F1 on the test set and, when recorded,
// each aspect's F1 there.
export type AspectModel = {
  family: string;
  version: string;
  test_macro_f1: number | null;
  aspect_f1?: Record<string, number>;
};

export type CausalMethod = "its" | "synth"; // interrupted time series, synthetic control

// How the patch estimates were made: the default method (chosen by the benchmark) and its report.
export type CausalInfo = {
  default_method: CausalMethod;
  effects_version: string;
  benchmark_report: string | null; // its path in the repository; null until the benchmark ran
  validated: boolean; // a method met the benchmark's rule (ADR-007); false until it ran
};

export type SiteIndex = Header & {
  games: GameSummary[];
  aspect_model?: AspectModel | null; // schema 2
  causal?: CausalInfo | null; // schema 3
  reports?: number; // schema 4: how many report files there are
};

export type DayPoint = {
  date: string; // "2026-09-28"
  n: number; // reviews that day
  pos: number; // positive reviews
  share: number | null; // pos / n; null on a day without reviews
  lo: number | null; // 90% Wilson interval
  hi: number | null;
  sale: boolean;
  discount: number | null;
};

export type PatchType = "major_update" | "patch" | "hotfix" | "event" | "marketing" | "other";

// Why a horizon has no estimate when no stored estimate says (otherwise `reason` is the
// estimator's own words, such as "too few comparison games without their own patch (3 of 5
// needed)").
export type EffectReasonCode =
  | "window_not_complete"
  | "another_patch_within_14_days" // 14 days only
  | "not_estimated_yet"; // the nightly effects stage hasn't reached it

// One horizon of a patch's estimated effect on the positive share.
export type HorizonEffect = {
  days: number; // 7 or 14
  ends: string; // the window's last day
  effect: number | null; // percentage points
  lo90: number | null; // the 90% range
  hi90: number | null;
  method: CausalMethod | null;
  // "confounded", "discounts_unknown", "volume_spike", "close_update", "after_awards", "binned"
  flags: string[];
  reason: string | null; // an EffectReasonCode, or the estimator's words; null with an effect
};

// A treatment patch's estimate is its bundle's: patches within 7 days of the first share one.
export type PatchEffect = {
  start: string; // the bundle's first day
  horizons: HorizonEffect[]; // 7 days, then 14
};

export type Patch = {
  date: string;
  title: string;
  url: string;
  type: PatchType;
  treatment: boolean; // a major update or a patch: the posts the analysis tests
  effect?: PatchEffect | null; // schema 3: null unless a treatment candidate
  report?: string | null; // schema 4: its bundle's report (the bundle id), null without one
  verdict?: PatchVerdict | null; // schema 6: its bundle's, null until its days are over
};

// One day with scored reviews; days without any are absent.
export type AspectDay = {
  date: string;
  scored: [number, number]; // [negative, positive] reviews scored
  neg: number[]; // per aspect, in `codes` order: scored negative reviews that mention it
  pos: number[];
  none?: [number, number]; // schema 5: scored reviews that mention no aspect
};

export type AspectSeries = {
  codes: string[];
  days: AspectDay[];
};

export type GameData = Header & {
  appid: number;
  name: string;
  genres: string[];
  series: DayPoint[];
  patches: Patch[];
  aspects?: AspectSeries | null; // schema 2
};

// Schema 4: a patch bundle's report, as its public copy (src/patchpulse/agent/report.py
// `public_copy`): the verified claims with how many reviews support each, never the reviews
// themselves; withheld claims only as counts per verifier rule.
// The verdict a report opens with (src/patchpulse/agent/verdict.py): was it the update, and how
// sure are we? Fixed rules set the level and fixed words the sentences, never a model.
export type VerdictLevel = "established" | "likely" | "clear" | "none" | "no_data";

// What a patch carries of it on its game's page.
export type PatchVerdict = {
  level: VerdictLevel;
  title: string;
  lede: string;
  before: number | null; // the share of positive reviews, in whole percent
  after: number | null;
};

export type Verdict = PatchVerdict & {
  version: string;
  reasons: string[]; // why this level
  held_back: string[]; // why not a surer one, or what still can't be ruled out
  also: string[]; // what else was going on
  doubts: string[]; // codes
  named: string[]; // codes: the other causes it names
  events: OtherEvent[]; // of those, what the studio announced
};

// Free days, going free to play or a new price beside the update, from the studio's own Steam post.
export type OtherEvent = {
  kind: "free_days" | "free_to_play" | "new_price";
  first: string; // ISO dates
  last: string | null; // null when the studio gave none
  gid: string; // Steam's id of the post
};

export type HypothesisCode = "H1" | "H2" | "H3" | "H4" | "H5";

export type Hypothesis = {
  code: HypothesisCode;
  status: "supported" | "rejected" | "inconclusive"; // set by fixed rules, not the model
  rule: string; // which branch of the rule set decided, "H1.placebo"
  evidence: Record<string, number | boolean | null>;
};

export type Finding = {
  title: string;
  hypothesis: HypothesisCode;
  claim_ids: string[];
};

export type ClaimType = "descriptive" | "comparative" | "causal";

export type ReportClaim = {
  claim_id: string;
  text: string;
  claim_type: ClaimType;
  value: number | null;
  unit: string | null;
  reworded: boolean; // a causal claim the verifier rewrote with a hedge
  supported_by: number | null; // a claim resting on reviews alone: how many support it
  // A claim citing a result: how many reviews its figure was computed from (null for an
  // estimate; absent in reports exported before 4 Nov 2026).
  based_on?: number | null;
};

export type PublicReport = {
  report_id: string;
  appid: number;
  scope: "bundle" | "question";
  bundle_id: string | null;
  horizon: number | null; // 7 or 14 days
  question: string | null;
  window: { start: string; end: string };
  data_ends?: string; // Ask only: the window was cut at the game's last day of data
  data_version: number;
  model_ids: Record<string, string>; // step -> model; empty for a basic report
  prompt_version: string;
  verdict?: Verdict; // the one it was written under; absent in reports from before Jan 2027
  summary: string;
  confidence: "low" | "medium" | "high"; // not shown: the verdict says how sure we are
  basic: boolean; // written without a model: fixed claims only
  hypotheses: Hypothesis[];
  findings: Finding[];
  claims: ReportClaim[]; // verified only
  withheld: Record<string, number>; // verifier rule -> claims it withheld
  rule_pass_rates: Record<string, number>;
};

export type ReportFile = Header & {
  report: PublicReport;
  verdict?: Verdict | null; // schema 6: the last night's, which can be newer than the report's
};

// Phase 7 (design D10): monitoring.json, the Monitoring page's data (schema 1), and alerts.json,
// the open alert and drift issues publish-site.yml lists at build time. Numbers and names only.
export type RunStatus = "succeeded" | "failed";

export type PipelineRun = {
  run_id: number;
  started_at: string | null;
  status: RunStatus | string;
  duration_s: number | null;
  stages_s: Record<string, number>;
};

export type DriftPoint = { window_end: string; value: number | null; drill: boolean };

export type DriftSection = {
  rule: string;
  metric: string;
  threshold: number | null;
  points: DriftPoint[];
};

export type AgreementWeek = {
  window_end: string;
  value: number | null;
  lo: number | null;
  hi: number | null;
  n: number | null;
  labeller?: string; // whose labels (ADR-025); absent before Dec 2026, when it was Gemma 4 31B
};

export type OnlineNight = {
  date: string;
  reports: number | null;
  gemini_errors: number | null;
  pass_rate: number | null;
  claims?: number | null; // the drafted claims pass_rate is over; absent before 6 Dec 2026
  withheld: Record<string, number>;
  reworded: number;
  // model: who judged (ADR-025); null on a night nobody judged, absent before Dec 2026.
  judge: { uncalibrated: true; scores: Record<string, number | null>; model?: string | null };
};

// The last 10 reports' pooled pre-verifier pass rate, as the verifier alert pools it.
export type RecentPassRate = { reports: number; claims: number; pass_rate: number };

export type AlertRule = {
  id: string;
  title: string;
  label: "alert" | "drift";
  threshold: number | null;
  meaning: string;
};

export type MonitoringFile = {
  schema_version: number;
  generated_at: string;
  pipeline: PipelineRun[];
  freshness: { last_success: string | null; age_hours: number | null };
  data_quality: { check: string; severity: string; count: number }[];
  drift: DriftSection[];
  agreement: {
    reference: number | null;
    reference_labeller?: string; // whose labels the reference was measured on (ADR-025)
    threshold: number | null;
    weeks: AgreementWeek[];
  };
  online: { nights: OnlineNight[]; recent?: RecentPassRate | null }; // null: under 10 reports
  retrain: {
    last_request: { date: string | null; reason: string } | null;
    last_decision: {
      date: string | null;
      decision: string;
      recent_gain: number | null;
      n: number | null;
    } | null;
  };
  rules: AlertRule[];
  champion: { version: number; family: string; model_version: string } | null;
};

export type OpenAlert = { number: number; title: string; label: "alert" | "drift"; opened_at: string };
