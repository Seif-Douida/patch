import {
  EXPLANATIONS,
  VERDICT_QUESTIONS,
  basisLine,
  fileClaims,
  formatRange,
  joinWords,
  modelNames,
  supportLine,
  withheldLines,
  withheldTotal,
} from "@/lib/reports";
import { formatDate } from "@/lib/series";
import type { PublicReport, ReportClaim, Verdict } from "@/lib/types";

const DAY_MS = 86_400_000;

/** "The data runs only to 3 Nov 2026, so this covers 6 days. " for a window cut at the data. */
function cutNote(report: PublicReport): string {
  if (!report.data_ends) return "";
  const days = (Date.parse(report.window.end) - Date.parse(report.window.start)) / DAY_MS + 1;
  return `The data runs only to ${formatDate(report.data_ends)}, so this covers ${days} days. `;
}

function VerdictList({ title, lines }: { title: string; lines: string[] }) {
  if (lines.length === 0) return null;
  return (
    <div className="verdict-list">
      <h3>{title}</h3>
      <ul>
        {lines.map((line) => (
          <li key={line}>{line}</li>
        ))}
      </ul>
    </div>
  );
}

/** What the report opens with: was it the update, and how sure are we? */
function VerdictBlock({ verdict }: { verdict: Verdict }) {
  const questions = VERDICT_QUESTIONS[verdict.level];
  return (
    <section className={`verdict verdict-${verdict.level}`} aria-labelledby="verdict-title">
      <h2 id="verdict-title">{verdict.title}</h2>
      <p className="verdict-lede">{verdict.lede}</p>
      <VerdictList title={questions.why} lines={verdict.reasons} />
      <VerdictList title={questions.held} lines={verdict.held_back} />
      <VerdictList title="What else was going on" lines={verdict.also} />
    </section>
  );
}

function Claim({ claim }: { claim: ReportClaim }) {
  const support = basisLine(claim.based_on) ?? supportLine(claim.supported_by);
  return (
    <li className="claim">
      <span className="claim-tick" aria-hidden="true">
        ✓
      </span>
      <span className="visually-hidden">Verified: </span>
      <span className="claim-text">{claim.text}</span>
      {support && <span className="claim-support"> {support}</span>}
      {claim.reworded && (
        <span className="claim-reworded">
          Reworded by the verifier: the evidence doesn&apos;t support saying the patch caused this.
        </span>
      )}
    </li>
  );
}

function ClaimSection({ id, title, claims }: { id: string; title: string; claims: ReportClaim[] }) {
  return (
    <section className="report-claims" aria-labelledby={id}>
      <h3 id={id}>{title}</h3>
      <ul>
        {claims.map((claim) => (
          <Claim key={claim.claim_id} claim={claim} />
        ))}
      </ul>
    </section>
  );
}

function Provenance({ report }: { report: PublicReport }) {
  const models = modelNames(report);
  const written = !report.basic && models.length > 0;
  const by = written ? `by ${joinWords(models)}` : "without a language model";
  return (
    <p className="report-provenance">
      Written {by}, from data version {report.data_version} with prompt version{" "}
      {report.prompt_version}.
    </p>
  );
}

/**
 * A report: the verdict first, then each verified claim under the explanation it is about, and
 * what the verifier withheld, folded, as kinds and counts only. Used for patch reports and, from
 * the API, for Ask's answers. `verdict` is the last night's, which can be newer than the report
 * (they are rewritten a few a night); without it the report's own shows, and a report from before
 * the verdicts keeps its summary.
 */
export function ReportView({
  report,
  verdict,
}: {
  report: PublicReport;
  verdict?: Verdict | null;
}) {
  const { filed, unfiled } = fileClaims(report);
  const withheld = withheldLines(report.withheld);
  const days = report.horizon && !report.data_ends ? `The ${report.horizon} days from` : "From";
  const shown = verdict ?? report.verdict;
  return (
    <article className="report">
      {shown ? <VerdictBlock verdict={shown} /> : <p className="report-summary">{report.summary}</p>}

      <h2 className="report-findings">What the numbers and reviews show</h2>
      <p className="report-meta">
        {days} {formatRange(report.window.start, report.window.end)}. {cutNote(report)}
      </p>

      {report.basic && (
        <p className="report-basic" role="note">
          Written without the language model: none answered when this report was due, so it gives
          the core numbers only. It is written again at the next update.
        </p>
      )}

      {filed.map(({ code, claims }) => (
        <ClaimSection
          key={code}
          id={`claims-${code}`}
          title={EXPLANATIONS[code]}
          claims={claims}
        />
      ))}
      {unfiled.length > 0 && <ClaimSection id="claims-other" title="Also found" claims={unfiled} />}

      {withheld.length > 0 && (
        <details className="report-withheld">
          <summary>Withheld by the verifier ({withheldTotal(report.withheld)})</summary>
          <ul>
            {withheld.map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
          <p>
            The verifier checks every claim against the data before it is shown; these didn&apos;t
            pass, and their wording isn&apos;t shown.
          </p>
        </details>
      )}

      <Provenance report={report} />
    </article>
  );
}
