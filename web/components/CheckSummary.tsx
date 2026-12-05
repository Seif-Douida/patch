import type { ReactNode } from "react";

import { type Answer, ANSWER_WORDS } from "@/lib/answers";
import { ISSUES_URL } from "@/lib/monitoring";
import { formatDate } from "@/lib/series";
import type { OpenAlert } from "@/lib/types";

// The Monitoring page's summary (design M2): one row per question with its answer, then the
// open alerts. Server-safe: no hooks; the data row's live answer comes in from DataAnswer.

function Shape({ answer }: { answer: Answer }) {
  return (
    <svg className="chip-shape" viewBox="0 0 10 10" width="10" height="10" aria-hidden="true">
      {answer === "yes" && <circle cx="5" cy="5" r="4.5" />}
      {answer === "no" && <path d="M2 2 8 8M8 2 2 8" />}
      {answer === "unknown" && <circle cx="5" cy="5" r="3.75" />}
    </svg>
  );
}

/** An answer as a word plus a shape, never colour alone. */
export function StatusChip({ answer }: { answer: Answer }) {
  return (
    <span className={`chip chip-${answer}`}>
      <Shape answer={answer} />
      {ANSWER_WORDS[answer]}
    </span>
  );
}

export function AlertsChip({ count }: { count: number }) {
  if (count === 0) return <span className="chip chip-none">None</span>;
  return (
    <span className="chip chip-no">
      <Shape answer="no" />
      {count} open
    </span>
  );
}

export function IssueList({ alerts, label }: { alerts: OpenAlert[]; label: string }) {
  if (alerts.length === 0) return null;
  return (
    <ul className="issue-list" aria-label={label}>
      {alerts.map((alert) => (
        <li key={alert.number}>
          <a href={`${ISSUES_URL}/${alert.number}`}>
            #{alert.number} {alert.title}
          </a>
          , opened {formatDate(alert.opened_at.slice(0, 10))}
        </li>
      ))}
    </ul>
  );
}

/** One question's section: its heading is the question alone, with the answer's chip beside it. */
export function QuestionSection({
  id,
  question,
  chip,
  children,
}: {
  id: string;
  question: string;
  chip: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="monitoring-section" id={id} aria-labelledby={`${id}-title`}>
      <div className="section-head">
        <h2 id={`${id}-title`}>{question}</h2>
        {chip}
      </div>
      {children}
    </section>
  );
}

export type SummaryRow = { href: string; question: string; chip: ReactNode; line: ReactNode };

export function CheckSummary({
  rows,
  alerts,
  rulesLink = true,
}: {
  rows: SummaryRow[];
  alerts: OpenAlert[];
  rulesLink?: boolean;
}) {
  return (
    <ul className="check-summary" aria-label="Where each check stands">
      {rows.map((row) => (
        <li key={row.href}>
          <span className="check-chip">{row.chip}</span>
          <div className="check-text">
            <strong className="check-question">{row.question}</strong>
            <div className="check-line">{row.line}</div>
          </div>
          <a className="check-go" href={row.href} aria-label={`Details: ${row.question}`}>
            Details
          </a>
        </li>
      ))}
      <li>
        <span className="check-chip">
          <AlertsChip count={alerts.length} />
        </span>
        <div className="check-text">
          <strong className="check-question">Open alerts</strong>
          <div className="check-line">
            {alerts.length > 0 ? (
              <IssueList alerts={alerts} label="Open alerts" />
            ) : (
              <>
                <span>No issue is open.</span>
                {rulesLink && (
                  <>
                    {" "}
                    <a href="#rules">What opens one</a>
                  </>
                )}
              </>
            )}
          </div>
        </div>
        <a className="check-go" href={ISSUES_URL}>
          All issues
        </a>
      </li>
    </ul>
  );
}
