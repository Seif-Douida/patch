import type { ReactNode } from "react";

import { QUESTIONS } from "@/lib/answers";
import { dataCheckRows, dayOf, durationSentence, runLabel } from "@/lib/monitoring";
import { formatDate } from "@/lib/series";
import type { MonitoringFile, OpenAlert, PipelineRun } from "@/lib/types";

import { IssueList, QuestionSection } from "./CheckSummary";
import { TableView } from "./TableView";

// Section 1 (design M4): "Is the data up to date?" The last 30 finished nights, then the night that
// published this page: it is still running when the page is built, so its result shows later.

type Publishing = { runId: number; date: string };

function Cross() {
  return (
    <svg viewBox="0 0 10 10" width="10" height="10">
      <path d="M2 2 8 8M8 2 2 8" />
    </svg>
  );
}

function failedLine(runs: readonly PipelineRun[]): string | null {
  const failed = runs.filter((run) => run.status !== "succeeded");
  if (failed.length === 0) return null;
  const nights = failed.map((run) => {
    const day = dayOf(run.started_at);
    return day === null ? `night ${run.run_id}` : `${formatDate(day)} (night ${run.run_id})`;
  });
  return `Failed: ${nights.join("; ")}.`;
}

export function RunStrip({ runs, publishing }: { runs: PipelineRun[]; publishing: Publishing | null }) {
  const shown = publishing !== null && runs.every((run) => run.run_id < publishing.runId);
  const nights = runs.length === 1 ? "The last night" : `The last ${runs.length} nights`;
  const label = shown ? `${nights} and the one that published this page` : nights;
  const failed = failedLine(runs);
  const published =
    publishing === null
      ? ""
      : `Night ${publishing.runId}, ${formatDate(publishing.date)}: published this page; its result shows after the next night`;
  return (
    <>
      <ul className="run-strip" aria-label={label}>
        {runs.map((run) => {
          const isFailed = run.status !== "succeeded";
          const text = runLabel(run);
          return (
            <li
              key={run.run_id}
              className={isFailed ? "run run-failed" : "run run-ok"}
              aria-label={text}
              title={text}
            >
              <span className="run-mark" aria-hidden="true">
                {isFailed && <Cross />}
              </span>
              {isFailed && <span className="run-word">{run.status}</span>}
            </li>
          );
        })}
        {shown && (
          <li className="run run-publishing" aria-label={published} title={published}>
            <span className="run-mark" aria-hidden="true" />
          </li>
        )}
      </ul>
      <ul className="strip-legend">
        <li>
          <span className="legend-swatch legend-ok" aria-hidden="true" />
          Succeeded
        </li>
        <li>
          <span className="legend-swatch legend-failed" aria-hidden="true" />
          Failed
        </li>
        {shown && (
          <li>
            <span className="legend-swatch legend-publishing" aria-hidden="true" />
            Published this page
          </li>
        )}
      </ul>
      {failed !== null && <p className="strip-failed">{failed}</p>}
    </>
  );
}

const PARAGRAPH =
  "Every other night at 03:00 UTC, PatchPulse fetches new reviews, patch notes and prices from " +
  "Steam, reads the new reviews, rewrites the reports that need it and rebuilds this site.";

export function DataSection({
  chip,
  runs,
  publishing,
  dataQuality,
  issues,
}: {
  chip: ReactNode;
  runs: PipelineRun[];
  publishing: Publishing | null;
  dataQuality: MonitoringFile["data_quality"];
  issues: OpenAlert[];
}) {
  const durations = durationSentence(runs);
  const rows = dataCheckRows(dataQuality);
  return (
    <QuestionSection id="data" question={QUESTIONS.data} chip={chip}>
      <p className="section-text">{durations === null ? PARAGRAPH : `${PARAGRAPH} ${durations}`}</p>
      <IssueList alerts={issues} label="Open issues" />
      <RunStrip runs={runs} publishing={publishing} />
      {rows.length > 0 && (
        <TableView summary="Data checks that warned in these nights" caption="Data checks">
          <thead>
            <tr>
              <th scope="col">Check</th>
              <th scope="col">Warnings</th>
              <th scope="col">What it means</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.check}>
                <td>{row.name}</td>
                <td>{row.count}</td>
                <td>{row.meaning}</td>
              </tr>
            ))}
          </tbody>
        </TableView>
      )}
      <p className="method-note">
        A failed night opens an issue, and so does data more than 60 hours old. Each night
        publishes this page before it finishes, so a night&apos;s result shows here after the next
        night.
      </p>
    </QuestionSection>
  );
}
