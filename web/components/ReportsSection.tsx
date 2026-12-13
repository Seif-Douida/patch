import type { ReactNode } from "react";

import { QUESTIONS } from "@/lib/answers";
import { judgedBy, judgeName, passedOf, withheldLine } from "@/lib/monitoring";
import { formatDate } from "@/lib/series";
import type { MonitoringFile, OnlineNight, OpenAlert } from "@/lib/types";

import { IssueList, QuestionSection } from "./CheckSummary";
import { REPO_URL } from "./MethodNote";
import { TableView } from "./TableView";

// Section 4 (design M7): what the verifier let through, night by night. A reworded claim is
// published, so it counts as passed, as in the pass rate and its alert. The judge's scores aren't
// calibrated against people yet, so they stay in the table.

const ROWS = 10;
const WIDTH = 200;
const GAP = 2;

function ClaimBar({ share }: { share: number }) {
  const passed = Math.min(Math.max(share, 0), 1) * WIDTH;
  const rest = WIDTH - passed;
  return (
    <svg
      className="claim-bar"
      viewBox={`0 0 ${WIDTH} 10`}
      preserveAspectRatio="none"
      aria-hidden="true"
    >
      {passed > 0 && (
        <rect
          className="claim-passed"
          x="0"
          y="0"
          width={rest > 0 ? passed - GAP / 2 : passed}
          height="10"
          rx="2"
        />
      )}
      {rest > 0 && (
        <rect
          className="claim-rest"
          x={passed > 0 ? passed + GAP / 2 : 0}
          y="0"
          width={passed > 0 ? rest - GAP / 2 : rest}
          height="10"
          rx="2"
        />
      )}
    </svg>
  );
}

function newestFirst(nights: readonly OnlineNight[]): OnlineNight[] {
  return [...nights].sort((a, b) => b.date.localeCompare(a.date));
}

export function FactCheckRows({ nights }: { nights: OnlineNight[] }) {
  const shown = newestFirst(nights)
    .filter((night) => (night.reports ?? 0) > 0)
    .slice(0, ROWS);
  if (shown.length === 0) return <p className="section-text">No report has been checked yet.</p>;
  return (
    <>
      <table className="fact-rows">
        <caption className="visually-hidden">Fact check by night</caption>
        <thead>
          <tr>
            <th scope="col">Night</th>
            <th scope="col">Reports</th>
            <th scope="col">Claims that passed</th>
            <th scope="col">
              <span className="visually-hidden">Passed</span>
            </th>
            <th scope="col">Withheld or reworded, and why</th>
          </tr>
        </thead>
        <tbody>
          {shown.map((night) => (
            <tr key={night.date}>
              <td className="fact-night">{formatDate(night.date)}</td>
              <td className="fact-reports">
                {night.reports}
                <span className="cell-unit">{night.reports === 1 ? " report" : " reports"}</span>
              </td>
              <td className="fact-mark">
                {night.pass_rate !== null && <ClaimBar share={night.pass_rate} />}
              </td>
              <td className="fact-passed">{passedOf(night)}</td>
              <td className="fact-why">{withheldLine(night)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <ul className="strip-legend fact-legend">
        <li>
          <span className="legend-swatch legend-passed" aria-hidden="true" />
          Passed
        </li>
        <li>
          <span className="legend-swatch legend-rest" aria-hidden="true" />
          Withheld
        </li>
        <li>Nights without new reports are left out.</li>
      </ul>
    </>
  );
}

function passedCount(night: OnlineNight): string {
  if (night.pass_rate === null) return "–";
  if (night.claims === undefined || night.claims === null) return passedOf(night);
  return night.claims > 0 ? String(Math.round(night.pass_rate * night.claims)) : "–";
}

function NightsTable({ nights }: { nights: OnlineNight[] }) {
  const keys = [...new Set(nights.flatMap((night) => Object.keys(night.judge.scores)))].sort();
  return (
    <TableView summary="Show the nights as a table" caption="Reports by night">
      <thead>
        <tr>
          <th scope="col">Night</th>
          <th scope="col">Reports</th>
          <th scope="col">Claims</th>
          <th scope="col">Passed</th>
          <th scope="col">Withheld (by reason)</th>
          <th scope="col">Reworded</th>
          <th scope="col">Written without the LLM</th>
          <th scope="col">Judged by</th>
          {keys.map((key) => (
            <th scope="col" key={key}>
              {judgeName(key)}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {newestFirst(nights).map((night) => {
          const withheld = Object.entries(night.withheld)
            .filter(([, n]) => n > 0)
            .map(([rule, n]) => `${rule} ${n}`)
            .join(", ");
          return (
            <tr key={night.date}>
              <td>{formatDate(night.date)}</td>
              <td>{night.reports ?? "–"}</td>
              <td>{night.claims ?? "–"}</td>
              <td>{passedCount(night)}</td>
              <td>{withheld === "" ? "–" : withheld}</td>
              <td>{night.reworded}</td>
              <td>{night.gemini_errors ?? "–"}</td>
              <td>{judgedBy(night)}</td>
              {keys.map((key) => {
                const score = night.judge.scores[key];
                const shown = score === undefined || score === null ? "–" : score.toFixed(2);
                return <td key={key}>{shown}</td>;
              })}
            </tr>
          );
        })}
      </tbody>
    </TableView>
  );
}

export function ReportsSection({
  chip,
  online,
  threshold,
  issues,
}: {
  chip: ReactNode;
  online: MonitoringFile["online"];
  threshold: number;
  issues: OpenAlert[];
}) {
  return (
    <QuestionSection id="reports" question={QUESTIONS.reports} chip={chip}>
      <p className="section-text">
        Gemini drafts each patch report from the data. Before it&apos;s published, a verifier
        re-checks every claim: its numbers against the data, its quotes against the reviews, and
        any &quot;caused&quot; against the patch&apos;s estimate. A claim that fails is withheld; one
        that says &quot;caused&quot; where the patch&apos;s estimate doesn&apos;t back it is
        reworded to drop &quot;caused&quot; instead. So what&apos;s published has passed. An alert
        opens when fewer than{" "}
        {Math.round(threshold * 100)}% of the claims in the last 10 reports pass, because reports
        then lose too much.
      </p>
      <IssueList alerts={issues} label="Open issues" />
      <FactCheckRows nights={online.nights} />
      <p className="section-text">
        A second model also grades the reports: whether the cited reviews support their claim and
        whether cited figures are described correctly. It grades a few items a night and
        hasn&apos;t been checked against people&apos;s judgments yet, so its scores are in the
        table only.
      </p>
      {online.nights.length > 0 && <NightsTable nights={online.nights} />}
      <p className="method-note">
        How it&apos;s measured: the pre-verifier pass rate, the share of drafted claims the
        verifier passed, reworded ones included. The verifier&apos;s rules (V1 to V7) run in order on every claim before anyone
        sees it.{" "}
        <a href={`${REPO_URL}/blob/main/src/patchpulse/agent/verifier.py`}>
          The verifier&apos;s rules
        </a>
      </p>
    </QuestionSection>
  );
}
