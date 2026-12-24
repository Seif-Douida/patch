import type { ReactNode } from "react";

import { agreementFloor, QUESTIONS } from "@/lib/answers";
import {
  formatValue,
  isOtherLabeller,
  labellerLine,
  modelName,
  retrainDecision,
  trainedOn,
} from "@/lib/monitoring";
import { formatDate } from "@/lib/series";
import type { AgreementWeek, MonitoringFile, OpenAlert } from "@/lib/types";

import { IssueList, QuestionSection } from "./CheckSummary";
import { EVAL_REPORT_URL } from "./MethodNote";
import { TableView } from "./TableView";

// Section 3 (design M6): the weekly agreement with the teacher, one row per week on a shared 0 to
// 1 scale, with the agreement when trained and the alert line drawn through every row.

const WIDTH = 300;
const ROWS = 8;
// An axis label's character width in viewBox units, to keep labels apart: the site's font measures
// 4.4 (words) to 5.3 (figures) at every screen width, since the text scales with the viewBox.
const CHAR = 5.5;
const AXIS_TICKS = [0, 0.25, 0.75, 1];

function x(value: number): number {
  return Math.min(Math.max(value, 0), 1) * WIDTH;
}

function isDrop(week: AgreementWeek, floor: number | null): boolean {
  return floor !== null && week.hi !== null && week.hi < floor;
}

function WeekMark({
  week,
  reference,
  floor,
  drop,
}: {
  week: AgreementWeek;
  reference: number | null;
  floor: number | null;
  drop: boolean;
}) {
  return (
    <svg
      className={drop ? "agreement-svg is-drop" : "agreement-svg"}
      viewBox={`0 0 ${WIDTH} 24`}
      aria-hidden="true"
    >
      {reference !== null && (
        <line className="agreement-reference" x1={x(reference)} y1="0" x2={x(reference)} y2="24" />
      )}
      {floor !== null && (
        <line className="agreement-floor" x1={x(floor)} y1="0" x2={x(floor)} y2="24" />
      )}
      {week.lo !== null && week.hi !== null && (
        <line className="agreement-range" x1={x(week.lo)} y1="12" x2={x(week.hi)} y2="12" />
      )}
      {week.value !== null && (
        <circle className="agreement-dot" cx={x(week.value)} cy="12" r="6" />
      )}
    </svg>
  );
}

function AxisMark({ reference, floor }: { reference: number | null; floor: number | null }) {
  const alert = floor === null ? null : `alert ${formatValue(floor, 2)}`;
  const trained = reference === null ? null : `trained ${formatValue(reference, 2)}`;
  // Where the two lines' labels sit: "alert" ends at its line, "trained" starts at its line.
  const taken: [number, number][] = [];
  if (alert !== null && floor !== null) taken.push([x(floor) - alert.length * CHAR, x(floor)]);
  if (trained !== null && reference !== null) {
    taken.push([x(reference), x(reference) + trained.length * CHAR]);
  }
  const ticks = AXIS_TICKS.filter((tick) => {
    if (tick === 0 || tick === 1) return true;
    const half = (String(tick).length * CHAR) / 2 + 4;
    return taken.every(([from, to]) => x(tick) + half < from || x(tick) - half > to);
  });
  return (
    <svg className="agreement-axis" viewBox={`0 0 ${WIDTH} 16`} aria-hidden="true">
      {ticks.map((tick) => (
        <text
          key={tick}
          className="axis-tick"
          x={x(tick)}
          y="12"
          textAnchor={tick === 0 ? "start" : tick === 1 ? "end" : "middle"}
        >
          {tick}
        </text>
      ))}
      {alert !== null && floor !== null && (
        <text className="axis-alert" x={x(floor) - 3} y="12" textAnchor="end">
          {alert}
        </text>
      )}
      {trained !== null && reference !== null && (
        <text className="axis-trained" x={x(reference) + 3} y="12" textAnchor="start">
          {trained}
        </text>
      )}
    </svg>
  );
}

function valueText(week: AgreementWeek): string {
  const value = formatValue(week.value, 2);
  if (week.lo === null || week.hi === null) return value;
  return `${value}, ${formatValue(week.lo, 2)} to ${formatValue(week.hi, 2)}`;
}

export function AgreementRows({ agreement }: { agreement: MonitoringFile["agreement"] }) {
  const { reference, weeks } = agreement;
  const floor = agreementFloor(agreement);
  const newest = [...weeks].sort((a, b) => b.window_end.localeCompare(a.window_end));
  if (newest.length === 0) return <p className="section-text">No week has been checked yet.</p>;
  const labellers = labellerLine(agreement);
  return (
    <>
      {labellers !== null && <p className="section-text">{labellers}</p>}
      <table className="agreement-rows">
        <caption className="visually-hidden">Agreement by week</caption>
        <thead>
          <tr>
            <th scope="col">Week to</th>
            <th scope="col">Agreement and its 95% range</th>
            <th scope="col">
              <span className="visually-hidden">Agreement</span>
            </th>
            <th scope="col">Reviews checked</th>
          </tr>
        </thead>
        <tbody>
          {newest.slice(0, ROWS).map((week) => {
            // ADR-025: another labeller's week is faded and never compared with the line.
            const other = isOtherLabeller(week, agreement);
            const drop = !other && isDrop(week, floor);
            const className = other ? "is-other-labeller" : drop ? "is-drop" : undefined;
            return (
              <tr key={week.window_end} className={className}>
                <td className="agreement-week">{formatDate(week.window_end)}</td>
                <td className="agreement-mark">
                  <WeekMark week={week} reference={reference} floor={floor} drop={drop} />
                </td>
                <td className="agreement-value">
                  {valueText(week)}
                  {drop && <span className="agreement-drop">Clear drop</span>}
                  {other && (
                    <span className="visually-hidden">
                      , labelled by {modelName(week.labeller)}, not compared with the line
                    </span>
                  )}
                </td>
                <td className="agreement-n">
                  {week.n ?? "–"}
                  {week.n !== null && (
                    <span className="cell-unit">{week.n === 1 ? " review" : " reviews"}</span>
                  )}
                </td>
              </tr>
            );
          })}
          <tr className="agreement-axis-row" aria-hidden="true">
            <td />
            <td>
              <AxisMark reference={reference} floor={floor} />
            </td>
            <td />
            <td />
          </tr>
        </tbody>
      </table>
      <p className="agreement-note">Fewer reviews checked means a wider range.</p>
      <TableView summary="Show the weeks as a table" caption="Agreement weeks">
        <thead>
          <tr>
            <th scope="col">Week</th>
            <th scope="col">Macro-F1</th>
            <th scope="col">95% interval</th>
            <th scope="col">Reviews</th>
          </tr>
        </thead>
        <tbody>
          {newest.map((week) => (
            <tr key={week.window_end}>
              <td>{formatDate(week.window_end)}</td>
              <td>{formatValue(week.value)}</td>
              <td>
                {week.lo === null || week.hi === null
                  ? "–"
                  : `${formatValue(week.lo)} to ${formatValue(week.hi)}`}
              </td>
              <td>{week.n ?? "–"}</td>
            </tr>
          ))}
        </tbody>
      </TableView>
    </>
  );
}

function paragraph(agreement: MonitoringFile["agreement"]): string {
  const opening =
    "Every other night a large language model labels a sample of new reviews, and each week the small " +
    "model's labels are compared with its labels.";
  if (agreement.reference === null) {
    return `${opening} Its agreement when trained isn't recorded yet, so no alert can open.`;
  }
  const reference = ` When it was trained, the small model agreed with it at ${formatValue(agreement.reference, 2)}, on a scale where 1 is full agreement.`;
  const floor = agreementFloor(agreement);
  const alert =
    floor === null
      ? ""
      : ` An alert opens only when a week's whole range falls below ${formatValue(floor, 2)}.`;
  return `${opening}${reference}${alert}`;
}

export function ModelSection({
  chip,
  agreement,
  retrain,
  champion,
  issues,
}: {
  chip: ReactNode;
  agreement: MonitoringFile["agreement"];
  retrain: MonitoringFile["retrain"];
  champion: MonitoringFile["champion"];
  issues: OpenAlert[];
}) {
  const trained = champion === null ? null : trainedOn(champion.model_version);
  const labeller = agreement.reference_labeller;
  // Decision 1 only labelled for a model that had learned from Gemma (ADR-025).
  const distilled =
    labeller === "gemini-decision-1"
      ? "the model was distilled from Gemma 4 31B's labels"
      : "the teacher the model was distilled from";
  return (
    <QuestionSection id="model" question={QUESTIONS.model} chip={chip}>
      <p className="section-text">{paragraph(agreement)}</p>
      <IssueList alerts={issues} label="Open issues" />
      <AgreementRows agreement={agreement} />
      <h3>Retraining</h3>
      <p className="section-text">
        The model is retrained on the first night of each month and whenever a drift alert opens.
        A new model replaces the current one only if it passes every check, including being
        clearly better on recent reviews; it then arrives as a pull request.
      </p>
      <p className="section-text">{retrainDecision(retrain)}</p>
      {champion !== null && (
        <p className="section-text">
          {trained === null
            ? `The current model is version ${champion.version}.`
            : `The current model is version ${champion.version}, trained on ${trained}.`}
        </p>
      )}
      <p className="method-note">
        How it&apos;s measured: macro-F1 over all the aspects, against the labels of{" "}
        {modelName(labeller)} ({distilled}), with a 95% bootstrap interval. The model is TF-IDF
        with logistic regression (&quot;S0&quot;).{" "}
        <a href={EVAL_REPORT_URL}>How the model was evaluated</a>
      </p>
    </QuestionSection>
  );
}
