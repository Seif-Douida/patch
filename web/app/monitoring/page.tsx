import type { Metadata } from "next";
import Link from "next/link";

import { AlertRulesTable } from "@/components/AlertRulesTable";
import { CheckSummary, StatusChip, type SummaryRow } from "@/components/CheckSummary";
import { DataChip, DataLine } from "@/components/DataAnswer";
import { DataSection } from "@/components/DataSection";
import { ModelSection } from "@/components/ModelSection";
import { ReportsSection } from "@/components/ReportsSection";
import { ReviewsSection } from "@/components/ReviewsSection";
import { issuesFor } from "@/lib/alertRules";
import {
  dataInputs,
  modelAnswer,
  openRuleIds,
  QUESTIONS,
  reportsAnswer,
  reviewsAnswer,
  verifierThreshold,
} from "@/lib/answers";
import { loadAlerts, loadIndex, loadMonitoring } from "@/lib/data";
import { trainedOn } from "@/lib/monitoring";

export const metadata: Metadata = {
  title: "Monitoring",
  description: "How PatchPulse checks its own data, model and reports every other night.",
};

/**
 * Monitoring (design M1-M8): four plain questions answered first, then a section for each with its
 * paragraph, its chart and its table, then what opens an issue. Static: the data is the night's
 * monitoring.json and the open issues publish-site.yml lists at build time; only the data's
 * freshness is checked again in the browser, against the visitor's clock.
 */
export default function MonitoringPage() {
  const monitoring = loadMonitoring();
  const alerts = loadAlerts();
  const index = loadIndex();

  const frame = (
    <header className="monitoring-header">
      <p className="report-where">
        <Link href="/how-we-know/" prefetch={false}>
          How we know
        </Link>
      </p>
      <h1>How PatchPulse checks itself</h1>
      <p>
        Every other night, PatchPulse checks its own work: that its data is current, that the
        model reading the reviews still reads them well, and that the claims in its reports match
        the data. A check that fails opens an issue on GitHub.
      </p>
    </header>
  );

  if (monitoring === null) {
    return (
      <>
        {frame}
        <CheckSummary rows={[]} alerts={alerts} rulesLink={false} />
        <p className="monitoring-empty">
          The monitoring data appears after the next night with this page&apos;s pipeline.
        </p>
      </>
    );
  }

  const open = openRuleIds(alerts, monitoring.rules);
  const inputs = dataInputs(monitoring, index, open);
  const reviews = reviewsAnswer(monitoring, open);
  const model = modelAnswer(monitoring, open);
  const reports = reportsAnswer(monitoring, open);
  const rows: SummaryRow[] = [
    {
      href: "#data",
      question: QUESTIONS.data,
      chip: <DataChip inputs={inputs} />,
      line: <DataLine inputs={inputs} />,
    },
    {
      href: "#reviews",
      question: QUESTIONS.reviews,
      chip: <StatusChip answer={reviews.answer} />,
      line: reviews.line,
    },
    {
      href: "#model",
      question: QUESTIONS.model,
      chip: <StatusChip answer={model.answer} />,
      line: model.line,
    },
    {
      href: "#reports",
      question: QUESTIONS.reports,
      chip: <StatusChip answer={reports.answer} />,
      line: reports.line,
    },
  ];
  const champion = monitoring.champion;

  return (
    <>
      {frame}
      <CheckSummary rows={rows} alerts={alerts} />
      <DataSection
        chip={<DataChip inputs={inputs} />}
        runs={monitoring.pipeline}
        publishing={{ runId: index.data_version, date: index.generated_at.slice(0, 10) }}
        dataQuality={monitoring.data_quality}
        issues={issuesFor("data", alerts, monitoring.rules)}
      />
      <ReviewsSection
        chip={<StatusChip answer={reviews.answer} />}
        drift={monitoring.drift}
        trainedOn={champion === null ? null : trainedOn(champion.model_version)}
        issues={issuesFor("reviews", alerts, monitoring.rules)}
      />
      <ModelSection
        chip={<StatusChip answer={model.answer} />}
        agreement={monitoring.agreement}
        retrain={monitoring.retrain}
        champion={champion}
        issues={issuesFor("model", alerts, monitoring.rules)}
      />
      <ReportsSection
        chip={<StatusChip answer={reports.answer} />}
        online={monitoring.online}
        threshold={verifierThreshold(monitoring.rules)}
        issues={issuesFor("reports", alerts, monitoring.rules)}
      />
      <section className="monitoring-section" id="rules" aria-labelledby="rules-title">
        <h2 id="rules-title">What opens an issue</h2>
        {monitoring.rules.length > 0 ? (
          <AlertRulesTable rules={monitoring.rules} />
        ) : (
          <p className="section-text">No alert rule is listed yet.</p>
        )}
      </section>
    </>
  );
}
