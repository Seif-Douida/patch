import type { Metadata } from "next";
import { notFound } from "next/navigation";

import { ReportPicture } from "@/components/ReportPicture";
import { ReportView } from "@/components/ReportView";
import { loadGame, loadIndex, loadReport } from "@/lib/data";
import { type Update, updatesOf } from "@/lib/patches";
import { reportShare } from "@/lib/reportPicture";
import type { GameData } from "@/lib/types";

type Params = { appid: string; bundle: string };
type Props = { params: Promise<Params> };

export const dynamicParams = false;

// A static export needs at least one page per dynamic route. Until the first report is published,
// the route has this one, which is a 404.
export const NO_REPORTS = "none";

/**
 * A page per report a patch links (the export writes only those), for every game: both params
 * come from here, since the game's segment sets its params in its page, not a layout.
 */
export function generateStaticParams(): Params[] {
  const games = loadIndex().games;
  const params = games.flatMap((summary) => {
    const bundles = loadGame(summary.appid)
      .patches.map((patch) => patch.report)
      .filter((bundle) => bundle !== null);
    return [...new Set(bundles)].sort().map((bundle) => ({ appid: String(summary.appid), bundle }));
  });
  if (params.length > 0) return params;
  return [{ appid: String(games[0]?.appid ?? 0), bundle: NO_REPORTS }];
}

function updateOf(game: GameData, bundle: string): Update | undefined {
  return updatesOf(game.patches).find((update) => update.report === bundle);
}

function heading(update: Update | undefined): string {
  return update ? `After ${update.title}` : "Report";
}

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const { appid, bundle } = await params;
  if (bundle === NO_REPORTS) return {};
  const game = loadGame(Number(appid));
  return { title: `${heading(updateOf(game, bundle))}, ${game.name}` };
}

export default async function ReportPage({ params }: Props) {
  const { appid, bundle } = await params;
  if (bundle === NO_REPORTS) notFound();
  const game = loadGame(Number(appid));
  const { report, verdict, said } = loadReport(bundle);
  if (report.appid !== game.appid) notFound();
  const shown = verdict ?? report.verdict ?? null;
  const share = reportShare(game.series, report.window, shown);
  const update = updateOf(game, bundle);

  return (
    <ReportView
      report={report}
      verdict={shown}
      said={said}
      heading="h1"
      fallbackTitle={heading(update)}
      game={game}
      picture={share && <ReportPicture share={share} verdict={shown} />}
      patches={game.patches}
      update={update}
      model={loadIndex().aspect_model}
    />
  );
}
