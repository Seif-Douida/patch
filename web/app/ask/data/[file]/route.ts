import { askableGames } from "@/lib/ask";
import { askData } from "@/lib/askData";
import { loadGame, loadIndex } from "@/lib/data";

// One file per game (/ask/data/900001.json), written by the build. An answer comes from the API
// while the page is open, and takes its picture and its links from here.

export const dynamic = "force-static";
export const dynamicParams = false;

type Params = { file: string };

export function generateStaticParams(): Params[] {
  return askableGames(loadIndex()).map(({ appid }) => ({ file: `${appid}.json` }));
}

export async function GET(_request: Request, { params }: { params: Promise<Params> }) {
  const { file } = await params;
  return Response.json(askData(loadGame(Number.parseInt(file, 10))));
}
