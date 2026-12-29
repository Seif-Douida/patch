import Link from "next/link";
import type { ReactNode } from "react";

import { LazyDetails } from "@/components/LazyDetails";
import { PatchList } from "@/components/PatchList";
import { type GameEvent, restLine } from "@/lib/events";
import { type Update, updatesOf } from "@/lib/patches";
import { reportHref } from "@/lib/reports";
import type { Patch } from "@/lib/types";

type Props = {
  appid: number;
  numbered: readonly GameEvent[]; // those with a number in the picture
  others: readonly Update[]; // the other updates in view
  patches: Patch[];
};

/** An event's number, the same in the picture and in its row. */
export function EventNumber({ event }: { event: GameEvent }) {
  return (
    <span className="event-number" data-kind={event.kind}>
      {event.number}
    </span>
  );
}

function EventRow({ appid, event }: { appid: number; event: GameEvent }) {
  const body: ReactNode = (
    <>
      <EventNumber event={event} />
      <span className="update-name">{event.name}</span>
      <span className="update-day">{event.line}</span>
      {event.chip && (
        <span className="update-level" data-level={event.level}>
          {event.chip}
        </span>
      )}
    </>
  );
  if (event.report) {
    return (
      <Link className="update-row" href={reportHref(appid, event.report)} prefetch={false}>
        {body}
      </Link>
    );
  }
  if (event.href) {
    return (
      <a className="update-row" href={event.href} rel="noopener noreferrer">
        {body}
      </a>
    );
  }
  return <div className="update-row">{body}</div>;
}

function listName(updates: number): string {
  if (updates === 0) return "See every post";
  return updates === 1 ? "See the update and every post" : `See all ${updates} updates`;
}

/**
 * Under a game's picture: what each of its numbers stands for and what the reviews did then. Every
 * other update, and every post, is one click away.
 */
export function EventList({ appid, numbered, others, patches }: Props) {
  if (numbered.length === 0 && patches.length === 0) return null;
  const rest = restLine(others);
  const clear = numbered.some(({ level }) => level === "clear" || level === "back");
  return (
    <div className="events">
      {numbered.length > 0 && (
        <ol className="update-rows" aria-label="What happened">
          {numbered.map((event) => (
            <li key={event.number}>
              <EventRow appid={appid} event={event} />
            </li>
          ))}
        </ol>
      )}
      {(rest || clear) && (
        <p className="events-rest">
          {rest}
          {rest && clear && " "}
          {clear &&
            "A change close to an update isn't always the update's doing: each report says what " +
              "else came out."}
        </p>
      )}
      {patches.length > 0 && (
        <LazyDetails summary={listName(updatesOf(patches).length)}>
          <PatchList appid={appid} patches={patches} />
        </LazyDetails>
      )}
    </div>
  );
}
