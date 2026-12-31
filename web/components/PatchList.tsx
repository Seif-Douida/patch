"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";

import {
  FIRST_ROWS,
  MORE_ROWS,
  type Update,
  clearUpdates,
  listNote,
  updatesOf,
} from "@/lib/patches";
import { reportHref } from "@/lib/reports";
import { PATCH_LABELS, formatDate } from "@/lib/series";
import type { Patch } from "@/lib/types";
import { fullDay, rowWords } from "@/lib/verdict";

// Every update of a game: what the reviews did after each, newest first, eight at a time. Those
// followed by a clear change, and every post, are a click away. It opens under the game's picture.

type View = "updates" | "clear" | "posts";

function UpdateRow({ appid, update }: { appid: number; update: Update }) {
  const words = rowWords(update.verdict);
  const body = (
    <>
      <span className="update-name">{update.title}</span>
      <span className="update-day">
        {fullDay(update.start)}
        {words.change && `. ${words.change}.`}
      </span>
      <span className="update-level" data-level={update.verdict?.level ?? "waiting"}>
        {words.level}
      </span>
    </>
  );
  return (
    <li>
      {update.report ? (
        <Link
          className="update-row"
          data-row-focus=""
          href={reportHref(appid, update.report)}
          prefetch={false}
        >
          {body}
        </Link>
      ) : (
        <a className="update-row" data-row-focus="" href={update.url} rel="noopener noreferrer">
          {body}
        </a>
      )}
    </li>
  );
}

type MoreProps = { left: number; one: string; many: string; onMore: () => void };

function More({ left, one, many, onMore }: MoreProps) {
  if (left <= 0) return null;
  return (
    <p className="patch-more">
      <button type="button" onClick={onMore}>
        Show {Math.min(MORE_ROWS, left)} more
      </button>
      <span>{`${left} older ${left === 1 ? one : many}`}</span>
    </p>
  );
}

export function PatchList({ appid, patches }: { appid: number; patches: Patch[] }) {
  const updates = useMemo(() => updatesOf(patches), [patches]);
  const clear = useMemo(() => clearUpdates(updates), [updates]);
  const posts = useMemo(() => [...patches].sort((a, b) => b.date.localeCompare(a.date)), [patches]);
  const [view, setView] = useState<View>(updates.length > 0 ? "updates" : "posts");
  const [shown, setShown] = useState(FIRST_ROWS);

  function choose(next: View) {
    setView(next);
    setShown(FIRST_ROWS);
  }

  // "Show N more" moves focus to the first row it revealed: the button may be gone (nothing left),
  // and a keyboard or screen-reader user keeps their place instead of landing on the page.
  const section = useRef<HTMLElement>(null);
  const focusFrom = useRef<number | null>(null);
  useEffect(() => {
    const index = focusFrom.current;
    if (index === null) return;
    focusFrom.current = null;
    section.current?.querySelectorAll<HTMLElement>("[data-row-focus]")[index]?.focus();
  }, [shown]);

  const more = () => {
    focusFrom.current = shown;
    setShown((count) => count + MORE_ROWS);
  };

  const views: [View, string][] = [
    ["updates", `All updates (${updates.length})`],
    ["posts", `Every post (${posts.length})`],
  ];
  if (clear.length > 0) views.splice(1, 0, ["clear", `Clear changes (${clear.length})`]);
  const rows = view === "clear" ? clear : updates;
  const note = listNote(appid);

  return (
    <section
      ref={section}
      className="patch-list"
      aria-label="What the reviews did after each update"
    >
      <div className="range-filter patch-views" role="group" aria-label="Updates shown">
        {views.map(([name, label]) => (
          <button key={name} type="button" aria-pressed={view === name} onClick={() => choose(name)}>
            {label}
          </button>
        ))}
      </div>
      {note && <p className="bar-key">{note}</p>}
      {view === "clear" && (
        <p className="bar-key">
          A change close to an update isn&apos;t always the update&apos;s doing. Each report says
          what else came out.
        </p>
      )}

      {view !== "posts" &&
        (rows.length === 0 ? (
          <p>No updates in this period.</p>
        ) : (
          <>
            <ul className="update-rows">
              {rows.slice(0, shown).map((update) => (
                <UpdateRow key={update.start} appid={appid} update={update} />
              ))}
            </ul>
            <More left={rows.length - shown} one="update" many="updates" onMore={more} />
          </>
        ))}

      {view === "posts" &&
        (posts.length === 0 ? (
          <p>No official posts in this period.</p>
        ) : (
          <>
            <div className="table-scroll post-table">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Date</th>
                    <th scope="col">Post</th>
                    <th scope="col">Kind</th>
                  </tr>
                </thead>
                <tbody>
                  {posts.slice(0, shown).map((post) => (
                    <tr key={`${post.date}-${post.url}`}>
                      <td>{formatDate(post.date)}</td>
                      <td>
                        <a href={post.url} rel="noopener noreferrer" data-row-focus="">
                          {post.title}
                        </a>
                      </td>
                      <td>
                        <span
                          className={post.treatment ? "kind kind-treatment" : "kind"}
                          aria-hidden="true"
                        />
                        {PATCH_LABELS[post.type]}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <More left={posts.length - shown} one="post" many="posts" onMore={more} />
            <p className="method-note">
              Each post is labelled by its title. Major updates and patches get a report; the rest
              are listed beside a change when they came out close to it.
            </p>
          </>
        ))}
    </section>
  );
}
