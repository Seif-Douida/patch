import type { ReactNode } from "react";

/** A table folded under a summary, scrolling inside the fold on narrow screens. */
export function TableView({
  summary,
  caption,
  children,
}: {
  summary: string;
  caption: string;
  children: ReactNode;
}) {
  return (
    <details className="table-view">
      <summary>{summary}</summary>
      <div className="table-scroll">
        <table>
          <caption className="visually-hidden">{caption}</caption>
          {children}
        </table>
      </div>
    </details>
  );
}
