"use client";

import { type ReactNode, useState } from "react";

/**
 * A part that opens on a click. Its content is drawn the first time it opens: the charts measure
 * their container, which has no size while it is closed.
 */
export function LazyDetails({ summary, children }: { summary: string; children: ReactNode }) {
  const [opened, setOpened] = useState(false);
  return (
    <details
      onToggle={(event) => {
        if (event.currentTarget.open) setOpened(true);
      }}
    >
      <summary>{summary}</summary>
      {opened && <div className="proof-body">{children}</div>}
    </details>
  );
}
