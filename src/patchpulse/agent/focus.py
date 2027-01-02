"""The days a question is answered for, when the ones it names are wider than the change.

"Why did reviews drop in October?" names a month. One bad week gets lost in it: the month shows no
clear change, while the page of the update that came out that week shows a clear fall. So when the
days asked about have no clear change, the updates inside them are looked at, each with the verdict
its own page shows. The one with the biggest clear change gives the answer its days; `Scope.asked`
keeps those of the question, and the page says both.

It isn't a search for the worst week, which would keep the luckiest of many and bring false alarms:
every verdict here is one the site already shows. Of simulated questions whose days show no clear
change, 11% move to an update's days, and 3.3% with pretend updates on days without any
(reports/evals/vague-questions.md). What no update started, such as a sale, is found only when the
days asked about show it.
"""

from __future__ import annotations

from dataclasses import replace

from patchpulse.agent.bundle import Bundle
from patchpulse.agent.evidence import Asked, Scope, days_in
from patchpulse.agent.store import scope_verdict, shown_scopes
from patchpulse.agent.tools import Tools, Trace
from patchpulse.agent.verdict import CLEAR_LEVELS

WEEK_DAYS = 7  # a question about a week or less keeps its days


def focused(bundle: Bundle, scope: Scope) -> Scope:
    """`scope`, or the days of the update inside it whose page shows the biggest clear change."""
    if days_in(scope.window) <= WEEK_DAYS:
        return scope
    first, last = scope.window
    pages = [
        page
        for bundle_id, page in shown_scopes(bundle).items()
        if page.appid == scope.appid
        and first <= page.start <= last
        # A question about one update isn't answered with another.
        and scope.bundle_id in (None, bundle_id)
    ]
    if not pages:
        return scope
    tools = Tools(bundle, Trace(run="focus"))  # its own: these calls aren't the report's evidence
    asked = scope_verdict(tools, scope)
    if asked.level != "none" or asked.before is None or asked.after is None:
        return scope
    found: tuple[int, Scope] | None = None
    for page in sorted(pages, key=lambda p: p.start):
        verdict = scope_verdict(tools, page)
        if verdict.level in CLEAR_LEVELS and None not in (verdict.before, verdict.after):
            moved = abs((verdict.after or 0) - (verdict.before or 0))
            if found is None or moved > found[0]:
                found = moved, page
    if found is None:
        return scope
    return replace(found[1], asked=Asked(first, last, asked.before, asked.after))
