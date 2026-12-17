"""Release membership: is a PR current-cycle work or previous-release work.

Implementation PRs follow git ancestry. A PR merged to main shipped in the
previous release when its merge is on the previous release branch: merged at
or before the branch point (the merge base of main and the branch), or
cherry-picked to the branch by a PR merged before that release's GA. Code
Freeze is not the boundary - main keeps feeding the previous release until the
branch is cut.

Proposal PRs follow the previous Code Freeze date, since kubevirt/enhancements
has no release branches and VEP docs declare targets unreliably (stale stage
lines would hide fresh design work). A proposal merged after the previous Code
Freeze is current-cycle design, one merged on or before it is previous-release.
"""

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from typing import Any

# Bot cherry-picks say "This is an automated cherry-pick of #N", manual ones
# vary: "Manual backport of #N", "manual cherrypick of <PR URL>",
# "manual cherry-pick for: <PR URL>", "Backports upstream PR #N".
_CHERRY_PICK_RE = re.compile(
    r"(?:cherry[- ]?pick|backport)s?\s+(?:of\s+|for:?\s+|upstream\s+)?"
    r"(?:PR\s+)?(?:#|https?://\S*/pull/)(\d+)",
    re.IGNORECASE,
)


def _parse_datetime(value: Any) -> datetime | None:
    """Coerce a GitHub timestamp (datetime or ISO string) to an aware datetime."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


@dataclass(frozen=True)
class ReleaseBoundary:
    """Where the previous release ends for implementation PRs merged to main."""

    version: str | None  # previous release, e.g. "v1.10"
    cutoff: datetime  # branch point, else the end of the previous Code Freeze day
    branch_point_pr: int | None = None
    backported: frozenset[int] = frozenset()

    def is_previous(self, number: int, merged_at: Any) -> bool:
        """Whether a PR merged to main at merged_at shipped in the previous release."""
        # The branch-point merge commit is dated up to a second before its
        # PR's merged_at, so match that PR by number.
        if number == self.branch_point_pr or number in self.backported:
            return True
        merged = _parse_datetime(merged_at)
        return merged is not None and merged <= self.cutoff


def release_boundary(indexed_context: dict[str, Any]) -> ReleaseBoundary | None:
    """Build the previous-release boundary from the indexed context.

    Falls back to the previous Code Freeze (cycle_start_date) when the branch
    point is unknown, and returns None when neither is available.
    """
    previous = indexed_context.get("previous_release") or {}
    cutoff = _parse_datetime(previous.get("branch_point"))
    if cutoff is None:
        cycle_start = indexed_context.get("cycle_start_date")
        if not cycle_start:
            return None
        cutoff = datetime.combine(date.fromisoformat(cycle_start), time.max, tzinfo=UTC)
    return ReleaseBoundary(
        version=previous.get("version"),
        cutoff=cutoff,
        branch_point_pr=previous.get("branch_point_pr"),
        backported=_backported_before_ga(
            indexed_context.get("prs_index") or [], previous.get("branch"), previous.get("ga")
        ),
    )


def _backported_before_ga(
    prs_index: list[dict[str, Any]], branch: str | None, ga: str | None
) -> frozenset[int]:
    """Numbers of PRs cherry-picked to branch by a PR merged before ga.

    Closed-unmerged cherry-picks do not count. Without a GA date every merged
    cherry-pick counts.
    """
    if not branch:
        return frozenset()
    ga_date = date.fromisoformat(ga) if ga else None
    numbers: set[int] = set()
    for pr in prs_index:
        merged = _parse_datetime(pr.get("merged_at"))
        if pr.get("base_ref") != branch or merged is None:
            continue
        if ga_date and merged.date() >= ga_date:
            continue
        text = f"{pr.get('title') or ''} {pr.get('body_preview') or pr.get('body') or ''}"
        numbers.update(int(n) for n in _CHERRY_PICK_RE.findall(text))
    return frozenset(numbers)


def classify_prs_by_release(impl_prs: list, boundary: ReleaseBoundary | None) -> tuple[list, list]:
    """Classify implementation PRs as current-release vs previous-release work.

    Previous-release work is git ancestry, not the Code Freeze date (see
    ReleaseBoundary.is_previous). Returns (current_release_prs,
    previous_release_prs). Closed-not-merged (abandoned) PRs are excluded
    from both lists; unknown-state PRs are treated as current-release
    (conservative) to prevent false exclusions when PR data is incomplete.
    """
    if boundary is None:
        return impl_prs, []
    current, previous = [], []
    for pr in impl_prs:
        if pr.state == "open":
            current.append(pr)
        elif pr.state == "merged" and pr.merged_at:
            if boundary.is_previous(pr.number, pr.merged_at):
                previous.append(pr)
            else:
                current.append(pr)
        elif pr.state == "merged":
            # merged_at not available - can't classify, treat as current (conservative)
            current.append(pr)
        elif pr.state == "closed":
            pass  # closed-not-merged (abandoned): excluded from both lists
        else:
            # unknown or unrecognized state: treat as current (conservative)
            current.append(pr)
    return current, previous
