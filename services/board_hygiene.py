"""Board hygiene: the human-field checks behind the digest's board section.

The release team owns the board's human fields (membership through Status,
SIG, Target Stage, VEP reviewer) and the owners own the titles. Each check
reads facts discovery already computed - the tracker-scope class and its
one-line evidence, the board field values as set, the attributed
current-cycle proposal PRs - and turns a mismatch into one role-form ask.
The agent never writes these fields: the digest is the only channel.
"""

from collections.abc import Iterator
from typing import NamedTuple

from services.attribution import extract_tracking_issue
from state import VEPInfo

INDEX_INCOMPLETE_NOTE = ("Skipped this cycle: the GitHub index is incomplete (see the index alert), "
                         "so board facts may be wrong.")


class HygieneFinding(NamedTuple):
    vep_id: int
    check: str  # Stable check name, one of CHECK_ORDER
    ask: str  # "<role> to <action> (<evidence>)"


# Digest order: membership, Status, reviewer, titles, then empty fields.
CHECK_ORDER = ("remove", "confirm", "proposed", "unchanged", "tracked_ready",
               "tracked_reviewer", "tracked_no_design", "tracker_title",
               "proposal_title", "fill")


def _fields(vep: VEPInfo) -> dict:
    return (vep.board_fields or {}).get("fields") or {}


def _is_empty(value) -> bool:
    return not str(value or "").strip()


def _join(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"


def _membership(vep: VEPInfo, release: str) -> Iterator[HygieneFinding]:
    """Status against the scope class: out leaves the board, an unconfirmed
    target goes back to the owner, an owner commitment or body target on an
    untriaged item is Proposed for consideration."""
    status = vep.current_milestone.status
    evidence = vep.scope_evidence or ""
    if vep.scope == "out":
        yield HygieneFinding(vep.tracking_issue_id, "remove",
                             f"release team to set Status to Removed from Milestone ({evidence})")
        return
    # A body-only target whose owner has not answered the release team's
    # ask is not confirmed yet (the body may be stale).
    body_target_unanswered = (vep.scope == "declared" and status == "unset"
                              and vep.pending_ping is not None)
    if vep.scope == "undeclared" or body_target_unanswered:
        if vep.pending_ping is not None:
            evidence += f", ask to the owner unanswered for {vep.pending_ping.days_unanswered} days"
        yield HygieneFinding(vep.tracking_issue_id, "confirm",
                             f"owner to confirm {release} or drop it ({evidence})")
    elif status == "unset" and vep.scope in ("committed", "declared"):
        yield HygieneFinding(vep.tracking_issue_id, "proposed",
                             f"release team to set Status to Proposed for consideration ({evidence})")


def _unchanged_status(vep: VEPInfo) -> Iterator[HygieneFinding]:
    if vep.current_milestone.status == "Unchanged":
        yield HygieneFinding(vep.tracking_issue_id, "unchanged",
                             "release team to replace Status Unchanged with a Status the "
                             "release workflow defines")


def _ready_for_tracked(vep: VEPInfo) -> Iterator[HygieneFinding]:
    """Proposed, a VEP reviewer assigned, and this cycle's design merged with
    no proposal still open: what the release team accepts as Tracked."""
    if (vep.current_milestone.status != "Proposed for consideration"
            or vep.scope not in ("committed", "declared")
            or _is_empty(_fields(vep).get("VEP reviewer"))
            or any(pr.state == "open" for pr in vep.enhancement_prs)):
        return
    merged = [pr for pr in vep.enhancement_prs if pr.state == "merged" and pr.merged_at]
    if merged:
        design = max(merged, key=lambda pr: pr.merged_at)
        yield HygieneFinding(vep.tracking_issue_id, "tracked_ready",
                             f"release team to consider Status Tracked (design merged in "
                             f"enhancements#{design.number}, VEP reviewer assigned)")


def _tracked_without_reviewer(vep: VEPInfo) -> Iterator[HygieneFinding]:
    if vep.current_milestone.status == "Tracked" and _is_empty(_fields(vep).get("VEP reviewer")):
        yield HygieneFinding(vep.tracking_issue_id, "tracked_reviewer",
                             "release team to assign a VEP reviewer (Tracked requires one)")


def _tracked_no_design(vep: VEPInfo) -> Iterator[HygieneFinding]:
    """Tracked promises this cycle's design. Design-phase only: after VEP
    Freeze a Tracked item without a merged design is the freeze policy's
    violation (a granted exception is invisible to the index), not a
    board-field mismatch."""
    if vep.current_milestone.status != "Tracked":
        return
    if any(pr.state == "merged" for pr in vep.enhancement_prs):
        return
    open_proposals = [pr.number for pr in vep.enhancement_prs if pr.state == "open"]
    evidence = f", enhancements#{open_proposals[0]} open" if open_proposals else ""
    yield HygieneFinding(vep.tracking_issue_id, "tracked_no_design",
                         f"release team to check Status Tracked (no VEP PR merged "
                         f"this cycle{evidence})")


def _tracker_title(vep: VEPInfo) -> Iterator[HygieneFinding]:
    """The VEP number is the tracker's issue number, so its title should
    carry that number."""
    named = extract_tracking_issue(vep.title, "")
    if named != vep.tracking_issue_id:
        detail = f"it names VEP {named}" if named is not None else "it names no VEP number"
        yield HygieneFinding(vep.tracking_issue_id, "tracker_title",
                             f'owner to put "VEP {vep.tracking_issue_id}" in the tracker title ({detail})')


def _proposal_titles(vep: VEPInfo) -> Iterator[HygieneFinding]:
    """An open proposal PR attributed to this VEP whose title names another
    VEP number (attribution trusts the body's declaration over the title)."""
    for pr in vep.enhancement_prs:
        if pr.state != "open":
            continue
        named = extract_tracking_issue(pr.title, "")
        if named is not None and named != vep.tracking_issue_id:
            yield HygieneFinding(vep.tracking_issue_id, "proposal_title",
                                 f"author to correct the VEP number in the enhancements#{pr.number} "
                                 f"title (it names VEP {named})")


def _empty_fields(vep: VEPInfo) -> Iterator[HygieneFinding]:
    """Empty SIG, Target Stage or VEP reviewer on a committed item. A
    Tracked item's missing reviewer has its own line."""
    if vep.scope != "committed":
        return
    fields = _fields(vep)
    missing = []
    if _is_empty(fields.get("SIG")):
        labels = sorted(label for label in (vep.board_fields or {}).get("labels") or []
                        if label.startswith("sig/"))
        missing.append(f"SIG (labels: {', '.join(labels)})" if labels else "SIG")
    if vep.current_milestone.target_stage == "unknown":
        missing.append("Target Stage")
    if vep.current_milestone.status != "Tracked" and _is_empty(fields.get("VEP reviewer")):
        missing.append("VEP reviewer")
    if missing:
        yield HygieneFinding(vep.tracking_issue_id, "fill", f"release team to fill {_join(missing)}")


_ITEM_CHECKS = (_unchanged_status, _ready_for_tracked, _tracked_without_reviewer,
                _tracker_title, _proposal_titles, _empty_fields)


def board_hygiene_findings(veps: list[VEPInfo], current_release: str | None,
                           release_phase: str | None = None) -> list[HygieneFinding]:
    """Every finding over the board items, ordered by check, then VEP number.

    VEPs without board data (mock VEPs) have no human fields to check.
    """
    release = current_release or "the current release"
    findings: list[HygieneFinding] = []
    for vep in veps:
        if not vep.board_fields:
            continue
        findings.extend(_membership(vep, release))
        # Fixing the fields or titles of an item leaving the board is wasted work.
        if vep.scope == "out":
            continue
        for check in _ITEM_CHECKS:
            findings.extend(check(vep))
        if release_phase == "design":
            findings.extend(_tracked_no_design(vep))
    return sorted(findings, key=lambda f: (CHECK_ORDER.index(f.check), f.vep_id))


def board_hygiene_digest(veps: list[VEPInfo], current_release: str | None,
                         index_complete: bool,
                         release_phase: str | None = None) -> list[str]:
    """The digest's board section, one line per finding.

    An incomplete index can fake findings (a missing open proposal makes a
    VEP look shipped, a missing merged PR makes a body target look stale),
    and each line asks a human to act, so the checks are skipped instead.
    """
    if not index_complete:
        return [INDEX_INCOMPLETE_NOTE]
    return [f"VEP {f.vep_id}: {f.ask}"
            for f in board_hygiene_findings(veps, current_release, release_phase)]
