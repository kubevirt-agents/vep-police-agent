"""The board comment contract: what a VEP's Agent Comment may say.

A comment is one sentence of fact followed by the next step for one role -
"<fact>. Next: <role> to <action>." The fact comes only from the VEP's fact
sheet: the PRs the board's Proposal PRs and Impl PRs fields show, with their
code-computed turn state, so a comment can never cite a PR the fields do not
list. Names and @handles never appear - the role says who acts. Every
comment the LLM writes is checked here; one that breaks a rule is sent back
once, and if it still fails it is replaced by a template built in code and
marked "(auto)".
"""

import re
from collections.abc import Iterable
from datetime import datetime
from typing import Any

from config.config import ENHANCEMENTS_APPROVER_LOGINS, RELEASE_TEAM_LOGINS
from services.indexer import is_blocking_label
from services.urgency import PRWaitFacts

MAX_COMMENT_CHARS = 280
AUTO_MARKER = "(auto)"

_CITED_PR = re.compile(r"#(\d+)|/(?:pull|issues)/(\d+)|\bPR\s?#?(\d+)", re.IGNORECASE)
_NAMED_VEP = re.compile(r"\bVEP[-# ]?(\d+)\b", re.IGNORECASE)
_SNAKE_CASE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_TRACKED = re.compile(r"\btracked\b", re.IGNORECASE)
_HANDLE = re.compile(r"(?<![\w/@])@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?")
_NEXT_ACTION = re.compile(r"(?:author|reviewer|approver|owner|release team) to \S", re.IGNORECASE)

# The analysis prompt and the rewrite prompt state the rules validate_comment
# enforces.
COMMENT_RULES = f"""BOARD COMMENT CONTRACT - health_summary and suggested_action become the board's
Agent Comment, rendered as "<health_summary> Next: <suggested_action>." and checked in code.
A comment that breaks a rule is sent back once, then replaced by a code template marked
"{AUTO_MARKER}":
- Write it ONLY from the VEP's fact_sheet: its proposal_prs and impl_prs are exactly the PRs
  the board's PR fields show, each with its state and, when open, whose turn it is.
- Cite a PR as #N only when N is in fact_sheet.proposal_prs or fact_sheet.impl_prs. Name
  another VEP as "VEP N" (never #N) only when N is in fact_sheet.related_veps, and mention
  previous-release work without PR numbers.
- Never write a person's name or @handle - name the role instead.
- Plain words only: no field names or code identifiers (nothing joined by underscores).
- Write "Tracked" only when fact_sheet.board_status is "Tracked".
- health_summary: ONE sentence stating the most important fact, without "Next:".
- suggested_action: always set, as "<role> to <action>", optionally ending "by <date>", where
  <role> is exactly one of: author, reviewer, approver, owner, release team.
- The whole comment is at most {MAX_COMMENT_CHARS} characters."""

# A level the LLM moved, in the words of the "(auto)" comment.
_MOVE_PHRASES = {
    "CONTESTED": "raised a level as the direction is contested",
    "STAGE_GAP": "raised a level as the targeted stage has no design yet",
    "IMPL_BLOCKED": "raised a level as the implementation is blocked",
    "UNRESOLVED": "raised a level as an open decision is pending",
    "PROGRESSING": "lowered a level as the work is progressing",
    "SETTLED": "lowered a level as nothing is pending",
}

_MAINTAINER_LOGINS = frozenset(
    login.lower()
    for login in [*ENHANCEMENTS_APPROVER_LOGINS,
                  *(login for logins in RELEASE_TEAM_LOGINS.values() for login in logins)]
)


def render_comment(fact: str | None, action: str | None, auto: bool = False) -> str:
    """The board text: "<fact>. Next: <action>.", prefixed "(auto)" for a
    code-written comment."""
    parts = []
    fact = (fact or "").strip().rstrip(".")
    if fact:
        parts.append(f"{fact}.")
    action = (action or "").strip().rstrip(".")
    if action:
        parts.append(f"Next: {action}.")
    comment = " ".join(parts)
    return f"{AUTO_MARKER} {comment}" if auto else comment


def build_fact_sheet(vep, row: dict[str, Any] | None, now: datetime) -> dict[str, Any]:
    """The facts a VEP's board comment may state.

    The PR lists are the board's Proposal PRs and Impl PRs fields (the VEP's
    summary-table row) joined with the VEP's PR data. A board PR the VEP data
    lacks (widened by the summary table) carries the row's own state
    metadata; VEP PRs the board does not show (previous-release work) are
    left out. related_veps is the tracker numbers of the VEPs the index links
    to this one - the only other VEPs a comment may name.
    """
    row = row or {}
    proposals = {pr.number: pr for pr in vep.enhancement_prs or []}
    impls = {pr.number: pr for pr in vep.implementation_prs or []}
    ping = vep.pending_ping
    return {
        "tracker": vep.tracking_issue_id,
        "related_veps": [related.tracking_issue_id for related in vep.related_veps or []],
        "board_status": vep.current_milestone.status,
        "scope": vep.scope,
        "target_stage": vep.resolved_target_stage or vep.current_milestone.target_stage,
        "proposal_prs": [_pr_facts(p, proposals.get(p["number"]), now)
                         for p in row.get("proposal_prs", [])],
        "impl_prs": [_pr_facts(p, impls.get(p["number"]), now)
                     for p in row.get("impl_prs", [])],
        "pending_ask_days": ping.days_unanswered if ping else None,
    }


def _pr_facts(entry: dict[str, Any], pr, now: datetime) -> dict[str, Any]:
    if pr is None:
        # A board PR the VEP data lacks (widened by the summary table): the
        # row's own metadata, never an invented turn.
        return {key: entry[key] for key in ("number", "state", "merged_on") if key in entry}
    number = entry["number"]
    facts: dict[str, Any] = {"number": number, "state": pr.state}
    if pr.state == "merged" and pr.merged_at:
        facts["merged_on"] = pr.merged_at.date().isoformat()
    if pr.state == "open":
        wait = PRWaitFacts(pr, now)
        turn, reason = _turn(pr, wait)
        waiting_days = None
        if turn == "author":
            waiting_days = wait.waiting_days
        elif turn:
            waiting_days = wait.reviewer_wait_days
        facts.update({
            "turn": turn,
            "turn_reason": reason,
            "waiting_days": waiting_days,
            "days_since_maintainer_engagement": wait.engagement_days,
        })
    return facts


def _turn(pr, wait: PRWaitFacts) -> tuple[str | None, str]:
    """Whose turn an open PR is on, and why - the code-computed turn when the
    conversation carries it, else derived from the older review shape."""
    conv = pr.conversation or {}
    reason = conv.get("waiting_reason")
    if wait.author_turn:
        return "author", reason or _author_reason(pr, conv)
    if wait.approval == "full":
        return None, "approved"
    if wait.approval == "partial":
        return "approver", reason or "only the final approval missing"
    return "reviewer", reason or "awaiting review"


def _author_reason(pr, conv: dict[str, Any]) -> str:
    if conv.get("is_draft") or pr.is_draft:
        return "draft"
    if conv.get("changes_requested_unaddressed"):
        return "unaddressed change request"
    blockers = sorted({label for label in (conv.get("blocking_labels") or []) + (pr.labels or [])
                       if is_blocking_label(label)})
    return "blocked by " + ", ".join(blockers)


def person_logins(vep) -> set[str]:
    """Every login a VEP's data carries plus the known maintainers, lower-cased:
    the names its comment must never contain."""
    logins = set(_MAINTAINER_LOGINS)
    board = vep.board_fields or {}
    candidates: list[Any] = [vep.owner, board.get("author"), *(board.get("assignees") or [])]
    if vep.tracking_issue:
        candidates.append(vep.tracking_issue.author)
    candidates += [statement.author for statement in vep.owner_statements or []]
    if vep.pending_ping:
        candidates += [vep.pending_ping.asked_by, *vep.pending_ping.mentions]
    for pr in list(vep.enhancement_prs or []) + list(vep.implementation_prs or []):
        conv = pr.conversation or {}
        candidates += [pr.author, conv.get("last_comment_author"), *(conv.get("unaddressed_by") or [])]
        candidates += [review.get("author") for review in conv.get("reviews") or []]
        candidates += [comment.get("author") for comment in conv.get("recent_comments") or []]
    logins.update(login.lower() for login in candidates
                  if isinstance(login, str) and login and login != "unknown")
    return logins


def _citable_prs(fact_sheet: dict[str, Any]) -> set[int]:
    return {pr["number"] for pr in fact_sheet.get("proposal_prs", []) + fact_sheet.get("impl_prs", [])}


def _cited_pr_numbers(comment: str) -> set[int]:
    """PR numbers a comment cites, in any form: #N, PR N, PR #N, or a
    /pull/N or /issues/N URL."""
    return {int(n) for groups in _CITED_PR.findall(comment) for n in groups if n}


def validate_comment(comment: str, fact_sheet: dict[str, Any], logins: Iterable[str]) -> list[str]:
    """The contract rules a rendered comment breaks, one message each (empty
    when it is valid). The messages go back to the LLM in the rewrite call."""
    errors = []
    citable = _citable_prs(fact_sheet)
    stray = sorted(_cited_pr_numbers(comment) - citable - {fact_sheet.get("tracker")})
    if stray:
        allowed = ", ".join(f"#{n}" for n in sorted(citable)) or "none"
        errors.append(f"cites {', '.join(f'#{n}' for n in stray)}, which the fact sheet does not "
                      f"list (citable PRs: {allowed})")
    related = set(fact_sheet.get("related_veps") or [])
    unrelated = sorted({int(n) for n in _NAMED_VEP.findall(comment)} - related
                       - {fact_sheet.get("tracker")})
    if unrelated:
        allowed = ", ".join(f"VEP {n}" for n in sorted(related)) or "none"
        errors.append(f"names {', '.join(f'VEP {n}' for n in unrelated)}, which the fact sheet "
                      f"does not link to this VEP (related VEPs: {allowed})")
    identifiers = sorted(set(_SNAKE_CASE.findall(comment)))
    if identifiers:
        errors.append(f"uses code identifiers ({', '.join(identifiers)}) instead of plain words")
    status = fact_sheet.get("board_status")
    if status != "Tracked" and _TRACKED.search(comment):
        errors.append(f'says "Tracked" but the board Status is "{status}"')
    people = sorted(set(_HANDLE.findall(comment)) | {
        login for login in logins
        if re.search(rf"(?<![\w-]){re.escape(login)}(?![\w-])", comment, re.IGNORECASE)})
    if people:
        errors.append(f"names a person ({', '.join(people)}) instead of a role")
    if len(comment) > MAX_COMMENT_CHARS:
        errors.append(f"is {len(comment)} characters long, at most {MAX_COMMENT_CHARS} allowed")
    head, separator, action = comment.rpartition(" Next: ")
    if (not separator or not head.strip() or "Next:" in head
            or not _NEXT_ACTION.match(action) or not comment.endswith(".")):
        errors.append('does not end with "Next: <role> to <action>." after one sentence of fact '
                      "(role: author, reviewer, approver, owner or release team)")
    return errors


def auto_comment(computed: dict[str, Any], final: dict[str, Any],
                 fact_sheet: dict[str, Any]) -> tuple[str, str]:
    """The (fact, next step) of the code-written "(auto)" comment.

    The fact is the computed verdict's summary, plus the LLM's move when one
    changed the level; the next step is the computed one, else whose turn
    the first open board PR is on.
    """
    fact = (computed.get("health_summary") or "").strip().rstrip(".")
    move = final.get("level_move") or {}
    if final.get("attention_level") != computed.get("attention_level") and move.get("applied"):
        phrase = _MOVE_PHRASES.get(move.get("reason_code"))
        if phrase:
            fact = f"{fact}, {phrase}"
    return fact, computed.get("suggested_action") or _turn_action(fact_sheet)


def _turn_action(fact_sheet: dict[str, Any]) -> str:
    for pr in fact_sheet.get("proposal_prs", []) + fact_sheet.get("impl_prs", []):
        if pr.get("state") != "open":
            continue
        number, turn, reason = pr["number"], pr.get("turn"), pr.get("turn_reason") or ""
        if turn == "author":
            if reason in ("draft", "work in progress"):
                return f"author to mark #{number} ready for review"
            if reason == "own hold":
                return f"author to lift the hold on #{number}"
            if reason.startswith("blocked by"):
                return f"author to clear the blockers on #{number}"
            return f"author to address the review feedback on #{number}"
        if turn == "reviewer":
            verb = "re-review" if reason == "re-review after push" else "review"
            return f"reviewer to {verb} #{number}"
        if turn == "approver":
            return f"approver to approve #{number}"
        return f"author to get #{number} merged"
    if any(pr.get("state") == "merged" for pr in fact_sheet.get("impl_prs", [])):
        return "owner to confirm the remaining work for this release"
    if any(pr.get("state") == "merged" for pr in fact_sheet.get("proposal_prs", [])):
        return "author to start the implementation"
    return "owner to confirm the plan for this release"
