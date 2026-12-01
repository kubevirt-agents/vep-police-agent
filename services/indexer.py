"""Indexing service to pre-fetch key information for VEP discovery.

This module provides functions to index critical information before LLM processing,
ensuring the LLM has a complete picture of what exists rather than having to discover it.
"""

import json
import os
import re
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from services.attribution import (
    extract_tracking_candidates,
    extract_tracking_issue,
    parse_enumerated_impl_prs,
    resolve_index_ownership,
)
from services.graphql_client import (
    ENHANCEMENTS_REPO,
    fetch_merge_base_commit,
    fetch_pr_conversation,
    fetch_repository_issues,
    fetch_repository_pull_requests,
    search_pull_requests,
)
from services.mcp_factory import get_mcp_tools_by_name
from services.utils import log

# Cache file path (relative to project root)
CACHE_FILE = Path(__file__).parent.parent / "cache" / "index_cache.json"

# A cache missing any of these keys makes create_indexed_context silently
# re-index from live GitHub, so callers that must stay offline (frozen replay)
# reject it upfront.
INDEX_CACHE_REQUIRED_KEYS = (
    "release_info", "enhancements_readme", "issues_index", "prs_index", "vep_files_index",
)

# Bot logins excluded from human-activity staleness / last-comment attribution
# when grounding reviewer sentiment (see derive_pr_conversation_signals).
# kubevirt-commenter-bot is the lifecycle bot that applies lifecycle/stale and
# lifecycle/rotten labels - counting its comments as human activity makes a
# rotten PR look freshly active. kubevirt-prow is the CI bot. coderabbitai is
# the review-automation app: GraphQL reports its login without the [bot]
# suffix the generic check relies on.
BOT_LOGINS = {"kubevirt-bot", "k8s-ci-robot", "kubevirt-prow", "kubevirt-commenter-bot",
              "coderabbitai"}

# The kubevirt PR search runs each phrase over six-month creation windows.
# GitHub's search index serves at most 1000 results per query and the two
# broad phrases match ~1600-1900 PRs, so an unwindowed query silently
# truncates (and warned about the cap every cycle). At the observed ~70
# matching PRs per month a window holds ~430 results. The floor predates the
# enhancements repository, whose issues older PRs cannot reference.
SEARCH_WINDOW_DAYS = 183
SEARCH_WINDOW_FLOOR = date(2024, 7, 1)


def _record_incomplete(completeness: list[str] | None, message: str) -> None:
    """Log an INDEX_INCOMPLETE warning and collect it for the cycle alert."""
    log(f"INDEX_INCOMPLETE: {message}", node="indexer", level="WARNING")
    if completeness is not None:
        completeness.append(message)


def _kubevirt_pr_search_queries(now: datetime | None = None) -> list[str]:
    """Build the kubevirt PR search queries, windowed to stay under the cap.

    Windows tile the range from today back to SEARCH_WINDOW_FLOOR, so
    together they cover every PR that can reference an enhancements tracking
    issue. The date range form is inclusive on both ends, so adjacent
    windows share one boundary day - the caller dedups by PR number. (Two
    separate created: qualifiers in one query do not intersect: GitHub's
    search keeps only the last one.) A window that still exceeds the cap is
    reported by the caller as an incomplete fetch rather than silently
    truncated.
    """
    now = now or datetime.now(UTC)
    phrases = ('"kubevirt/enhancements/issues"', '"Tracking issue:"', '"VEP Tracker:"')
    queries = []
    window_end = now.date()
    while window_end > SEARCH_WINDOW_FLOOR:
        window_start = max(window_end - timedelta(days=SEARCH_WINDOW_DAYS), SEARCH_WINDOW_FLOOR)
        for phrase in phrases:
            queries.append(
                f"repo:kubevirt/kubevirt is:pr {phrase} "
                f"created:{window_start.isoformat()}..{window_end.isoformat()}"
            )
        window_end = window_start
    return queries


def is_bot_login(login: str | None) -> bool:
    """Return True if login is a known bot account (exact match or bot suffixes)."""
    if not login:
        return False
    return login in BOT_LOGINS or login.endswith(("[bot]", "-bot"))


def is_blocking_label(label: str) -> bool:
    """Return True if a PR label blocks merging or marks dormancy.

    Covers Prow hold labels, a failing DCO, rebase rot and the lifecycle
    labels (stale marks 45+ days of dormancy, rotten 90+). A blocking fact
    only - a lifecycle label is a consequence of silence, not whose turn it
    is. Shared by the index-time PR-state derivation and the analysis-side
    impl-PR guard so the two can never disagree on what "blocked" means.
    """
    return (
        label.startswith(("do-not-merge/", "lifecycle/"))
        or label in ("needs-rebase", "dco-signoff: no")
    )


def _is_slash_only(text: str | None) -> bool:
    """Return True if a comment/review body is nothing but slash commands.

    Prow commands (/lgtm, /hold, /cc, /remove-lifecycle ...) are automation
    input, not discussion: counting them as human activity hides dormancy
    behind a month-old /remove-lifecycle. A body with any prose line is a
    real comment, even when it also carries commands.
    """
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return bool(lines) and all(line.startswith("/") for line in lines)


def _commands_hold(text: str | None) -> bool:
    """Return True if a comment/review body issues the /hold command.

    Prow parses /hold as the first token of a line, with or without trailing
    prose or arguments. "/hold clear" releases the hold instead of placing
    it, so it does not count.
    """
    for line in (text or "").splitlines():
        stripped = line.strip()
        if (stripped == "/hold" or stripped.startswith("/hold ")) and (
                not stripped.startswith("/hold clear")):
            return True
    return False


def _parse_iso_datetime(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp (GitHub GraphQL 'Z' suffix) into an aware datetime."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except (ValueError, TypeError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


# Review states that carry a verdict. COMMENTED reviews never overwrite a
# reviewer's standing verdict, PENDING ones are not submitted yet, and a
# DISMISSED review no longer stands.
_VERDICT_STATES = ("APPROVED", "CHANGES_REQUESTED", "DISMISSED")

# Labels whose presence makes a PR the author's to fix (the author must
# re-sign or rebase). Lifecycle labels are deliberately absent: the bot
# applies them as a consequence of silence, so crediting them to the author
# inverts whose-turn on exactly the long-waiting PRs. Holds are attributed
# separately.
_AUTHOR_BLOCKERS = ("needs-rebase", "dco-signoff: no")

# How close a human comment/review must precede a bot-applied label event to
# be credited as the command that caused it (prow applies labels in seconds).
_LABEL_COMMAND_WINDOW = timedelta(minutes=5)


def _label_events(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """LabeledEvent nodes from the conversation timeline, oldest first."""
    nodes = ((payload.get("timelineItems") or {}).get("nodes")) or []
    events = []
    for node in nodes:
        if not node or node.get("__typename") != "LabeledEvent":
            continue
        label = (node.get("label") or {}).get("name")
        created_at = _parse_iso_datetime(node.get("createdAt"))
        if label and created_at:
            events.append({
                "label": label,
                "actor": (node.get("actor") or {}).get("login"),
                "at": created_at,
            })
    events.sort(key=lambda event: event["at"])
    return events


def _latest_label_event(events: list[dict[str, Any]], label: str) -> dict[str, Any] | None:
    """The most recent LabeledEvent for a label (a removed-and-re-added label
    counts from its re-addition)."""
    for event in reversed(events):
        if event["label"] == label:
            return event
    return None


def _hold_placed_by_author(
    hold_labels: list[str],
    events: list[dict[str, Any]],
    command_events: list[tuple[datetime, str]],
    author: str | None,
) -> bool:
    """Return True when a present hold label was placed by the PR author.

    Prow applies hold labels on behalf of /hold commands, so the LabeledEvent
    actor is the bot. The human behind the command is found in the closest
    preceding command event: a comment that issues /hold (a bare command
    counts - the command itself is the signal, unlike for activity measures),
    or any review submission (the command can sit in an inline review comment
    the payload does not carry as text). Restricting comment candidates to
    actual /hold commands keeps unrelated slash commands (a /test next to a
    bot policy hold) from being credited. A label event with a human actor
    (added through the UI) is attributed directly.
    """
    if not author:
        return False
    for label in hold_labels:
        event = _latest_label_event(events, label)
        if event is None:
            continue
        placer = event["actor"]
        if is_bot_login(placer):
            placer = None
            for at, login in reversed(command_events):
                if event["at"] - _LABEL_COMMAND_WINDOW <= at <= event["at"]:
                    placer = login
                    break
        if placer == author:
            return True
    return False


def _ready_for_review_at(payload: dict[str, Any]) -> datetime | None:
    """The latest ReadyForReviewEvent timestamp (a draft marked ready).

    Fetched as its own aliased timelineItems connection (last: 1) so a busy
    label-event timeline can never crowd the event out.
    """
    nodes = ((payload.get("readyForReview") or {}).get("nodes")) or []
    for node in nodes:
        created_at = _parse_iso_datetime(node.get("createdAt"))
        if created_at:
            return created_at
    return None


def _push_times(payload: dict[str, Any]) -> list[datetime]:
    """Author push timestamps (force pushes and added commits), oldest first.

    Fetched as its own aliased timelineItems connection so label events
    cannot crowd the pushes out of the window.
    """
    nodes = ((payload.get("pushes") or {}).get("nodes")) or []
    times = []
    for node in nodes:
        # HeadRefForcePushedEvent carries createdAt; for PullRequestCommit
        # the push time matters (a commit authored before an engagement can
        # be pushed after it), so pushedDate is preferred with
        # committedDate as fallback, exactly like last_commit_date.
        at = _parse_iso_datetime(node.get("createdAt"))
        if at is None:
            commit = node.get("commit") or {}
            at = (_parse_iso_datetime(commit.get("pushedDate"))
                  or _parse_iso_datetime(commit.get("committedDate")))
        if at:
            times.append(at)
    return sorted(times)


def _reviewer_turn_start(
    human_events: list[tuple[datetime, str]],
    push_times: list[datetime],
    ready_at: datetime | None,
    author: str | None,
) -> datetime | None:
    """When the reviewers' turn started (awaiting review / re-review waits).

    A maintainer's engagement (review or comment) hands the turn to the
    author, the author answers with a push, and that first push starts the
    reviewers' turn; a later rebase does not restart the clock unless a
    maintainer engaged after the answering push (then the next push starts
    it). With no maintainer engagement ever, the turn counts from
    ready-for-review. When the author has not pushed since the engagement,
    None is returned so the caller's last-commit start applies. Bots and
    slash-only command bodies are already excluded from human_events.
    """
    engaged_at = max(
        (at for at, login in human_events if login != author), default=None)
    if engaged_at is None:
        return ready_at
    for at in push_times:
        if at > engaged_at:
            return at
    return None


def _waiting_state(
    is_draft: bool,
    labels: list[str],
    blocking_labels: list[str],
    has_lgtm: bool,
    has_approved: bool,
    unaddressed_cr: datetime | None,
    standing_cr: datetime | None,
    last_commit: datetime | None,
    hold_labels: list[str],
    own_hold: bool,
    label_events: list[dict[str, Any]],
    reviewer_start: datetime | None = None,
) -> tuple[str | None, str | None, datetime | None]:
    """Whose turn a PR is on, why, and when that turn started.

    Precedence: author-side states first (draft, own hold, author-side
    blocking labels, an unaddressed change request), then the label-based
    merge-ready state - a PR carrying both lgtm and approved has no computed
    turn, because Prow merges on labels: a stale undismissed change request
    no longer represents owed re-review (a hold label stays a blocking
    fact) - then reviewer-side ones (a push after a standing change request
    needs that reviewer's re-review, a lgtm without approve is the
    approver's), then the general awaiting-review default. The two
    re-review/awaiting waits start at reviewer_start when given (see
    _reviewer_turn_start: the first push after the latest maintainer
    engagement, or ready-for-review when nobody ever engaged), else at the
    last commit. The lgtm-missing wait keeps the last-commit/approve start -
    a push drops the lgtm, so the last push is the right clock there.
    approved without lgtm is the reviewers' turn: Prow needs both labels to
    merge, and a push usually dropped the lgtm while the approve persisted.
    Roles only - names never enter this.
    """
    if is_draft or "do-not-merge/work-in-progress" in labels:
        return "author", "draft" if is_draft else "work in progress", last_commit
    if own_hold:
        hold_dates = [_latest_label_event(label_events, l)["at"] for l in hold_labels
                      if _latest_label_event(label_events, l)]
        return "author", "own hold", min(hold_dates) if hold_dates else last_commit
    author_blockers = [l for l in blocking_labels if l in _AUTHOR_BLOCKERS]
    if author_blockers:
        dates = [_latest_label_event(label_events, l)["at"] for l in author_blockers
                 if _latest_label_event(label_events, l)]
        return ("author", "blocked by " + ", ".join(author_blockers),
                min(dates) if dates else last_commit)
    if unaddressed_cr is not None:
        return "author", "unaddressed change request", unaddressed_cr
    if has_approved and has_lgtm:
        return None, "approved", None
    if standing_cr is not None:
        return "reviewers", "re-review after push", reviewer_start or last_commit
    if has_lgtm:
        lgtm_event = _latest_label_event(label_events, "lgtm")
        return "approver", "lgtm without approve", (lgtm_event or {}).get("at") or last_commit
    if has_approved:
        approved_event = _latest_label_event(label_events, "approved")
        # The lgtm wait began when the current code landed (a push drops the
        # lgtm) or when the approve arrived, whichever is later.
        starts = [d for d in ((approved_event or {}).get("at"), last_commit) if d]
        return "reviewers", "lgtm missing", max(starts) if starts else None
    return "reviewers", "awaiting review", reviewer_start or last_commit


def derive_pr_conversation_signals(payload: dict[str, Any], now: datetime) -> dict[str, Any]:
    """Pure derivation of per-PR state signals from a PR conversation payload.

    No I/O - this is the testable core of the conversation grounding. Takes the
    raw `pullRequest` GraphQL payload (see graphql_client.fetch_pr_conversation)
    and `now` (injected for testability) and derives:

    - Each reviewer's latest non-COMMENTED review. A CHANGES_REQUESTED stands
      until that reviewer approves or the review is dismissed (state DISMISSED)
      - later COMMENTED reviews by the same reviewer do not clear it.
    - changes_requested_unaddressed: a standing change request with no newer
      commit push (the author has not reacted yet).
    - Draft state, labels, blocking labels, lgtm/approved label presence, and
      when the approved-vep label was last applied (timeline label event).
    - waiting_on (author | reviewers | approver | None), waiting_reason and
      waiting_days (see _waiting_state): whose turn it is and since when -
      the awaiting-review/re-review waits count from the first author push
      after the latest maintainer engagement (a later rebase restarts
      nothing), or from ready-for-review when no maintainer ever engaged.
    - Human activity: last comment/review author + date and days since, with
      bots and slash-command-only bodies excluded; days since the author's
      own last action (push or human comment/review); recent human comments
      with (truncated) bodies. The PR author's own login, so consumers can
      tell the author's events from maintainer engagement.

    Args:
        payload: Raw `pullRequest` payload dict (possibly empty/partial).
        now: Current time, injected so callers can test with fixed clocks.

    Returns:
        Dict of PR-state facts (see above). Empty/missing input yields safe
        defaults, so cached conversations from older shapes stay loadable.
    """
    payload = payload or {}

    author = (payload.get("author") or {}).get("login")
    labels = sorted({
        node.get("name")
        for node in ((payload.get("labels") or {}).get("nodes")) or []
        if isinstance(node, dict) and node.get("name")
    })
    is_draft = bool(payload.get("isDraft"))
    blocking_labels = [l for l in labels if is_blocking_label(l)]
    has_lgtm = "lgtm" in labels
    has_approved = "approved" in labels

    # Per-reviewer verdicts: walk all reviews in order, keep the newest
    # verdict per reviewer (comment-only reviews never overwrite one).
    review_nodes = ((payload.get("reviews") or {}).get("nodes")) or []
    verdicts: dict[str, dict[str, Any]] = {}
    reviewers: set[str] = set()
    for node in review_nodes:
        if not node:
            continue
        login = (node.get("author") or {}).get("login")
        state = node.get("state")
        if not login or not state:
            continue
        if state != "PENDING":
            reviewers.add(login)
        if state in _VERDICT_STATES:
            verdicts[login] = {
                "author": login,
                "state": state,
                "submitted_at": node.get("submittedAt"),
            }
    reviews = list(verdicts.values())

    approved_count = sum(1 for r in reviews if r["state"] == "APPROVED")
    changes_requested_count = sum(1 for r in reviews if r["state"] == "CHANGES_REQUESTED")
    review_count = len(reviewers)

    # Most recent commit push (or commit date if push date is unavailable) —
    # used to decide whether a changes-requested review has been addressed.
    commits = payload.get("commits") or {}
    commit_nodes = commits.get("nodes") or []
    last_commit_date = None
    if commit_nodes:
        commit = (commit_nodes[-1] or {}).get("commit") or {}
        last_commit_date = (
            _parse_iso_datetime(commit.get("pushedDate"))
            or _parse_iso_datetime(commit.get("committedDate"))
        )
    commit_count = commits.get("totalCount") if isinstance(commits, dict) else None

    # A standing change request is unaddressed while no push has followed it.
    standing_crs = [r for r in reviews if r["state"] == "CHANGES_REQUESTED"]
    unaddressed_crs = []
    for r in standing_crs:
        submitted_at = _parse_iso_datetime(r["submitted_at"])
        if submitted_at is None:
            # No timestamp to compare against — treat conservatively as unaddressed.
            unaddressed_crs.append(r)
            continue
        if last_commit_date is None or last_commit_date <= submitted_at:
            unaddressed_crs.append(r)
    unaddressed_by = sorted({r["author"] for r in unaddressed_crs})
    changes_requested_unaddressed = bool(unaddressed_crs)

    # Human activity: comments and review submissions, bots and slash-only
    # command bodies excluded. An empty-body COMMENTED review still counts -
    # it may carry inline comments the payload does not include.
    human_events: list[tuple[datetime, str]] = []
    human_comments: list[tuple[datetime, str, str]] = []
    # Hold-command attribution pool: /hold-issuing comments (bare commands
    # included - the command itself is the signal) plus every review
    # submission (the command may sit in an inline review comment).
    command_events: list[tuple[datetime, str]] = []

    comment_nodes = ((payload.get("comments") or {}).get("nodes")) or []
    for node in comment_nodes:
        if not node:
            continue
        login = (node.get("author") or {}).get("login")
        created_at = _parse_iso_datetime(node.get("createdAt"))
        if created_at is None or is_bot_login(login):
            continue
        body = node.get("body") or ""
        if _commands_hold(body):
            command_events.append((created_at, login))
        if _is_slash_only(body):
            continue
        human_events.append((created_at, login))
        human_comments.append((created_at, login, body))

    for node in review_nodes:
        if not node:
            continue
        login = (node.get("author") or {}).get("login")
        submitted_at = _parse_iso_datetime(node.get("submittedAt"))
        if submitted_at is None or is_bot_login(login):
            continue
        command_events.append((submitted_at, login))
        if node.get("state") == "COMMENTED" and _is_slash_only(node.get("body")):
            continue
        human_events.append((submitted_at, login))

    human_events.sort(key=lambda event: event[0])
    human_comments.sort(key=lambda event: event[0])
    command_events.sort(key=lambda event: event[0])

    last_comment_author = None
    last_comment_date = None
    days_since_last_human_activity = None
    if human_events:
        most_recent_date, most_recent_author = human_events[-1]
        last_comment_author = most_recent_author
        last_comment_date = most_recent_date.isoformat()
        days_since_last_human_activity = max(0, (now - most_recent_date).days)

    # The author's own last action: a push or a human comment/review.
    author_events = [at for at, login in human_events if login == author]
    if author and last_commit_date is not None:
        author_events.append(last_commit_date)
    days_since_author_activity = (
        max(0, (now - max(author_events)).days) if author_events else None
    )

    # Whose turn it is. An empty payload (failed fetch) carries no evidence,
    # so no turn is claimed from it.
    label_events = _label_events(payload)
    has_evidence = bool(review_nodes or labels or is_draft or last_commit_date)
    if has_evidence:
        hold_labels = [l for l in labels if l.startswith("do-not-merge/")]
        own_hold = _hold_placed_by_author(hold_labels, label_events, command_events, author)
        unaddressed_cr_dates = [_parse_iso_datetime(r["submitted_at"]) for r in unaddressed_crs]
        unaddressed_cr = min([d for d in unaddressed_cr_dates if d], default=None)
        standing_cr_dates = [_parse_iso_datetime(r["submitted_at"]) for r in standing_crs]
        standing_cr = min([d for d in standing_cr_dates if d], default=None)

        # When the reviewers' turn started: the first author push after the
        # latest maintainer engagement (a later rebase re-asks nothing), or
        # ready-for-review when no maintainer ever engaged (see
        # _reviewer_turn_start).
        reviewer_start = _reviewer_turn_start(
            human_events, _push_times(payload),
            _ready_for_review_at(payload) or _parse_iso_datetime(payload.get("createdAt")),
            author,
        )

        waiting_on, waiting_reason, turn_start = _waiting_state(
            is_draft, labels, blocking_labels, has_lgtm, has_approved,
            unaddressed_cr, standing_cr, last_commit_date, hold_labels, own_hold,
            label_events, reviewer_start,
        )
        waiting_days = max(0, (now - turn_start).days) if turn_start else None
    else:
        waiting_on, waiting_reason, waiting_days = None, None, None

    # When the approved-vep label was (last) applied - the freeze merge
    # eligibility starts at that event, and prow may re-apply it after a
    # removal. Only meaningful while the label is on: a removal without a
    # later re-add leaves the event stale, so the current labels gate it.
    approved_vep_event = (
        _latest_label_event(label_events, "approved-vep")
        if "approved-vep" in labels else None
    )
    approved_vep_labeled_at = (
        approved_vep_event["at"].isoformat() if approved_vep_event else None)

    recent_comments = [
        {"author": login, "created_at": at.isoformat(), "body": body[:200]}
        for at, login, body in human_comments[-5:]
    ]

    return {
        "author": author,
        "reviews": reviews,
        "approved_count": approved_count,
        "changes_requested_count": changes_requested_count,
        "review_count": review_count,
        "changes_requested_unaddressed": changes_requested_unaddressed,
        "unaddressed_by": unaddressed_by,
        "last_comment_author": last_comment_author,
        "last_comment_date": last_comment_date,
        "days_since_last_human_activity": days_since_last_human_activity,
        "last_commit_pushed_at": last_commit_date.isoformat() if last_commit_date else None,
        "is_draft": is_draft,
        "labels": labels,
        "blocking_labels": blocking_labels,
        "has_lgtm": has_lgtm,
        "has_approved": has_approved,
        "approved_vep_labeled_at": approved_vep_labeled_at,
        "commit_count": commit_count,
        "waiting_on": waiting_on,
        "waiting_reason": waiting_reason,
        "waiting_days": waiting_days,
        "days_since_author_activity": days_since_author_activity,
        "recent_comments": recent_comments,
    }


def _ground_pr_conversation(pr_data: dict[str, Any], owner: str, repo: str) -> None:
    """Fetch one PR's conversation and derive its state signals in place.

    Sets "conversation" ({} on fetch failure, so the attempt is recorded and
    not retried by a later pass) and back-fills "review_count" for
    back-compat (consumed by check_phase_risks). Shared by the per-listing
    enrichment pass and the post-assembly pass for late-attributed PRs.
    """
    pr_number = pr_data.get("number")
    try:
        time.sleep(API_DELAY)
        payload = _call_with_retry(
            fetch_pr_conversation,
            owner=owner,
            repo=repo,
            number=pr_number,
        )
        conversation = derive_pr_conversation_signals(payload or {}, datetime.now(UTC))
    except Exception as e:
        log(f"Error fetching conversation for PR #{pr_number}: {e}", node="indexer", level="DEBUG")
        conversation = {}
    pr_data["conversation"] = conversation
    if conversation:
        pr_data["review_count"] = conversation.get("review_count", pr_data.get("review_count"))


def _enrich_prs_with_conversation_signals(prs: list[dict[str, Any]], owner: str, repo: str) -> None:
    """Ground per-PR state for candidate PRs (open + VEP-linked) in-place.

    Shared by index_kubevirt_prs (implementation PRs) and index_enhancements_prs
    (proposal/design PRs) — attention during the design phase depends on the
    same grounded conversation signals as implementation review. Fetches
    reviews, comments, label events, draft state and labels via GraphQL and
    derives structured signals (see derive_pr_conversation_signals) instead of
    relying on review counts alone. PRs that only become attributable later
    (after this pass runs) are covered by _enrich_attributed_prs.
    """
    candidate_prs = [
        p for p in prs
        if p.get("state") == "open" and p.get("vep_issue_number")
    ]
    log(f"Enriching conversation signals for {len(candidate_prs)} candidate PR(s) in {owner}/{repo}", node="indexer")
    for pr_data in candidate_prs:
        if not pr_data.get("number"):
            continue
        _ground_pr_conversation(pr_data, owner, repo)


def _enrich_attributed_prs(
    prs_index: list[dict[str, Any]],
    enhancements_prs: list[dict[str, Any]],
    board_veps: dict[int, dict[str, Any]],
    issues_index: list[dict[str, Any]],
) -> None:
    """Ground every open PR the finished index attributes to a VEP.

    The per-listing enrichment passes run before the kubevirt search merge
    adds PRs (and backfills their VEP references) and before reciprocity can
    attribute a PR that carries no self-reference - those PRs would end up on
    a VEP with no conversation and therefore no turn facts. Resolves
    ownership over the assembled index with the shared assembly
    (resolve_index_ownership, the same one fetch_veps uses) and grounds each
    still-open attributed PR that has no "conversation" yet, never
    re-fetching one an earlier pass already attempted (a failed fetch
    records {} and the PR keeps no turn facts for the cycle).
    """
    ownership, proposal_ownership = resolve_index_ownership(
        board_veps, issues_index, prs_index, enhancements_prs,
    )

    def _late(prs: list[dict[str, Any]], resolved: dict[int, tuple[int | None, bool]]) -> list[dict[str, Any]]:
        return [
            pr for pr in prs
            if isinstance(pr, dict) and pr.get("state") == "open"
            and resolved.get(pr.get("number"), (None, False))[0] is not None
            and "conversation" not in pr
        ]

    late_impl = _late(prs_index, ownership)
    late_proposal = _late(enhancements_prs, proposal_ownership)
    log(f"Enriching conversation signals for {len(late_impl) + len(late_proposal)} "
        f"PR(s) attributed after index assembly", node="indexer")
    for pr_data in late_impl:
        _ground_pr_conversation(pr_data, "kubevirt", "kubevirt")
    for pr_data in late_proposal:
        _ground_pr_conversation(pr_data, "kubevirt", "enhancements")


def _get_api_delay() -> float:
    """Get appropriate API delay based on authentication status.

    With GITHUB_TOKEN: 5000 requests/hour limit -> 0.1s delay is safe
    Without token: 60 requests/hour limit -> 2.0s delay needed

    Returns:
        Delay in seconds between API calls
    """
    github_token = os.environ.get("GITHUB_TOKEN")
    if github_token:
        return 0.1  # 100ms delay with token (safe for 5000/hour)
    else:
        return 2.0  # 2s delay without token (conservative for 60/hour)


# Dynamic API delay based on authentication
API_DELAY = _get_api_delay()


def _call_with_retry(tool_func, max_retries=3, delay=5, **kwargs):
    """Call a tool function with retry logic for rate limit errors.

    Args:
        tool_func: The tool function to call
        max_retries: Maximum number of retries
        delay: Initial delay in seconds (doubles on each retry)
        **kwargs: Arguments to pass to tool_func

    Returns:
        Result from tool_func, or None if all retries fail
    """
    for attempt in range(max_retries):
        try:
            result = tool_func(**kwargs)
            return result
        except Exception as e:
            error_str = str(e).lower()
            # Check if it's a rate limit error
            if "rate limit" in error_str or "rate_limit" in error_str:
                if attempt < max_retries - 1:
                    # For IP-based rate limits (60/hour), wait longer
                    # Calculate wait time: if reset is on the hour, wait until next hour
                    wait_time = delay * (2 ** attempt)  # Exponential backoff: 5s, 10s, 20s
                    # For IP-based limits, also add a base delay to get closer to next hour
                    if "62." in str(e) or "79." in str(e) or "ip" in error_str:
                        # IP-based rate limit - wait longer (typically resets on the hour)
                        current_minute = datetime.now(UTC).minute
                        minutes_until_hour = 60 - current_minute
                        if minutes_until_hour < 60 and minutes_until_hour > 0:
                            # Add extra wait to get closer to hour boundary
                            wait_time = max(wait_time, minutes_until_hour * 60 - 30)  # Wait until 30s before next hour
                    
                    log(f"Rate limit hit, waiting {wait_time}s before retry {attempt + 1}/{max_retries}", node="indexer", level="WARNING")
                    time.sleep(wait_time)
                    continue
                else:
                    log(f"Rate limit error after {max_retries} retries. Error: {str(e)[:200]}", node="indexer", level="ERROR")
                    log("Rate limit typically resets on the hour. Consider waiting or ensuring GITHUB_TOKEN is being used.", node="indexer", level="WARNING")
                    return None
            else:
                # Not a rate limit error, re-raise
                raise
    return None


def _coerce_page_to_dict(result):
    """Normalize one list_issues page result into a dict (or None).

    Handles native dicts, JSON strings (possibly double-encoded), and bare
    lists (wrapped as {"issues": [...]}).
    """
    if isinstance(result, dict):
        return result
    if isinstance(result, str):
        try:
            parsed = json.loads(result)
        except (ValueError, TypeError):
            return None
        _d = 0
        while isinstance(parsed, str) and _d < 3:
            try:
                parsed = json.loads(parsed)
            except (ValueError, TypeError):
                return None
            _d += 1
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            return {"issues": parsed}
    if isinstance(result, list):
        return {"issues": result}
    return None


def _call_list_issues(list_issues_tool):
    """Call list_issues with cursor pagination, returning all issue dicts.

    The MCP list_issues tool is GraphQL-backed: each call returns
    {issues:[...], totalCount, pageInfo{hasNextPage, endCursor}} with up to
    perPage (max 100) issues a page. search_issues is unusable here (GitHub's search API
    returns 403 rate-limit errors), so this is the sole reliable source and it
    MUST follow the endCursor - otherwise only the newest ~30 of ~169 issues
    are indexed, silently dropping older VEP tracking issues and the impl PRs
    they enumerate. Returns a flat list of issue dicts. Falls back to the raw
    single-page result if the response is not a readable page (e.g. an error
    string), so the caller's existing error handling still applies.
    """
    all_issues = []
    cursor = None
    seen_cursors = set()
    for _page in range(30):  # safety cap (~30 pages)
        # No state: the server rejects "all" and returns open and closed issues when state is omitted.
        kwargs = {"owner": "kubevirt", "repo": "enhancements", "perPage": 100}
        if cursor:
            kwargs["after"] = cursor
        try:
            result = _call_with_retry(list_issues_tool.func, **kwargs)
        except TypeError:
            try:
                result = _call_with_retry(
                    list_issues_tool.func, repo="kubevirt/enhancements", state="all"
                )
            except TypeError:
                result = _call_with_retry(
                    list_issues_tool.func, owner="kubevirt", repo="enhancements", state="all"
                )
        page_dict = _coerce_page_to_dict(result)
        if page_dict is None:
            if not all_issues:
                return result  # let the caller handle raw / error responses
            break
        page_issues = page_dict.get("issues")
        if not isinstance(page_issues, list):
            page_issues = page_dict.get("items") if isinstance(page_dict.get("items"), list) else []
        all_issues.extend(page_issues)
        page_info = page_dict.get("pageInfo") or {}
        log(
            f"list_issues page {_page + 1}: +{len(page_issues)} "
            f"(total {len(all_issues)}/{page_dict.get('totalCount')}), "
            f"hasNextPage={page_info.get('hasNextPage')}",
            node="indexer",
        )
        if not page_info.get("hasNextPage"):
            break
        cursor = page_info.get("endCursor")
        if not cursor or cursor in seen_cursors:
            break
        seen_cursors.add(cursor)
    return all_issues


def _unwrap_issues_dict(d: dict) -> list | None:
    """Extract a list of issue dicts from an MCP dict / content wrapper.

    ``list_issues`` (the fallback used when ``search_issues`` is unavailable or
    rate-limited) returns the issue array wrapped in a dict rather than as a
    bare list. Without unwrapping, the response used to fall through to a
    truncated ``raw_data`` blob and every issue body was lost. Known shapes:
      - ``{"items": [...]}`` / ``{"issues": [...]}`` / ``{"data": [...]}`` -> the list
      - ``{"content": "<json>"}`` or ``{"content": [{"text": "<json>"}]}`` -> parse, recurse
      - a single issue object ``{"number": ...}`` -> ``[d]``
    Returns the extracted list, or None if nothing issue-like is found.
    """
    for key in ("items", "issues", "data", "results"):
        val = d.get(key)
        if isinstance(val, list):
            return val
    content = d.get("content")
    if isinstance(content, list):
        content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
    if isinstance(content, str) and content.strip():
        try:
            parsed = json.loads(content)
        except (ValueError, TypeError):
            parsed = None
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            return _unwrap_issues_dict(parsed)
    if "number" in d:  # a single issue object
        return [d]
    return None


def _parse_version(version_str: str) -> tuple:
    """Parse version string (e.g., 'v1.11') into tuple for numerical sorting.
    
    Returns:
        Tuple (major, minor) for sorting, e.g., ('v1', 11) for 'v1.11'
    """
    match = re.match(r'v(\d+)\.(\d+)', version_str)
    if match:
        return (int(match.group(1)), int(match.group(2)))
    return (0, 0)


def _sort_versions_numerically(versions: list[str]) -> list[str]:
    """Sort version strings numerically (v1.11 > v1.8, not alphabetically)."""
    return sorted(versions, key=_parse_version, reverse=True)

def _process_schedule_content(schedule_content: Any, version: str, sorted_versions: list[str] | None = None) -> dict[str, Any]:
    """Common processing for schedule content from MCP tool."""
    # MCP GitHub tool returns plain markdown in "content"
    # Extract and unescape for proper table parsing
    markdown_content = ""
    if isinstance(schedule_content, dict):
        markdown_content = schedule_content.get("content", "")
        if not markdown_content:
            # Fallback regex extraction from JSON string (rare case)
            json_str = str(schedule_content)
            content_match = re.search(r'"content"\s*:\s*"([^"]+)"', json_str, re.DOTALL)
            if content_match:
                markdown_content = content_match.group(1)
    else:
        markdown_content = str(schedule_content)

    # Unescape JSON escapes (newlines, pipes, quotes)
    full_content = markdown_content.replace('\\n', '\n').replace('\\|', '|').replace('\\"', '"')

    log(f"Extracted markdown length for {version}: {len(full_content)}", node="indexer")

    content_for_context = full_content[:10000] if len(full_content) > 10000 else full_content

    phase, parsed_deadlines = compute_release_phase({"schedule_content": full_content})

    return {
        "current_release": version,
        "schedule_path": f"releases/{version}/schedule.md",
        "schedule_content": content_for_context,
        "all_versions_found": sorted_versions or [],
        "release_deadlines": parsed_deadlines,
        "release_phase": phase,
    }

# How many newest schedules the release selection reads before giving up.
# The walk normally stops at the first release whose GA has passed (two to
# three directories deep); the cap bounds the read count when GA parsing
# regresses and every schedule looks unparseable.
_SCHEDULE_WALK_LIMIT = 5


def _select_current_version(
    sorted_versions: list[str],
    fetch_schedule: Callable[[str], Any],
    all_versions: list[str] | None = None,
) -> tuple[str | None, dict[str, dict[str, Any]]]:
    """Pick the current release: the lowest version whose GA is still ahead.

    The newest schedule directory can appear while the previous release has
    not GA'd yet (the v1.11 schedule merged one day before the v1.10 GA), so
    newest-wins switches releases early. Walking newest to oldest and
    stopping at the first version whose GA has passed yields the lowest
    version whose GA is ahead - the release that has not shipped. GA day
    counts as shipped, matching the phase clock.

    A version with no readable schedule or no parseable GA is not a
    candidate, but the walk passes it: an older version may still be the
    lowest one ahead, and a newer unreadable one cannot be proven ahead.
    When no GA is known ahead (right after a GA, before the next schedule
    exists), the newest readable schedule wins, as before.

    Returns the selected version (None when nothing is readable) and the
    processed schedule of every version read, keyed by version.
    """
    today = datetime.now(UTC).date()

    processed: dict[str, dict[str, Any]] = {}
    lowest_ahead: str | None = None
    for version in sorted_versions[:_SCHEDULE_WALK_LIMIT]:
        schedule_content = fetch_schedule(version)
        if not schedule_content or len(str(schedule_content)) <= 100:
            continue
        result = _process_schedule_content(schedule_content, version, all_versions)
        processed[version] = result
        ga = (result.get("release_deadlines") or {}).get("ga")
        if not ga:
            continue
        if date.fromisoformat(ga) > today:
            lowest_ahead = version
        else:
            log(f"GA of {version} has passed ({ga}), stopping release search", node="indexer")
            break

    selected = lowest_ahead
    if selected is None and processed:
        selected = next(iter(processed))
        log(f"No release with a GA still ahead, falling back to newest schedule {selected}",
            node="indexer", level="WARNING")
    elif selected is not None:
        log(f"Current release {selected}: lowest version whose GA is still ahead", node="indexer")
    return selected, processed


def _fetch_previous_release_info(
    get_file_tool,
    versions: list[str],
    current_version: str,
    processed_schedules: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Fetch the previous release's schedule facts and branch point.

    The previous release's Code Freeze opens the current cycle on main, but its
    release branch kept accepting code after that: everything on main up to the
    branch point plus pre-GA backports. The branch point is the merge base of
    main and the release branch, fetched via the REST compare endpoint; with
    it, implementation-PR membership can follow git ancestry
    (services.release_membership) instead of the Code Freeze date.

    processed_schedules carries schedules already read by the release
    selection, so a previous release the walk already visited is not fetched
    again.

    Returns {"version", "branch", "code_freeze", "ga", "branch_point",
    "branch_point_pr"} - branch_point/branch_point_pr are None when the branch
    does not exist yet or the comparison fails - or None when the previous
    release's schedule is unavailable.
    """
    # Find the version right after current in the sorted list (sorted newest-first)
    try:
        idx = versions.index(current_version)
    except ValueError:
        return None
    if idx + 1 >= len(versions):
        return None

    prev_version = versions[idx + 1]
    log(f"Fetching previous release ({prev_version}) info", node="indexer")

    try:
        prev_result = (processed_schedules or {}).get(prev_version)
        if prev_result is None:
            schedule_path = f"releases/{prev_version}/schedule.md"
            try:
                schedule_content = get_file_tool.func(
                    owner="kubevirt", repo="sig-release", path=schedule_path
                )
            except TypeError:
                schedule_content = get_file_tool.func(
                    path=f"kubevirt/sig-release/{schedule_path}"
                )

            if not schedule_content or len(str(schedule_content)) <= 100:
                log(f"No valid schedule for {prev_version}", node="indexer", level="WARNING")
                return None

            prev_result = _process_schedule_content(schedule_content, prev_version)
        cf_date = prev_result.get("release_deadlines", {}).get("code_freeze")
        if cf_date:
            log(f"Previous release {prev_version} code freeze: {cf_date}", node="indexer")
        else:
            log(f"Could not parse code freeze from {prev_version} schedule", node="indexer", level="WARNING")

        ver_match = re.match(r"v?(\d+)\.(\d+)", prev_version)
        branch = f"release-{ver_match.group(1)}.{ver_match.group(2)}" if ver_match else None
        info: dict[str, Any] = {
            "version": prev_version,
            "branch": branch,
            "code_freeze": cf_date,
            "ga": prev_result.get("release_deadlines", {}).get("ga"),
            "branch_point": None,
            "branch_point_pr": None,
        }

        if branch:
            try:
                commit = fetch_merge_base_commit("kubevirt", "kubevirt", "main", branch)
                commit_info = (commit or {}).get("commit") or {}
                info["branch_point"] = (commit_info.get("committer") or {}).get("date")
                pr_match = re.search(r"Merge pull request #(\d+)", commit_info.get("message") or "")
                if pr_match:
                    info["branch_point_pr"] = int(pr_match.group(1))
                if info["branch_point"]:
                    log(f"Previous release branch point: {info['branch_point']} "
                        f"(PR #{info['branch_point_pr']})", node="indexer")
                else:
                    log(f"Compare with {branch} returned no merge base commit", node="indexer", level="WARNING")
            except Exception as e:
                # The branch is cut after Code Freeze, so early in a cycle it
                # does not exist yet; membership then falls back to the Code
                # Freeze boundary in services.release_membership.
                log(f"Could not compare main with {branch}: {e}", node="indexer", level="WARNING")

        return info
    except Exception as e:
        log(f"Error fetching previous release schedule: {e}", node="indexer", level="WARNING")
        return None


def index_release_schedule() -> dict[str, Any] | None:
    """Index the current release schedule from kubevirt/sig-release.

    Lists the releases directory, finds all versions, sorts numerically,
    and selects the current release by GA date: the lowest version whose
    GA is still ahead (see _select_current_version).

    Returns:
        Dict with current_release version and release_schedule data, or None if not found
    """
    log("Indexing release schedule from kubevirt/sig-release", node="indexer")
    
    try:
        tools = get_mcp_tools_by_name("github")
        
        # Find tools for directory listing and file reading
        list_dir_tool = None
        get_file_tool = None
        
        # Look for directory listing tool first
        for tool in tools:
            tool_name_lower = tool.name.lower()
            if "list" in tool_name_lower and ("directory" in tool_name_lower or "contents" in tool_name_lower or "dir" in tool_name_lower):
                list_dir_tool = tool
                break
        
        # Also find file reading tool for later
        tool_names_to_try = [
            "get_file_contents",
            "read_file",
            "get_file",
            "read_file_contents",
            "mcp_GitHub_get_file_contents",
        ]
        
        for tool in tools:
            if any(name.lower() in tool.name.lower() for name in tool_names_to_try):
                get_file_tool = tool
                break
        
        if not get_file_tool:
            log(f"Could not find file reading tool. Available tools: {[t.name for t in tools]}", node="indexer", level="WARNING")
            return None
        
        # First, try to list the releases directory
        found_versions = []
        
        if list_dir_tool:
            try:
                log("Using directory listing tool to get releases", node="indexer")
                # Try different parameter formats for directory listing
                try:
                    dir_listing = list_dir_tool.func(
                        owner="kubevirt",
                        repo="sig-release",
                        path="releases"
                    )
                except TypeError:
                    try:
                        dir_listing = list_dir_tool.func(
                            path="kubevirt/sig-release/releases"
                        )
                    except TypeError:
                        dir_listing = list_dir_tool.func(
                            owner="kubevirt",
                            repo="sig-release",
                            path="releases",
                            branch="main"
                        )
                
                # Parse directory listing - could be JSON, string, etc.
                listing_str = str(dir_listing)
                log(f"Directory listing received (type: {type(dir_listing)}, length: {len(listing_str)})", node="indexer")
                log(f"Directory listing content (first 2000 chars): {listing_str[:2000]}", node="indexer", level="DEBUG")
                
                # Try to parse as JSON first (GitHub API often returns JSON)
                listing_data = None
                try:
                    if isinstance(dir_listing, str):
                        listing_data = json.loads(dir_listing)
                    elif isinstance(dir_listing, (list, dict)):
                        listing_data = dir_listing
                    
                    # If it's a list of file/dir objects, extract names
                    if isinstance(listing_data, list):
                        log(f"Parsed as JSON list with {len(listing_data)} items", node="indexer")
                        for item in listing_data:
                            if isinstance(item, dict):
                                # Try various field names that might contain the directory name
                                name = (item.get("name") or item.get("path") or 
                                       item.get("filename") or item.get("file_name") or "")
                                if name:
                                    # Extract version from name (e.g., "v1.8" from "v1.8" or "releases/v1.8")
                                    version_match = re.search(r'v\d+\.\d+', name)
                                    if version_match:
                                        found_versions.append(version_match.group())
                            elif isinstance(item, str):
                                version_match = re.search(r'v\d+\.\d+', item)
                                if version_match:
                                    found_versions.append(version_match.group())
                    elif isinstance(listing_data, dict):
                        # Might be a dict with a "tree" or "items" key
                        for key in ["tree", "items", "contents", "files"]:
                            if key in listing_data and isinstance(listing_data[key], list):
                                for item in listing_data[key]:
                                    if isinstance(item, dict):
                                        name = (item.get("name") or item.get("path") or 
                                               item.get("filename") or "")
                                        if name:
                                            version_match = re.search(r'v\d+\.\d+', name)
                                            if version_match:
                                                found_versions.append(version_match.group())
                except (json.JSONDecodeError, TypeError, AttributeError) as e:
                    log(f"Could not parse as JSON: {e}", node="indexer", level="DEBUG")
                
                # Extract version patterns from string (fallback for non-JSON responses)
                version_pattern = r'v\d+\.\d+'
                string_versions = re.findall(version_pattern, listing_str)
                found_versions.extend(string_versions)
                found_versions = list(set(found_versions))  # Remove duplicates
                
                log(f"Extracted {len(found_versions)} unique versions: {found_versions}", node="indexer")
                
            except Exception as e:
                log(f"Error listing releases directory: {e}", node="indexer", level="DEBUG")
        
        # Fallback: try to get directory as file (some APIs return directory contents)
        if not found_versions:
            try:
                log("Trying to get releases directory as file content", node="indexer")
                releases_dir_content = get_file_tool.func(
                    owner="kubevirt",
                    repo="sig-release",
                    path="releases"
                )
                
                content_str = str(releases_dir_content)
                log(f"Directory content (first 500 chars): {content_str[:500]}", node="indexer", level="DEBUG")
                
                # Extract version patterns
                version_pattern = r'v\d+\.\d+'
                found_versions = list(set(re.findall(version_pattern, content_str)))
                
            except Exception as e:
                log(f"Error reading releases directory as file: {e}", node="indexer", level="DEBUG")
        
        if found_versions:
            # Sort numerically (v1.11 > v1.8)
            sorted_versions = _sort_versions_numerically(found_versions)
            log(f"Found {len(sorted_versions)} release versions: {sorted_versions[:5]}...", node="indexer")
        else:
            log("Could not extract version numbers from releases directory", node="indexer", level="WARNING")
            # Fallback: try common recent versions if directory listing failed
            log("Falling back to trying common recent versions", node="indexer")
            sorted_versions = None

        candidate_versions = sorted_versions or _sort_versions_numerically(
            ["v1.11", "v1.10", "v1.9", "v1.8", "v1.7"]
        )

        def _fetch_schedule(version: str) -> Any:
            schedule_path = f"releases/{version}/schedule.md"
            try:
                try:
                    return get_file_tool.func(
                        owner="kubevirt",
                        repo="sig-release",
                        path=schedule_path
                    )
                except TypeError:
                    try:
                        return get_file_tool.func(
                            path=f"kubevirt/sig-release/{schedule_path}"
                        )
                    except TypeError:
                        return get_file_tool.func(
                            owner="kubevirt",
                            repo="sig-release",
                            path=schedule_path,
                            branch="main"
                        )
            except Exception as e:
                log(f"Error fetching schedule for {version}: {e}", node="indexer", level="DEBUG")
                return None

        selected, processed = _select_current_version(
            candidate_versions, _fetch_schedule, all_versions=sorted_versions
        )
        if selected:
            result = processed[selected]
            # Also fetch the previous release's schedule facts and branch point
            previous_release_info = _fetch_previous_release_info(
                get_file_tool, candidate_versions, selected, processed_schedules=processed
            )
            result["previous_release"] = previous_release_info
            result["previous_release_code_freeze"] = (
                previous_release_info.get("code_freeze") if previous_release_info else None
            )
            return result
                    
    except (OSError, ValueError, TypeError, KeyError) as e:
        log(f"Error in index_release_schedule: {e}", node="indexer", level="WARNING")
    
    log("Could not determine current release schedule", node="indexer", level="WARNING")
    return None


def _filter_by_date(items: list[dict[str, Any]], days: int = 365) -> list[dict[str, Any]]:
    """Filter items to only include those from the last N days.
    
    IMPORTANT: Always includes open items regardless of date, as they may be active VEPs.
    
    Args:
        items: List of items with 'created_at' or 'updated_at' fields, and optionally 'state'
        days: Number of days to look back (default 365)
    
    Returns:
        Filtered list of items (all open items + closed items from last N days)
    """
    cutoff_date = datetime.now(UTC) - timedelta(days=days)
    filtered = []
    
    for item in items:
        # Always include open items (they may be active VEPs without files yet)
        state = item.get("state", "").lower()
        if state == "open":
            filtered.append(item)
            continue
        
        # For closed items, apply date filter
        # Try created_at first, then updated_at
        date_str = item.get("created_at") or item.get("updated_at")
        if not date_str:
            # If no date, include it (better to include than exclude)
            filtered.append(item)
            continue
        
        # Parse date (could be ISO string, timestamp, etc.)
        try:
            if isinstance(date_str, str):
                # Try ISO format
                item_date = datetime.fromisoformat(date_str)
            elif isinstance(date_str, (int, float)):
                # Timestamp
                item_date = datetime.fromtimestamp(date_str, tz=UTC)
            else:
                # Unknown format, include it
                filtered.append(item)
                continue
            
            # Compare dates (handle timezone-aware dates)
            if item_date.replace(tzinfo=None) >= cutoff_date:
                filtered.append(item)
        except (ValueError, TypeError, AttributeError):
            # If parsing fails, include it
            filtered.append(item)
    
    return filtered


def _is_vep_related(title: str, body: str, labels: list[str]) -> bool:
    """Classify an enhancements-repo issue as VEP-related (be inclusive).

    Everything is VEP-related by default. Only obvious bug/typo/CI issues
    drop out, and even they stay when a VEP indicator is present (a VEP or
    enhancement label, a VEP number in the title or body, or a SIG/release
    label).
    """
    body_preview = (body[:500] or "").lower()
    title_lower = (title or "").lower()

    is_vep_related = True
    exclude_patterns = [
        "bug", "bugfix", "typo", "documentation fix", "spelling",
        "ci", "test", "chore", "maintenance", "infrastructure",
        "dependabot", "renovate",
    ]
    if any(pattern in title_lower or pattern in body_preview for pattern in exclude_patterns):
        has_vep_label = any("vep" in str(l).lower() or "enhancement" in str(l).lower() for l in labels)
        has_vep_number = re.search(r'vep-?\s*\d+|VEP\s*#?\s*\d+', title + " " + body_preview, re.IGNORECASE)
        if not (has_vep_label or has_vep_number):
            is_vep_related = False

    vep_label_patterns = ["kind/vep", "vep", "area/enhancement", "enhancement", "sig/", "kind/enhancement", "area/feature"]
    if any(pattern.lower() in str(label).lower() for label in labels for pattern in vep_label_patterns):
        is_vep_related = True

    vep_patterns = [
        r'vep-?\s*\d+',  # vep-123, vep 123, VEP-123
        r'VEP\s*#?\s*\d+',  # VEP #123, VEP 123
        r'enhancement\s*#?\s*\d+',  # Enhancement #123
    ]
    for pattern in vep_patterns:
        if re.search(pattern, title, re.IGNORECASE) or re.search(pattern, body[:1000], re.IGNORECASE):
            is_vep_related = True
            break

    if any("sig/" in str(l).lower() for l in labels):
        is_vep_related = True

    if any("release/" in str(l).lower() or "target/" in str(l).lower() or "milestone" in str(l).lower() for l in labels):
        is_vep_related = True

    return is_vep_related


def _issue_summary_from_graphql(node: dict[str, Any]) -> dict[str, Any] | None:
    """Map a GraphQL issue node to the issue-summary shape the index uses.

    Emits the same keys the MCP listing produces (state lowered, createdAt
    renamed) so downstream consumers of issues_index are untouched.
    """
    if not isinstance(node, dict) or not node.get("number"):
        return None
    labels = [
        l.get("name") for l in (node.get("labels") or {}).get("nodes") or []
        if isinstance(l, dict) and l.get("name")
    ]
    assignees = (node.get("assignees") or {}).get("nodes") or []
    body = node.get("body") or ""
    # A sub-issue may sit under an issue of another repository, whose number
    # means nothing here.
    parent = node.get("parent") or {}
    same_repo_parent = (parent.get("repository") or {}).get("nameWithOwner") == ENHANCEMENTS_REPO
    return {
        "number": node.get("number"),
        "title": node.get("title"),
        "labels": labels,
        "state": (node.get("state") or "").lower(),
        "url": node.get("url"),
        "created_at": node.get("createdAt"),
        "updated_at": node.get("updatedAt"),
        "is_vep_related": _is_vep_related(node.get("title") or "", body, labels),
        "body": body,
        "body_preview": body[:500] if body else "",
        "assignee": assignees[0].get("login") if assignees and isinstance(assignees[0], dict) else None,
        "author": (node.get("author") or {}).get("login"),
        "parent": parent.get("number") if same_repo_parent else None,
    }


def index_enhancements_issues(days_back: int | None = 365, completeness: list[str] | None = None) -> list[dict[str, Any]]:
    """Index issues in kubevirt/enhancements repository.

    The GraphQL listing is the primary source: it pages through every issue
    with labels, author and assignees and reports the repository's own
    totalCount, so a short fetch is recorded instead of silently shrinking
    the index. The MCP search/list path remains as a fallback when GraphQL
    is unavailable, so an outage degrades instead of emptying the index.

    Args:
        days_back: Only include issues from last N days (None = all issues)
        completeness: Optional list collecting INDEX_INCOMPLETE signals

    Returns:
        List of issue summaries (number, title, labels, state) for context
    """
    log(f"Indexing issues from kubevirt/enhancements (days_back={days_back})", node="indexer")

    graphql = fetch_repository_issues("kubevirt", "enhancements")
    if graphql.get("totalCount") is not None:
        issues = [s for s in (_issue_summary_from_graphql(n) for n in graphql["nodes"]) if s]
        total = graphql["totalCount"]
        if len(issues) < total:
            _record_incomplete(
                completeness,
                f"kubevirt/enhancements issues: indexed {len(issues)} of {total}",
            )
        if days_back is not None:
            original_count = len(issues)
            issues = _filter_by_date(issues, days_back)
            log(f"Filtered issues: {original_count} -> {len(issues)} (last {days_back} days)", node="indexer")
        vep_related_count = sum(1 for issue in issues if issue.get("is_vep_related", False))
        log(f"Indexed {len(issues)} issues via GraphQL listing ({vep_related_count} VEP-related)", node="indexer")
        return issues

    log("GraphQL issue listing unavailable, falling back to MCP tools", node="indexer", level="WARNING")

    try:
        tools = get_mcp_tools_by_name("github")
        log(f"Available GitHub tools: {[t.name for t in tools]}", node="indexer", level="DEBUG")
        
        # Find both tools upfront - search_issues preferred, list_issues is fallback
        search_issues_tool = None
        list_issues_tool = None

        for tool in tools:
            name_lower = tool.name.lower()
            if not search_issues_tool and "search_issues" in name_lower:
                search_issues_tool = tool
                log(f"Found search_issues tool: {tool.name}", node="indexer", level="DEBUG")
            if not list_issues_tool and name_lower in ("mcp_github_list_issues", "list_issues", "get_issues"):
                list_issues_tool = tool
                log(f"Found list_issues tool: {tool.name}", node="indexer", level="DEBUG")
        
        if not search_issues_tool and not list_issues_tool:
            log(f"Could not find issues listing tool. Available tools: {[t.name for t in tools]}", node="indexer", level="WARNING")
            return []

        try:
            # Use search_issues if available (more comprehensive)
            if search_issues_tool:
                log("Using search_issues to get all issues from kubevirt/enhancements", node="indexer", level="DEBUG")
                # Build date filter for search query (if days_back specified)
                date_filter = ""
                if days_back is not None:
                    from datetime import datetime, timedelta
                    cutoff_date = datetime.now(UTC) - timedelta(days=days_back)
                    date_str = cutoff_date.strftime("%Y-%m-%d")
                    date_filter = f" updated:>={date_str}"
                
                def fetch_all_pages(query: str, state: str) -> list:
                    """Fetch all pages of search results for a query."""
                    all_items = []
                    page = 1
                    per_page = 100  # GitHub Search API max is 100 per page
                    total_count = None
                    
                    while True:
                        # Try to pass pagination parameters (some MCP tools may not support this)
                        try:
                            result = _call_with_retry(
                                search_issues_tool.func,
                                query=query,
                                perPage=per_page,
                                page=page,
                            )
                        except TypeError:
                            # Tool doesn't support pagination params, try without
                            result = _call_with_retry(
                                search_issues_tool.func,
                                query=query,
                            )
                            # If we already got results, break (no pagination support)
                            if all_items:
                                break
                        
                        # Parse result
                        items = []
                        result_dict = None

                        if isinstance(result, str):
                            try:
                                parsed = json.loads(result)
                                _pd = 0
                                while isinstance(parsed, str) and _pd < 3:
                                    parsed = json.loads(parsed)
                                    _pd += 1
                                if isinstance(parsed, dict):
                                    result_dict = parsed
                                elif isinstance(parsed, list):
                                    items = parsed
                            except (ValueError, TypeError):
                                pass
                        elif isinstance(result, dict):
                            result_dict = result
                        elif isinstance(result, list):
                            items = result
                        
                        if result_dict:
                            # The GitHub MCP server returns search results in a
                            # GraphQL-style {issues:[...], totalCount, pageInfo}
                            # envelope, not the REST {items, total_count} shape.
                            # Accept both, else every search returns 0 items and
                            # issue bodies are lost (breaking PR enumeration).
                            if "items" in result_dict:
                                items = result_dict["items"]
                            elif "issues" in result_dict:
                                items = result_dict["issues"]
                            elif isinstance(result_dict.get("data"), list):
                                items = result_dict["data"]
                            if "total_count" in result_dict:
                                total_count = result_dict["total_count"]
                            elif "totalCount" in result_dict:
                                total_count = result_dict["totalCount"]
                            if result_dict.get("incomplete_results"):
                                log(f"Warning: Search results for {state} issues may be incomplete", node="indexer", level="WARNING")
                        
                        if not items:
                            break
                        
                        all_items.extend(items)
                        
                        # Check if we've got all results. A page shorter than
                        # requested is not the end: the server may serve fewer.
                        if total_count is not None and len(all_items) >= total_count:
                            break

                        page += 1
                        # Safety limit: don't fetch more than 10 pages (1000 items max)
                        if page > 10:
                            log(f"Warning: Reached pagination limit (10 pages) for {state} issues. There may be more results.", node="indexer", level="WARNING")
                            break
                    
                    if total_count is not None and len(all_items) < total_count:
                        log(f"Warning: Expected {total_count} {state} issues but only retrieved {len(all_items)}", node="indexer", level="WARNING")
                    
                    return all_items
                
                # Search for VEP-related issues: use "VEP in:title" to match user's query
                # This is more specific and matches what the user sees on GitHub
                open_query = f"repo:kubevirt/enhancements is:issue is:open VEP in:title{date_filter}"
                closed_query = f"repo:kubevirt/enhancements is:issue is:closed VEP in:title{date_filter}"
                
                # Also search for issues without "VEP" in title but with VEP-related labels
                # This catches VEPs that might not have "VEP" in the title
                open_query_all = f"repo:kubevirt/enhancements is:issue is:open{date_filter}"
                closed_query_all = f"repo:kubevirt/enhancements is:issue is:closed{date_filter}"
                
                log(f"Fetching open issues with query: {open_query}", node="indexer", level="DEBUG")
                open_issues_vep = fetch_all_pages(open_query, "open (VEP in title)")
                
                log(f"Fetching all open issues with query: {open_query_all}", node="indexer", level="DEBUG")
                open_issues_all = fetch_all_pages(open_query_all, "open (all)")
                
                # Merge results, deduplicating by issue number
                open_issues_dict = {}
                for issue in open_issues_vep + open_issues_all:
                    if isinstance(issue, dict):
                        issue_num = issue.get("number")
                        if issue_num:
                            open_issues_dict[issue_num] = issue
                open_issues = list(open_issues_dict.values())
                
                log(f"Fetching closed issues with query: {closed_query}", node="indexer", level="DEBUG")
                closed_issues_vep = fetch_all_pages(closed_query, "closed (VEP in title)")
                
                log(f"Fetching all closed issues with query: {closed_query_all}", node="indexer", level="DEBUG")
                closed_issues_all = fetch_all_pages(closed_query_all, "closed (all)")
                
                # Merge results, deduplicating by issue number
                closed_issues_dict = {}
                for issue in closed_issues_vep + closed_issues_all:
                    if isinstance(issue, dict):
                        issue_num = issue.get("number")
                        if issue_num:
                            closed_issues_dict[issue_num] = issue
                closed_issues = list(closed_issues_dict.values())
                
                # Combine lists
                issues_result = open_issues + closed_issues
                log(f"Retrieved {len(open_issues)} open issues and {len(closed_issues)} closed issues via search_issues (total: {len(issues_result)})", node="indexer")

                # Fallback to list_issues when search returns 0 (e.g., secondary rate limit)
                if not issues_result and list_issues_tool:
                    log("search_issues returned 0 results, falling back to list_issues",
                        node="indexer", level="WARNING")
                    issues_result = _call_list_issues(list_issues_tool)
                    if issues_result:
                        log(f"list_issues fallback returned data (type={type(issues_result).__name__})",
                            node="indexer")
            else:
                # Fallback to list_issues
                log("Using list_issues to get issues from kubevirt/enhancements", node="indexer", level="DEBUG")
                issues_result = _call_list_issues(list_issues_tool)
            
            # Parse result
            # Some MCP servers (the list_issues fallback) wrap the issue array
            # in a dict; unwrap it to a bare list so the list branch below can
            # extract bodies. Previously this fell through to a raw_data blob.
            if isinstance(issues_result, dict):
                unwrapped = _unwrap_issues_dict(issues_result)
                log(
                    f"issues_result is a dict (keys={list(issues_result.keys())}); "
                    f"unwrapped to {len(unwrapped) if unwrapped is not None else 'None'} issues",
                    node="indexer",
                )
                if unwrapped is not None:
                    issues_result = unwrapped
            if isinstance(issues_result, str):
                # Check if it's a rate limit error
                if "rate limit" in issues_result.lower() or "rate_limit" in issues_result.lower():
                    log(f"GitHub API rate limit exceeded. Error: {issues_result[:300]}", node="indexer", level="ERROR")
                    log("Rate limit typically resets on the hour. Please wait and try again, or ensure GITHUB_TOKEN is being used correctly.", node="indexer", level="WARNING")
                    return []
                # Check if it's an error message
                if len(issues_result) < 500 or issues_result.lower().startswith(("error", "failed", "cannot", "unable")):
                    log(f"Received error or suspiciously short response (length: {len(issues_result)}): {issues_result[:500]}", node="indexer", level="WARNING")
                    log(f"Available tools: {[t.name for t in tools]}", node="indexer", level="DEBUG")
                    return []
                log(f"Retrieved issues data as string (length: {len(issues_result)})", node="indexer")
                # Try to parse as JSON
                try:
                    parsed_issues = json.loads(issues_result)
                    # MCP servers may double-encode the payload (a JSON string
                    # whose value is itself JSON) and/or wrap the issue array in
                    # a dict / content envelope. Unwrap nested strings first,
                    # then dicts, logging the resolved shape for visibility so
                    # issue bodies are actually populated (not lost to a blob).
                    _unwrap_depth = 0
                    while isinstance(parsed_issues, str) and _unwrap_depth < 3:
                        try:
                            parsed_issues = json.loads(parsed_issues)
                        except (ValueError, TypeError):
                            break
                        _unwrap_depth += 1
                    log(
                        f"list_issues payload resolved to type={type(parsed_issues).__name__}"
                        + (f" keys={list(parsed_issues.keys())} "
                           f"totalCount={parsed_issues.get('totalCount')} "
                           f"pageInfo={parsed_issues.get('pageInfo')}"
                           if isinstance(parsed_issues, dict) else ""),
                        node="indexer",
                    )
                    if isinstance(parsed_issues, dict):
                        unwrapped = _unwrap_issues_dict(parsed_issues)
                        if unwrapped is not None:
                            parsed_issues = unwrapped
                    if isinstance(parsed_issues, list):
                        # Process as list
                        issues = []
                        for issue in parsed_issues:
                            if isinstance(issue, dict):
                                labels = [l.get("name") if isinstance(l, dict) else l for l in issue.get("labels", [])]
                                title = issue.get("title", "")
                                body = issue.get("body", "") or ""
                                is_vep_related = _is_vep_related(title, body, labels)

                                # Extract assignee and author information
                                assignee = None
                                if issue.get("assignee"):
                                    if isinstance(issue.get("assignee"), dict):
                                        assignee = issue.get("assignee", {}).get("login")
                                    else:
                                        assignee = issue.get("assignee")

                                # Extract author/creator (user who opened the issue)
                                author = None
                                if issue.get("user"):
                                    if isinstance(issue.get("user"), dict):
                                        author = issue.get("user", {}).get("login")
                                    else:
                                        author = issue.get("user")

                                issues.append({
                                    "number": issue.get("number"),
                                    "title": issue.get("title"),
                                    "labels": labels,
                                    "state": issue.get("state"),
                                    "url": issue.get("html_url") or issue.get("url"),
                                    "created_at": issue.get("created_at"),
                                    "updated_at": issue.get("updated_at"),
                                    "is_vep_related": is_vep_related,
                                    "body": body if body else "",  # Store full body for PR URL extraction
                                    "body_preview": body[:500] if body else "",  # Keep preview for debugging
                                    "assignee": assignee,  # Person assigned to the issue (primary owner)
                                    "author": author,  # Person who created/opened the issue (fallback owner)
                                })
                        
                        # Filter by date if requested
                        if days_back is not None:
                            original_count = len(issues)
                            issues = _filter_by_date(issues, days_back)
                            log(f"Filtered issues: {original_count} -> {len(issues)} (last {days_back} days)", node="indexer")
                        
                        # Count VEP-related issues
                        vep_related_count = sum(1 for issue in issues if issue.get("is_vep_related", False))
                        log(f"Parsed {len(issues)} issues from JSON string ({vep_related_count} VEP-related)", node="indexer")
                        return issues
                except json.JSONDecodeError:
                    log("Could not parse issues string as JSON", node="indexer", level="DEBUG")
                    return []
                # Parsed as JSON but not a list (e.g. a dict wrapper we could
                # not turn into issues): drop it rather than emit a fake entry.
                log("Issues JSON string was not a list; returning no issues", node="indexer", level="WARNING")
                return []
            elif isinstance(issues_result, list):
                issues = []
                for issue in issues_result:
                    if isinstance(issue, dict):
                        labels = [l.get("name") if isinstance(l, dict) else l for l in issue.get("labels", [])]
                        title = issue.get("title", "")
                        body = issue.get("body", "") or ""
                        is_vep_related = _is_vep_related(title, body, labels)

                        # Extract assignee and author information
                        assignee = None
                        if issue.get("assignee"):
                            if isinstance(issue.get("assignee"), dict):
                                assignee = issue.get("assignee", {}).get("login")
                            else:
                                assignee = issue.get("assignee")

                        # Extract author/creator (user who opened the issue)
                        author = None
                        if issue.get("user"):
                            if isinstance(issue.get("user"), dict):
                                author = issue.get("user", {}).get("login")
                            else:
                                author = issue.get("user")

                        # Include all issues for now, but mark VEP-related ones
                        issues.append({
                            "number": issue.get("number"),
                            "title": issue.get("title"),
                            "labels": labels,
                            "state": issue.get("state"),
                            "url": issue.get("html_url") or issue.get("url"),
                            "created_at": issue.get("created_at"),
                            "updated_at": issue.get("updated_at"),
                            "is_vep_related": is_vep_related,
                            "body": body if body else "",  # Store full body for PR URL extraction
                            "body_preview": body[:500] if body else "",  # Keep preview for debugging
                            "assignee": assignee,  # Person assigned to the issue (primary owner)
                            "author": author,  # Person who created/opened the issue (fallback owner)
                        })
                
                # Filter by date if requested
                if days_back is not None:
                    original_count = len(issues)
                    issues = _filter_by_date(issues, days_back)
                    log(f"Filtered issues: {original_count} -> {len(issues)} (last {days_back} days)", node="indexer")
                
                # Count VEP-related issues
                vep_related_count = sum(1 for issue in issues if issue.get("is_vep_related", False))
                log(f"Indexed {len(issues)} issues ({vep_related_count} VEP-related)", node="indexer")
                return issues
            else:
                log(
                    f"Unexpected issues_result type: {type(issues_result).__name__}",
                    node="indexer", level="WARNING",
                )
                return []
                
        except Exception as e:
            log(f"Error listing issues: {e}", node="indexer", level="WARNING")
            return []
            
    except Exception as e:
        log(f"Error in index_enhancements_issues: {e}", node="indexer", level="WARNING")
        return []
    
    return []


def _extract_vep_issue_candidates(title: str, body: str, pr_number: Any = None) -> list[int]:
    """Collect every tracker-issue number a PR references, priority-ordered.

    Thin wrapper over services.attribution.extract_tracking_candidates, the
    single unit-tested implementation of PR -> tracking-issue reference
    extraction. Also surfaces a title/body disagreement as a hygiene warning:
    a declaration that conflicts with the title (e.g. a typo'd VEP number in
    the title, or a "VEP tracking issue" line pointing at a kubevirt PR
    number) is worth the release team's attention even when the resolution
    picks the right tracker.
    """
    candidates = extract_tracking_candidates(title, body)
    title_ref = extract_tracking_issue(title, "")
    if title_ref is not None and candidates and title_ref != candidates[0]:
        who = f"PR #{pr_number}: " if pr_number is not None else ""
        log(f"{who}title references tracker #{title_ref} but the body declares "
            f"#{candidates[0]} - hygiene flag", node="indexer", level="WARNING")
    return candidates


def _enh_pr_summary_from_graphql(node: dict[str, Any]) -> dict[str, Any] | None:
    """Map a GraphQL pull request node to the proposal-PR summary shape.

    The GraphQL listing is the only source of the fields the analysis needs
    that the MCP listing lacks: labels, draft state and the changed file
    paths (used for doc-path attribution).
    """
    if not isinstance(node, dict) or not node.get("number"):
        return None
    body = node.get("body") or ""
    title = node.get("title") or ""
    merged = bool(node.get("merged")) or node.get("mergedAt") is not None
    labels = [
        l.get("name") for l in (node.get("labels") or {}).get("nodes") or []
        if isinstance(l, dict) and l.get("name")
    ]
    file_paths = [
        f.get("path") for f in (node.get("files") or {}).get("nodes") or []
        if isinstance(f, dict) and f.get("path")
    ]
    candidates = _extract_vep_issue_candidates(title, body, node.get("number"))
    return {
        "number": node.get("number"),
        "title": title,
        "state": "merged" if merged else (node.get("state") or "").lower(),
        "merged": merged,
        "merged_at": node.get("mergedAt"),
        "body": body,
        "url": node.get("url"),
        "html_url": node.get("url"),
        "created_at": node.get("createdAt"),
        "updated_at": node.get("updatedAt"),
        "author": (node.get("author") or {}).get("login"),
        "vep_issue_number": candidates[0] if candidates else None,
        "vep_issue_candidates": candidates,
        "review_count": None,  # Populated by conversation enrichment for candidates
        "labels": labels,
        "is_draft": bool(node.get("isDraft")),
        "file_paths": file_paths,
    }


def index_enhancements_prs(days_back: int | None = 365, fetch_reviews: bool = True,
                           completeness: list[str] | None = None) -> list[dict[str, Any]]:
    """Index PRs in kubevirt/enhancements repository.

    Indexes proposal PRs that create or modify VEP documents.
    Extracts VEP issue references from PR bodies to link PRs to tracking issues.

    The GraphQL listing is the primary source (labels, draft state and file
    paths included, totalCount reported so a short fetch is recorded). The
    MCP listing remains as a fallback when GraphQL is unavailable.

    Args:
        days_back: Only include PRs from last N days (None = all PRs)
        fetch_reviews: If True, ground reviewer sentiment for open + VEP-linked
            proposal PRs — the primary attention target during the design
            phase — via GraphQL (see _enrich_prs_with_conversation_signals).
        completeness: Optional list collecting INDEX_INCOMPLETE signals

    Returns:
        List of PR summaries with VEP issue references
    """
    log(f"Indexing PRs from kubevirt/enhancements (days_back={days_back}, fetch_reviews={fetch_reviews})", node="indexer")

    graphql = fetch_repository_pull_requests("kubevirt", "enhancements")
    if graphql.get("totalCount") is not None:
        prs = [p for p in (_enh_pr_summary_from_graphql(n) for n in graphql["nodes"]) if p]
        total = graphql["totalCount"]
        if len(prs) < total:
            _record_incomplete(
                completeness,
                f"kubevirt/enhancements PRs: indexed {len(prs)} of {total}",
            )
        if days_back is not None:
            original_count = len(prs)
            prs = _filter_by_date(prs, days_back)
            log(f"Filtered enhancements PRs: {original_count} -> {len(prs)} (last {days_back} days)", node="indexer")
        if fetch_reviews:
            _enrich_prs_with_conversation_signals(prs, owner="kubevirt", repo="enhancements")
        vep_linked = [p for p in prs if p.get("vep_issue_number")]
        log(f"Indexed {len(prs)} PRs from kubevirt/enhancements via GraphQL listing "
            f"({len(vep_linked)} linked to VEP issues)", node="indexer")
        return prs

    log("GraphQL PR listing unavailable, falling back to MCP tools", node="indexer", level="WARNING")

    try:
        tools = get_mcp_tools_by_name("github")

        # Find list_pull_requests tool
        list_prs_tool = None
        tool_names_to_try = [
            "mcp_GitHub_list_pull_requests",
            "list_pull_requests",
            "list_pulls",
            "search_pull_requests",
        ]

        for tool in tools:
            if tool.name in tool_names_to_try:
                list_prs_tool = tool
                break

        if not list_prs_tool:
            for tool in tools:
                tool_name_lower = tool.name.lower()
                if any(name.lower() in tool_name_lower and ("pull" in tool_name_lower or "pr" in tool_name_lower) for name in tool_names_to_try):
                    list_prs_tool = tool
                    break

        if not list_prs_tool:
            log("Could not find PR listing tool for enhancements repo", node="indexer", level="WARNING")
            return []

        try:
            # Fetch all pages of PRs
            import json
            all_pr_items = []
            page = 1
            # Runaway guard only: proposal PRs never age out, so the full list is needed.
            max_pages = 40

            while page <= max_pages:
                log(f"Fetching enhancements PRs page {page}", node="indexer", level="DEBUG")
                try:
                    prs_result = _call_with_retry(
                        list_prs_tool.func,
                        owner="kubevirt",
                        repo="enhancements",
                        state="all",
                        page=page,
                        perPage=100,
                    )
                except TypeError:
                    # Tool may not support page/perPage, try without
                    if page > 1:
                        break
                    try:
                        prs_result = _call_with_retry(
                            list_prs_tool.func,
                            owner="kubevirt",
                            repo="enhancements",
                            state="all",
                        )
                    except TypeError:
                        prs_result = _call_with_retry(
                            list_prs_tool.func,
                            repo="kubevirt/enhancements",
                            state="all",
                        )

                # Parse result
                if isinstance(prs_result, str):
                    try:
                        prs_result = json.loads(prs_result)
                    except json.JSONDecodeError:
                        log("Could not parse PRs result", node="indexer", level="WARNING")
                        break

                if isinstance(prs_result, list):
                    if not prs_result:
                        break  # No more results
                    all_pr_items.extend(prs_result)
                    log(f"  Got {len(prs_result)} PRs on page {page} (total so far: {len(all_pr_items)})", node="indexer", level="DEBUG")
                    page += 1
                else:
                    break

            if page > max_pages:
                log(f"kubevirt/enhancements PR listing stopped at the {max_pages}-page cap with "
                    f"{len(all_pr_items)} PRs, the proposal PR index may be incomplete",
                    node="indexer", level="WARNING")
            log(f"Fetched {len(all_pr_items)} total PRs from kubevirt/enhancements across {page - 1} page(s)", node="indexer")

            # Extract PR data
            prs = []
            if all_pr_items:
                prs_result = all_pr_items
            if not isinstance(prs_result, list):
                # Tool error / unexpected shape: without this the isinstance
                # guard below is skipped, the function falls through without
                # hitting "return prs", and returns None (crashes len() in
                # create_indexed_context).
                log("Enhancements PR listing returned no usable list; treating as empty",
                    node="indexer", level="WARNING")
                prs_result = []
            if isinstance(prs_result, list):
                for pr in prs_result:
                    if not isinstance(pr, dict):
                        continue

                    # Get basic fields
                    pr_number = pr.get("number")
                    title = pr.get("title", "")
                    state = pr.get("state", "")
                    body = pr.get("body", "")
                    url = pr.get("html_url") or pr.get("url", "")
                    created_at = pr.get("created_at")
                    updated_at = pr.get("updated_at")

                    # Extract VEP issue candidates from body and title
                    candidates = _extract_vep_issue_candidates(title, body, pr_number)
                    vep_issue_num = candidates[0] if candidates else None
                    log(f"  Enhancements PR #{pr_number}: title='{title[:60]}', body_len={len(body)}, vep_issue={vep_issue_num}", node="indexer", level="DEBUG")

                    # Get review count (approximation from review_comments count)
                    review_count = pr.get("review_comments", 0)
                    if pr.get("comments"):
                        review_count = max(review_count, pr.get("comments", 0) // 2)

                    is_merged = pr.get("merged", False) or (pr.get("merged_at") is not None)
                    prs.append({
                        "number": pr_number,
                        "title": title,
                        "state": "merged" if is_merged else state,
                        "merged": is_merged,
                        "merged_at": pr.get("merged_at"),
                        "body": body,  # Full body for tracking issue reference extraction
                        "url": url,
                        "html_url": pr.get("html_url", url),
                        "created_at": created_at,
                        "updated_at": updated_at,
                        "vep_issue_number": vep_issue_num,
                        "vep_issue_candidates": candidates,
                        "review_count": review_count,
                        # The REST listing carries labels and draft state too
                        "labels": [l.get("name") if isinstance(l, dict) else l for l in pr.get("labels", [])],
                        "is_draft": bool(pr.get("draft")),
                    })

                # Filter by date if requested
                if days_back is not None:
                    original_count = len(prs)
                    prs = _filter_by_date(prs, days_back)
                    log(f"Filtered enhancements PRs: {original_count} -> {len(prs)} (last {days_back} days)", node="indexer")

                # Ground reviewer sentiment for candidate proposal PRs (open + VEP-linked) —
                # the primary attention target during the design phase. See
                # _enrich_prs_with_conversation_signals for details.
                if fetch_reviews:
                    _enrich_prs_with_conversation_signals(prs, owner="kubevirt", repo="enhancements")

                # Log VEP-linked PRs
                vep_linked = [p for p in prs if p.get("vep_issue_number")]
                no_vep = [p for p in prs if not p.get("vep_issue_number")]
                log(f"Indexed {len(prs)} PRs from kubevirt/enhancements ({len(vep_linked)} linked to VEP issues)", node="indexer")
                for p in vep_linked:
                    log(f"  Enhancements PR #{p['number']} -> VEP issue #{p['vep_issue_number']}", node="indexer", level="DEBUG")
                if no_vep:
                    log(f"  Unlinked enhancements PRs: {[p['number'] for p in no_vep]}", node="indexer", level="DEBUG")
                return prs

        except Exception as e:
            log(f"Error listing enhancements PRs: {e}", node="indexer", level="WARNING")
            return []

    except Exception as e:
        log(f"Error in index_enhancements_prs: {e}", node="indexer", level="WARNING")
        return []


def _search_kubevirt_prs_referencing_veps(completeness: list[str] | None = None) -> list[dict[str, Any]]:
    """Search kubevirt/kubevirt PRs that reference enhancements tracking issues.

    Runs via GraphQL: the search index covers PR bodies, and GraphQL returns
    full PullRequest objects, so merge state is real. The MCP REST search
    results carried no pull_request.merged_at (server 2.2.0), which marked
    every PR found this way as unmerged. Each phrase query is run over
    six-month creation windows (see _kubevirt_pr_search_queries) so no query
    chronically exceeds the search index's 1000-result cap.

    Args:
        completeness: Optional list collecting INDEX_INCOMPLETE signals

    Returns:
        List of PR dicts with vep_issue_number set
    """
    log("Searching kubevirt PRs referencing VEP tracking issues", node="indexer")

    all_prs = []
    seen_numbers = set()

    for search_query in _kubevirt_pr_search_queries():
        result = search_pull_requests(search_query)
        total = result.get("totalCount")
        if total is None:
            _record_incomplete(
                completeness,
                f"kubevirt PR search failed for query {search_query!r}",
            )
            continue

        for item in result["nodes"]:
            if not isinstance(item, dict):
                continue
            pr_num = item.get("number")
            if not pr_num or pr_num in seen_numbers:
                continue

            body = item.get("body") or ""
            title = item.get("title") or ""
            candidates = _extract_vep_issue_candidates(title, body, pr_num)
            vep_issue_num = candidates[0] if candidates else None

            if candidates:
                seen_numbers.add(pr_num)
                merged = bool(item.get("merged")) or item.get("mergedAt") is not None
                all_prs.append({
                    "number": pr_num,
                    "title": title,
                    "state": "merged" if merged else (item.get("state") or "").lower(),
                    "merged": merged,
                    "merged_at": item.get("mergedAt"),
                    "url": item.get("url", ""),
                    "html_url": item.get("url", ""),
                    "created_at": item.get("createdAt"),
                    "updated_at": item.get("updatedAt"),
                    "author": (item.get("author") or {}).get("login"),
                    "body_preview": body[:500] if body else "",
                    "vep_issue_number": vep_issue_num,
                    "vep_issue_candidates": candidates,
                    "labels": [
                        l.get("name") for l in (item.get("labels") or {}).get("nodes") or []
                        if isinstance(l, dict) and l.get("name")
                    ],
                    "is_draft": bool(item.get("isDraft")),
                    "base_ref": item.get("baseRefName"),  # So backport filtering sees search-only PRs
                })

        if len(result["nodes"]) < total:
            _record_incomplete(
                completeness,
                f"kubevirt PR search fetched {len(result['nodes'])} of {total} results "
                f"for query {search_query!r} (search index cap)",
            )

    log(f"Found {len(all_prs)} kubevirt PRs referencing VEP issues via search", node="indexer")
    for pr in sorted(all_prs, key=lambda x: x["number"], reverse=True)[:30]:
        log(f"  Search: kubevirt PR #{pr['number']} -> VEP issue #{pr['vep_issue_number']} (merged={pr['merged']})", node="indexer", level="DEBUG")

    return all_prs


def index_kubevirt_prs(days_back: int | None = 365, fetch_reviews: bool = True,
                       completeness: list[str] | None = None) -> list[dict[str, Any]]:
    """Index PRs in kubevirt/kubevirt repository.

    Args:
        days_back: Only include PRs from last N days (None = all PRs)
        fetch_reviews: If True, ground reviewer sentiment for open + VEP-linked
            candidate PRs by fetching real review/comment/dismissal data via
            GraphQL and deriving structured signals (default: True)
        completeness: Optional list collecting INDEX_INCOMPLETE signals

    Returns:
        List of PR summaries (number, title, state, labels, review_count,
        conversation) for context. `conversation` is only populated for
        candidate PRs (open + vep_issue_number set) when fetch_reviews=True.
    """
    log(f"Indexing PRs from kubevirt/kubevirt (days_back={days_back}, fetch_reviews={fetch_reviews})", node="indexer")

    try:
        tools = get_mcp_tools_by_name("github")

        # Find list_pull_requests tool - try exact matches first
        list_prs_tool = None
        tool_names_to_try = [
            "mcp_GitHub_list_pull_requests",  # Try full name first
            "list_pull_requests",
            "list_pulls",
            "search_pull_requests",
        ]

        # First try exact match
        for tool in tools:
            if tool.name in tool_names_to_try:
                list_prs_tool = tool
                log(f"Found PR tool (exact match): {tool.name}", node="indexer", level="DEBUG")
                break

        # If no exact match, try partial
        if not list_prs_tool:
            for tool in tools:
                tool_name_lower = tool.name.lower()
                if any(name.lower() in tool_name_lower and ("pull" in tool_name_lower or "pr" in tool_name_lower) for name in tool_names_to_try):
                    list_prs_tool = tool
                    log(f"Found PR tool (partial match): {tool.name}", node="indexer", level="DEBUG")
                    break

        if not list_prs_tool:
            log(f"Could not find PR listing tool. Available tools: {[t.name for t in tools]}", node="indexer", level="WARNING")
            _record_incomplete(completeness, "kubevirt/kubevirt PR listing tool not found")
            return []

        try:
            # Fetch all pages of PRs
            all_pr_items = []
            page = 1
            # Recency window, not a completeness cap: the newest ~1200 PRs, then
            # filtered to the lookback below.
            max_pages = 12

            while page <= max_pages:
                log(f"Fetching kubevirt PRs page {page}", node="indexer", level="DEBUG")
                try:
                    prs_result = _call_with_retry(
                        list_prs_tool.func,
                        owner="kubevirt",
                        repo="kubevirt",
                        state="all",
                        page=page,
                        perPage=100,
                    )
                except TypeError:
                    # Tool may not support page/perPage, try without
                    if page > 1:
                        break
                    try:
                        prs_result = _call_with_retry(
                            list_prs_tool.func,
                            owner="kubevirt",
                            repo="kubevirt",
                            state="all",
                        )
                    except TypeError:
                        prs_result = _call_with_retry(
                            list_prs_tool.func,
                            repo="kubevirt/kubevirt",
                            state="all",
                        )

                # Parse JSON string if needed
                if isinstance(prs_result, str):
                    try:
                        prs_result = json.loads(prs_result)
                    except json.JSONDecodeError:
                        log(f"Could not parse kubevirt PRs page {page}", node="indexer", level="WARNING")
                        break

                if isinstance(prs_result, list):
                    if not prs_result:
                        break  # No more results
                    all_pr_items.extend(prs_result)
                    log(f"  Got {len(prs_result)} PRs on page {page} (total so far: {len(all_pr_items)})", node="indexer", level="DEBUG")
                    page += 1
                else:
                    break

            log(f"Fetched {len(all_pr_items)} total PRs from kubevirt/kubevirt across {page - 1} page(s)", node="indexer")
            if not all_pr_items:
                # The repo holds tens of thousands of PRs, so an empty listing
                # is always a fetch failure, not a small repository.
                _record_incomplete(
                    completeness,
                    "kubevirt/kubevirt PR listing returned no PRs",
                )
            prs_result = all_pr_items

            # prs_result is now a list from pagination above
            if isinstance(prs_result, list):
                prs = []
                for pr in prs_result:
                    if isinstance(pr, dict):
                        body = pr.get("body") or ""
                        title = pr.get("title") or ""

                        # Extract VEP issue candidates from PR body
                        candidates = _extract_vep_issue_candidates(title, body, pr.get("number"))
                        vep_issue_num = candidates[0] if candidates else None

                        # Detect merged status: check both "merged" boolean and "merged_at" datetime
                        # GitHub list PRs endpoint returns merged_at but not merged boolean
                        is_merged = pr.get("merged", False) or (pr.get("merged_at") is not None)

                        # Extract base branch (target branch for the PR)
                        base = pr.get("base")
                        base_ref = base.get("ref") if isinstance(base, dict) else None

                        pr_data = {
                            "number": pr.get("number"),
                            "title": title,
                            "labels": [l.get("name") if isinstance(l, dict) else l for l in pr.get("labels", [])],
                            "state": "merged" if is_merged else pr.get("state"),
                            "merged": is_merged,
                            "merged_at": pr.get("merged_at"),
                            "url": pr.get("html_url") or pr.get("url"),
                            "created_at": pr.get("created_at"),
                            "updated_at": pr.get("updated_at"),
                            "body_preview": body[:500] if body else "",  # Truncated for VEP pattern matching
                            "vep_issue_number": vep_issue_num,  # Extracted VEP issue number
                            "vep_issue_candidates": candidates,
                            "review_count": None,  # Will be populated below if fetch_reviews=True
                            "base_ref": base_ref,  # Target branch (e.g. "main", "release-1.8")
                            "is_draft": bool(pr.get("draft")),  # REST listing field
                        }
                        prs.append(pr_data)

                # Filter by date if requested
                if days_back is not None:
                    original_count = len(prs)
                    prs = _filter_by_date(prs, days_back)
                    log(f"Filtered PRs: {original_count} -> {len(prs)} (last {days_back} days)", node="indexer")

                # Ground reviewer sentiment for candidate PRs only (open + VEP-linked)
                # to bound API cost — NOT the full ~1200-PR index. See
                # _enrich_prs_with_conversation_signals for details.
                if fetch_reviews:
                    _enrich_prs_with_conversation_signals(prs, owner="kubevirt", repo="kubevirt")

                # Log VEP-linked PRs
                vep_linked = [p for p in prs if p.get("vep_issue_number")]
                log(f"Indexed {len(prs)} PRs from kubevirt/kubevirt ({len(vep_linked)} linked to VEP issues)", node="indexer")
                if vep_linked:
                    for p in vep_linked[:20]:  # Log first 20
                        log(f"  kubevirt PR #{p['number']} -> VEP issue #{p['vep_issue_number']}", node="indexer", level="DEBUG")
                return prs
            else:
                return [{"raw_data": str(prs_result)[:15000]}]

        except Exception as e:
            log(f"Error listing PRs: {e}", node="indexer", level="WARNING")
            return []

    except Exception as e:
        log(f"Error in index_kubevirt_prs: {e}", node="indexer", level="WARNING")
        return []

    return []


def fetch_pr_metadata_by_number(pr_numbers: list[int], owner: str = "kubevirt", repo: str = "kubevirt") -> dict[int, dict[str, Any]]:
    """Fetch real metadata plus PR-state signals for a small explicit set of PRs.

    Used to backfill metadata for impl PRs that are enumerated in a tracking
    issue but absent from the bulk-indexed prs_index (e.g. beyond the fetch
    window), so cycle-scoping filters can still apply to them. Open widened
    PRs also get the same conversation-derived state (whose turn, blockers,
    draft) as indexed PRs, via the shared GraphQL fetch.

    Args:
        pr_numbers: Explicit list of PR numbers to fetch.
        owner: Repo owner (default "kubevirt").
        repo: Repo name (default "kubevirt").

    Returns:
        Dict mapping pr_number -> {"state": str, "merged_at": str|None,
        "base_ref": str|None} plus "conversation", "labels" and "is_draft"
        for open PRs. PR numbers that fail to fetch are omitted.
    """
    if not pr_numbers:
        return {}

    log(f"Fetching PR metadata for {len(pr_numbers)} widened impl PR(s): {sorted(pr_numbers)}", node="indexer")

    try:
        tools = get_mcp_tools_by_name("github")
    except Exception as e:
        log(f"Error getting MCP tools for PR metadata fetch: {e}", node="indexer", level="WARNING")
        return {}

    get_pr_tool = None
    tool_names_to_try = ["pull_request_read", "mcp_GitHub_pull_request_read", "get_pull_request", "mcp_GitHub_get_pull_request"]
    for tool in tools:
        if tool.name in tool_names_to_try:
            get_pr_tool = tool
            break
    if not get_pr_tool:
        for tool in tools:
            tool_name_lower = tool.name.lower()
            if "pull_request" in tool_name_lower and ("read" in tool_name_lower or "get" in tool_name_lower):
                get_pr_tool = tool
                break

    if not get_pr_tool:
        log(f"Could not find pull_request_read/get_pull_request tool. Available tools: {[t.name for t in tools]}", node="indexer", level="WARNING")
        return {}

    is_consolidated = "pull_request_read" in get_pr_tool.name.lower()

    result: dict[int, dict[str, Any]] = {}
    for pr_num in pr_numbers:
        try:
            kwargs: dict[str, Any] = {"owner": owner, "repo": repo, "pullNumber": pr_num}
            if is_consolidated:
                kwargs["method"] = "get"
            pr_result = _call_with_retry(get_pr_tool.func, **kwargs)

            if isinstance(pr_result, str) and "Error calling tool" in pr_result:
                log(f"Error fetching metadata for widened PR #{pr_num}: {pr_result[:200]}", node="indexer", level="WARNING")
                continue

            if isinstance(pr_result, str):
                pr_result = json.loads(pr_result)
            if isinstance(pr_result, str):
                pr_result = json.loads(pr_result)

            if not isinstance(pr_result, dict):
                log(f"Unexpected get_pull_request result type for PR #{pr_num}: {type(pr_result)}", node="indexer", level="WARNING")
                continue

            is_merged = pr_result.get("merged", False) or (pr_result.get("merged_at") is not None)
            state = "merged" if is_merged else pr_result.get("state", "")
            merged_at = pr_result.get("merged_at")
            base = pr_result.get("base")
            base_ref = pr_result.get("base_ref") or (base.get("ref") if isinstance(base, dict) else None)

            entry = {"state": state, "merged_at": merged_at, "base_ref": base_ref}
            # Same PR-state fields as indexed PRs, for the open ones a cycle
            # might actually judge (merged widened PRs only feed the cycle
            # filter, and drafts cannot be merged).
            if state == "open":
                try:
                    time.sleep(API_DELAY)
                    payload = _call_with_retry(
                        fetch_pr_conversation, owner=owner, repo=repo, number=pr_num,
                    )
                    entry["conversation"] = derive_pr_conversation_signals(
                        payload or {}, datetime.now(UTC))
                    entry["labels"] = entry["conversation"].get("labels", [])
                    entry["is_draft"] = entry["conversation"].get("is_draft", False)
                except Exception as e:
                    log(f"Error fetching conversation for widened PR #{pr_num}: {e}",
                        node="indexer", level="WARNING")
            result[pr_num] = entry
        except Exception as e:
            log(f"Error fetching metadata for widened PR #{pr_num}: {e}", node="indexer", level="WARNING")
            continue

    log(f"Fetched metadata for {len(result)}/{len(pr_numbers)} widened impl PR(s)", node="indexer")
    return result


def index_enhancements_readme() -> dict[str, Any] | None:
    """Index the README.md from kubevirt/enhancements repository.
    
    This contains crucial VEP process documentation, labels, structure, and requirements.
    
    Returns:
        Dict with README content, or None if not found
    """
    log("Indexing README.md from kubevirt/enhancements", node="indexer")
    
    try:
        tools = get_mcp_tools_by_name("github")
        
        # Find file reading tool - try exact matches first
        get_file_tool = None
        tool_names_to_try = [
            "mcp_GitHub_get_file_contents",  # Try full name first
            "get_file_contents",
            "read_file",
            "get_file",
            "read_file_contents",
        ]
        
        # First try exact match
        for tool in tools:
            if tool.name in tool_names_to_try:
                get_file_tool = tool
                log(f"Found file tool (exact match): {tool.name}", node="indexer", level="DEBUG")
                break
        
        # If no exact match, try partial
        if not get_file_tool:
            for tool in tools:
                if any(name.lower() in tool.name.lower() for name in tool_names_to_try):
                    get_file_tool = tool
                    log(f"Found file tool (partial match): {tool.name}", node="indexer", level="DEBUG")
                    break
        
        if not get_file_tool:
            log(f"Could not find file reading tool. Available tools: {[t.name for t in tools]}", node="indexer", level="WARNING")
            return None
        
        try:
            # Try different parameter formats
            try:
                readme_content = get_file_tool.func(
                    owner="kubevirt",
                    repo="enhancements",
                    path="README.md"
                )
            except TypeError:
                try:
                    readme_content = get_file_tool.func(
                        path="kubevirt/enhancements/README.md"
                    )
                except TypeError:
                    readme_content = get_file_tool.func(
                        owner="kubevirt",
                        repo="enhancements",
                        path="README.md",
                        branch="main"
                    )
            
            readme_str = str(readme_content)
            # Check if it's an error message
            if len(readme_str) < 500 or readme_str.lower().startswith(("error", "failed", "cannot", "unable")):
                log(f"Received error or suspiciously short README (length: {len(readme_str)}): {readme_str[:500]}", node="indexer", level="WARNING")
                log(f"Available tools: {[t.name for t in tools]}", node="indexer", level="DEBUG")
                return None
            
            if readme_content and len(readme_str) > 100:
                log(f"Retrieved README.md (length: {len(readme_str)})", node="indexer")
                
                # Truncate if too long, but keep more than other files since it's critical
                return {
                    "content": readme_str[:20000] if len(readme_str) > 20000 else readme_str,
                    "full_length": len(readme_str),
                    "note": "This contains VEP process documentation, labels, structure, and requirements. Use this to understand how VEPs are organized and what to look for."
                }
            else:
                log("README.md content is too short or empty", node="indexer", level="WARNING")
                return None
                
        except (OSError, ValueError, TypeError, KeyError) as e:
            log(f"Error reading README.md: {e}", node="indexer", level="WARNING")
            return None
            
    except Exception as e:
        log(f"Error in index_enhancements_readme: {e}", node="indexer", level="WARNING")
        return None
    
    return None


def index_vep_files() -> list[dict[str, Any]]:
    """Index all VEP files in kubevirt/enhancements/veps/ directory.
    
    Parses the directory listing to extract VEP file names, then reads each VEP file
    to include its content in the indexed context. This prevents the LLM from needing
    to make many tool calls to read individual files.
    
    Returns:
        List of VEP file info with names and content
    """
    log("Indexing VEP files from kubevirt/enhancements/veps/", node="indexer")
    
    try:
        tools = get_mcp_tools_by_name("github")
        
        # Find file reading tool - try exact matches first
        get_file_tool = None
        tool_names_to_try = [
            "mcp_GitHub_get_file_contents",  # Try full name first
            "get_file_contents",
            "read_file",
            "get_file",
            "read_file_contents",
        ]
        
        # First try exact match
        for tool in tools:
            if tool.name in tool_names_to_try:
                get_file_tool = tool
                break
        
        # If no exact match, try partial
        if not get_file_tool:
            for tool in tools:
                if any(name.lower() in tool.name.lower() for name in tool_names_to_try):
                    get_file_tool = tool
                    break
        
        if not get_file_tool:
            log(f"Could not find file reading tool. Available tools: {[t.name for t in tools]}", node="indexer", level="WARNING")
            return []
        
        try:
            # Get directory listing with retry logic
            veps_content = _call_with_retry(
                get_file_tool.func,
                owner="kubevirt",
                repo="enhancements",
                path="veps"
            )
            
            # If that fails, try with path format
            if veps_content is None:
                try:
                    veps_content = _call_with_retry(
                        get_file_tool.func,
                        path="kubevirt/enhancements/veps"
                    )
                except TypeError:
                    # Function doesn't accept path parameter
                    pass
            
            if veps_content is None:
                log("Failed to read VEPs directory after retries", node="indexer", level="WARNING")
                return []
            
            content_str = str(veps_content)
            # Check if it's an error message
            if len(content_str) < 500 or content_str.lower().startswith(("error", "failed", "cannot", "unable")):
                log(f"Received error or suspiciously short VEPs directory content (length: {len(content_str)}): {content_str[:500]}", node="indexer", level="WARNING")
                log(f"Available tools: {[t.name for t in tools]}", node="indexer", level="DEBUG")
                return []
            
            log(f"Retrieved VEPs directory content (length: {len(content_str)})", node="indexer")
            log(f"Directory content preview (first 1000 chars): {content_str[:1000]}", node="indexer", level="DEBUG")
            
            # Parse directory listing to find subdirectories and VEP files
            vep_files = []  # List of (subdirectory, filename) tuples or just filenames
            subdirectories = []  # List of subdirectory paths to search
            
            # Try to parse as JSON first
            try:
                if isinstance(veps_content, str):
                    listing_data = json.loads(veps_content)
                elif isinstance(veps_content, (list, dict)):
                    listing_data = veps_content
                else:
                    listing_data = None
                
                if isinstance(listing_data, list):
                    for item in listing_data:
                        if isinstance(item, dict):
                            name = item.get("name") or item.get("path") or item.get("filename") or ""
                            file_type = item.get("type", "")
                            path = item.get("path", name)
                            
                            if file_type == "dir":
                                # It's a subdirectory - we'll search it for VEP files
                                if name and name not in ["NNNN-vep-template"]:  # Skip template directory
                                    subdirectories.append(path if "/" in path else f"veps/{name}")
                            elif file_type == "file":
                                # It's a file - check if it's a VEP file
                                basename = name.split("/")[-1] if "/" in name else name
                                # VEP files are .md files (not necessarily vep-\d+\.md pattern)
                                if basename.endswith('.md') and not basename.startswith('README') and 'template' not in basename.lower():
                                    # Store full path for reading later
                                    full_path = path if "/" in path else f"veps/{name}"
                                    vep_files.append(full_path)
                        elif isinstance(item, str):
                            basename = item.split("/")[-1] if "/" in item else item
                            # VEP files are .md files (not necessarily vep-\d+\.md pattern)
                            if basename.endswith('.md') and not basename.startswith('README') and 'template' not in basename.lower():
                                vep_files.append(item if "/" in item else f"veps/{item}")
                elif isinstance(listing_data, dict):
                    # Try common keys that might contain file list
                    for key in ["tree", "items", "contents", "files"]:
                        if key in listing_data and isinstance(listing_data[key], list):
                            for item in listing_data[key]:
                                if isinstance(item, dict):
                                    name = item.get("name") or item.get("path") or item.get("filename") or ""
                                    file_type = item.get("type", "")
                                    path = item.get("path", name)
                                    
                                    if file_type == "dir":
                                        # It's a subdirectory
                                        if name and name not in ["NNNN-vep-template"]:
                                            subdirectories.append(path if "/" in path else f"veps/{name}")
                                    elif file_type == "file":
                                        basename = name.split("/")[-1] if "/" in name else name
                                        # VEP files are .md files (not necessarily vep-\d+\.md pattern)
                                        if basename.endswith('.md') and not basename.startswith('README') and 'template' not in basename.lower():
                                            full_path = path if "/" in path else f"veps/{name}"
                                            vep_files.append(full_path)
                                elif isinstance(item, str):
                                    basename = item.split("/")[-1] if "/" in item else item
                                    # VEP files are .md files (not necessarily vep-\d+\.md pattern)
                                    if basename.endswith('.md') and not basename.startswith('README') and 'template' not in basename.lower():
                                        vep_files.append(item if "/" in item else f"veps/{item}")
            except (json.JSONDecodeError, TypeError, AttributeError) as e:
                log(f"Could not parse directory listing as JSON, trying regex extraction: {e}", node="indexer", level="DEBUG")
            
            # Now search each subdirectory for VEP files
            log(f"Found {len(subdirectories)} subdirectories to search: {subdirectories[:5]}{'...' if len(subdirectories) > 5 else ''}", node="indexer", level="DEBUG")
            
            for i, subdir in enumerate(subdirectories):
                # Add delay between requests to avoid rate limits
                if i > 0:
                    time.sleep(API_DELAY)  # Dynamic delay based on auth status

                try:
                    log(f"Reading subdirectory {subdir} ({i+1}/{len(subdirectories)})", node="indexer", level="DEBUG")
                    # Try with owner/repo/path format first
                    subdir_content = _call_with_retry(
                        get_file_tool.func,
                        owner="kubevirt",
                        repo="enhancements",
                        path=subdir
                    )

                    # If that fails, try with path format
                    if subdir_content is None:
                        try:
                            subdir_content = _call_with_retry(
                                get_file_tool.func,
                                path=f"kubevirt/enhancements/{subdir}"
                            )
                        except TypeError:
                            # Function doesn't accept path parameter, skip
                            log(f"Tool doesn't accept path parameter for {subdir}", node="indexer", level="DEBUG")
                            continue
                    
                    if subdir_content is None:
                        log(f"Failed to read subdirectory {subdir} after retries", node="indexer", level="WARNING")
                        continue
                    
                    subdir_str = str(subdir_content)
                    log(f"Subdirectory {subdir} content length: {len(subdir_str)}", node="indexer", level="DEBUG")
                    if len(subdir_str) < 100:
                        log(f"Skipping {subdir} - content too short", node="indexer", level="DEBUG")
                        continue
                    
                    # Parse subdirectory listing
                    files_found_in_subdir = 0
                    try:
                        if isinstance(subdir_content, str):
                            subdir_data = json.loads(subdir_content)
                        elif isinstance(subdir_content, (list, dict)):
                            subdir_data = subdir_content
                        else:
                            subdir_data = None
                        
                        if isinstance(subdir_data, list):
                            log(f"Subdirectory {subdir} contains {len(subdir_data)} items", node="indexer", level="DEBUG")
                            file_names_in_subdir = []
                            for item in subdir_data:
                                if isinstance(item, dict):
                                    name = item.get("name") or item.get("path") or ""
                                    file_type = item.get("type", "")
                                    path = item.get("path", name)
                                    
                                    if file_type == "dir":
                                        # It's a nested subdirectory - add it to the queue for recursive search
                                        full_subdir_path = path if "/" in path else f"{subdir}/{name}"
                                        if full_subdir_path not in subdirectories:
                                            subdirectories.append(full_subdir_path)
                                            log(f"Found nested subdirectory: {full_subdir_path}", node="indexer", level="DEBUG")
                                    elif file_type == "file":
                                        basename = name.split("/")[-1] if "/" in name else name
                                        file_names_in_subdir.append(basename)
                                        # VEP files are .md files in subdirectories (not vep-\d+\.md pattern)
                                        # Skip non-markdown files and template files
                                        if basename.endswith('.md') and not basename.startswith('README') and 'template' not in basename.lower():
                                            full_path = path if "/" in path else f"{subdir}/{name}"
                                            if full_path not in vep_files:
                                                vep_files.append(full_path)
                                                files_found_in_subdir += 1
                                                log(f"Found VEP file: {full_path}", node="indexer", level="DEBUG")
                            
                            # Log all file names for debugging
                            if file_names_in_subdir:
                                log(f"Files in {subdir}: {file_names_in_subdir[:10]}{'...' if len(file_names_in_subdir) > 10 else ''}", node="indexer", level="DEBUG")
                    except (json.JSONDecodeError, TypeError, AttributeError) as e:
                        log(f"Could not parse subdirectory {subdir} as JSON: {e}, trying regex", node="indexer", level="DEBUG")
                        # Fallback: extract using regex - look for .md files
                        # Match any .md filename (not just vep-\d+\.md)
                        md_pattern = r'([a-zA-Z0-9_-]+\.md)'
                        matches = re.findall(md_pattern, subdir_str)
                        for match in matches:
                            # Skip README and template files
                            if not match.startswith('README') and 'template' not in match.lower():
                                full_path = f"{subdir}/{match}"
                                if full_path not in vep_files:
                                    vep_files.append(full_path)
                                    files_found_in_subdir += 1
                                    log(f"Found VEP file via regex: {full_path}", node="indexer", level="DEBUG")
                    
                    log(f"Found {files_found_in_subdir} VEP file(s) in {subdir}", node="indexer", level="DEBUG")
                except (OSError, ValueError, TypeError, KeyError) as e:
                    log(f"Error reading subdirectory {subdir}: {e}", node="indexer", level="DEBUG")
                    continue
            
            # Fallback: extract VEP file names using regex from string (handles paths too)
            if not vep_files:
                # Match any .md filename (not just vep-\d+\.md)
                md_pattern = r'([a-zA-Z0-9_-]+\.md)'
                matches = re.findall(md_pattern, content_str)
                # Filter out README and template files
                vep_files = [m for m in matches if not m.startswith('README') and 'template' not in m.lower()]
                vep_files = list(set(vep_files))  # Remove duplicates
                log(f"Extracted {len(vep_files)} VEP files using regex fallback", node="indexer", level="DEBUG")
            
            # Remove duplicates and sort VEP files numerically (vep-0176 > vep-0174)
            vep_files = list(set(vep_files))  # Remove duplicates first
            
            def vep_sort_key(path: str) -> int:
                # Extract VEP number from path (e.g., "veps/sig-compute/vep-0176.md" -> 176)
                # Also try to extract from filename patterns
                match = re.search(r'vep-(\d+)', path, re.IGNORECASE)
                if match:
                    return int(match.group(1))
                # If no number in path, return 0 (will sort to end)
                return 0
            
            vep_files = sorted(vep_files, key=vep_sort_key, reverse=True)
            
            log(f"Found {len(vep_files)} VEP files: {[f.split('/')[-1] for f in vep_files[:10]]}{'...' if len(vep_files) > 10 else ''}", node="indexer")
            log(f"Reading content of {len(vep_files)} VEP files (this may take a moment due to rate limiting delays)...", node="indexer")
            
            # Read each VEP file and include its content
            vep_data = []
            for i, vep_file_path in enumerate(vep_files):
                # Add delay between requests to avoid rate limits
                if i > 0:
                    time.sleep(API_DELAY)  # Dynamic delay based on auth status
                
                try:
                    # vep_file_path is already a full path like "veps/sig-compute/vep-0176.md"
                    vep_content = _call_with_retry(
                        get_file_tool.func,
                        owner="kubevirt",
                        repo="enhancements",
                        path=vep_file_path
                    )
                    
                    # If that fails, try with path format
                    if vep_content is None:
                        try:
                            vep_content = _call_with_retry(
                                get_file_tool.func,
                                path=f"kubevirt/enhancements/{vep_file_path}"
                            )
                        except TypeError:
                            # Function doesn't accept path parameter, skip
                            continue
                    
                    if vep_content is None:
                        log(f"Failed to read VEP file {vep_file_path} after retries", node="indexer", level="DEBUG")
                        # Still include the filename even if we can't read it
                        filename = vep_file_path.split("/")[-1]
                        # Try to extract VEP number from path
                        vep_number_match = re.search(r'vep-(\d+)', vep_file_path, re.IGNORECASE)
                        if vep_number_match:
                            vep_num = vep_number_match.group(1)
                            vep_number = f"vep-{int(vep_num):04d}" if vep_num.isdigit() else f"vep-{vep_num}"
                        else:
                            vep_number = filename.replace('.md', '')
                        vep_data.append({
                            "filename": filename,
                            "path": vep_file_path,
                            "vep_number": vep_number,
                            "content": None,
                            "error": "Rate limit or read failure",
                        })
                        continue
                    
                    content_str = str(vep_content)
                    if len(content_str) > 100 and not content_str.lower().startswith(("error", "failed", "cannot", "unable")):
                        # Extract just the filename for display
                        filename = vep_file_path.split("/")[-1]
                        
                        # Extract VEP number from multiple sources:
                        # 1. Try filename first (vep-0176.md)
                        vep_number_match = re.search(r'vep-(\d+)', vep_file_path, re.IGNORECASE)
                        vep_number = None
                        
                        if vep_number_match:
                            vep_number = vep_number_match.group(0)  # e.g., "vep-0176"
                        else:
                            # 2. Try to extract from file content (look for "VEP 176", "VEP-176", "VEP #176", etc.)
                            # Check first 2000 chars for VEP number references
                            content_preview = content_str[:2000]
                            vep_patterns = [
                                r'VEP\s*#?\s*(\d+)',  # "VEP #176", "VEP 176"
                                r'VEP-(\d+)',  # "VEP-176"
                                r'vep\s*#?\s*(\d+)',  # "vep #176", "vep 176"
                                r'vep-(\d+)',  # "vep-176"
                            ]
                            for pattern in vep_patterns:
                                match = re.search(pattern, content_preview, re.IGNORECASE)
                                if match:
                                    vep_num = match.group(1)
                                    # Format as vep-0176 (with leading zeros if needed)
                                    vep_number = f"vep-{int(vep_num):04d}" if vep_num.isdigit() else f"vep-{vep_num}"
                                    break
                        
                        # If still no VEP number found, use filename as fallback
                        if not vep_number:
                            vep_number = filename.replace('.md', '')

                        vep_data.append({
                            "filename": filename,
                            "path": vep_file_path,  # Full path for reference
                            "vep_number": vep_number,
                            "content": content_str[:50000] if len(content_str) > 50000 else content_str,  # Limit to 50k chars per file
                            "content_length": len(content_str),
                        })
                    else:
                        log(f"Skipping {vep_file_path} - suspicious content (length: {len(content_str)})", node="indexer", level="DEBUG")
                except (OSError, ValueError, TypeError, KeyError) as e:
                    log(f"Error reading VEP file {vep_file_path}: {e}", node="indexer", level="DEBUG")
                    # Still include the filename even if we can't read it
                    filename = vep_file_path.split("/")[-1]
                    # Try to extract VEP number from path
                    vep_number_match = re.search(r'vep-(\d+)', vep_file_path, re.IGNORECASE)
                    if vep_number_match:
                        vep_num = vep_number_match.group(1)
                        vep_number = f"vep-{int(vep_num):04d}" if vep_num.isdigit() else f"vep-{vep_num}"
                    else:
                        vep_number = filename.replace('.md', '')
                    
                    vep_data.append({
                        "filename": filename,
                        "path": vep_file_path,
                        "vep_number": vep_number,
                        "content": None,
                        "error": str(e),
                    })
            
            log(f"Indexed {len(vep_data)} VEP files with content", node="indexer")
            return vep_data
            
        except (OSError, ValueError, TypeError, KeyError) as e:
            log(f"Error reading veps directory: {e}", node="indexer", level="WARNING")
            return []
            
    except (OSError, ValueError, TypeError, KeyError) as e:
        log(f"Error in index_vep_files: {e}", node="indexer", level="WARNING")
        return []

    return []


def _find_active_release_project(current_release: str) -> int | None:
    """Discover active release project board ID by title matching.

    Searches for a project board with title matching the current release
    using progressively looser patterns (e.g., "1.9 enhancements tracking",
    then "1.9 tracking", then just "1.9").

    Args:
        current_release: Release version string (e.g., "v1.9")

    Returns:
        Project board number if found, None otherwise
    """
    from services.graphql_client import find_project_by_title

    if not current_release:
        return None

    from config import board_search_patterns

    for pattern in board_search_patterns(current_release):
        try:
            project_num = find_project_by_title(org_name="kubevirt", title_pattern=pattern)
            if project_num:
                log(f"Auto-discovered project board for {current_release}: #{project_num}", node="indexer")
                return project_num
        except Exception as e:
            log(f"Error auto-discovering project board: {e}", node="indexer", level="WARNING")
    return None


def _parse_impl_prs_from_text(text: str) -> list[dict[str, Any]]:
    """Parse implementation PR references from text content.

    Extracts PR numbers from patterns like:
    - https://github.com/kubevirt/kubevirt/pull/12345
    - Implementation: #1234
    - Implements: #1234
    - impl: #1234
    - PR: #1234
    - pull #1234

    IMPORTANT: Excludes PRs from kubevirt/enhancements (those are proposal PRs, not impl PRs)

    Args:
        text: Text content to parse (issue body, notes, etc.)

    Returns:
        List of dicts with {number: int, url: str}
    """
    if not text:
        return []

    impl_prs = []
    seen_numbers = set()

    # First, find all enhancements PR numbers to EXCLUDE (those are proposal PRs, not impl PRs)
    enhancements_pr_numbers = set()
    enhancements_url_pattern = re.compile(r'github\.com/kubevirt/enhancements/pull/(\d+)')
    for match in enhancements_url_pattern.finditer(text):
        enhancements_pr_numbers.add(int(match.group(1)))

    # Pattern 1: Full PR URLs from kubevirt/kubevirt repo ONLY
    url_pattern = re.compile(r'https?://github\.com/kubevirt/kubevirt/pull/(\d+)')
    for match in url_pattern.finditer(text):
        pr_num = int(match.group(1))
        if pr_num not in seen_numbers and pr_num not in enhancements_pr_numbers:
            seen_numbers.add(pr_num)
            impl_prs.append({
                "number": pr_num,
                "url": match.group(0),
            })

    # Pattern 2: PR references like "Implementation: #1234", "implements #1234", "impl: #1234", etc.
    # ONLY if the PR number is not from enhancements repo
    ref_pattern = re.compile(
        r'(?:Implementation|Implements|impl)[\s:]+#(\d+)',
        re.IGNORECASE
    )
    for match in ref_pattern.finditer(text):
        pr_num = int(match.group(1))
        if pr_num not in seen_numbers and pr_num not in enhancements_pr_numbers:
            seen_numbers.add(pr_num)
            impl_prs.append({
                "number": pr_num,
                "url": f"https://github.com/kubevirt/kubevirt/pull/{pr_num}",
            })

    # Pattern 3: Standalone #numbers that might be PR references
    # (only if they appear after keywords like "implementation", "implements", "impl:")
    # EXCLUDE generic "PR" and "pull" keywords to avoid false positives with proposal PRs
    # NOTE: No re.DOTALL — .*? must NOT span newlines to avoid matching unrelated #numbers
    context_pattern = re.compile(
        r'(?:implementation|implements|impl).*?#(\d+)',
        re.IGNORECASE
    )
    for match in context_pattern.finditer(text):
        pr_num = int(match.group(1))
        if pr_num not in seen_numbers and pr_num not in enhancements_pr_numbers:
            seen_numbers.add(pr_num)
            impl_prs.append({
                "number": pr_num,
                "url": f"https://github.com/kubevirt/kubevirt/pull/{pr_num}",
            })

    return impl_prs


def index_project_board_items(version: str | None = None) -> dict[int, dict[str, Any]]:
    """Index VEP items from the kubevirt GitHub Project V2 board.

    Fetches all VEPs from the project board for the given release version,
    including all custom field metadata (Status, Priority, dates, etc.).
    Also extracts implementation PR references from issue bodies and
    human-maintained text fields (never from the agent-owned fields).

    Args:
        version: Release version string (e.g., "v1.8" or "1.8").
                 If None, will try to auto-detect from release schedule.

    Returns:
        Dict mapping issue_number -> {
            title, url, state, fields: {...},
            impl_prs: [{number, url}, ...]
        }
        Empty dict if board cannot be fetched.
    """
    from config import get_project_board_for_version
    from config.config import AGENT_BOARD_FIELDS
    from services.graphql_client import get_veps_from_project_board

    log(f"Indexing project board items for version: {version}", node="indexer")

    # Try auto-discovery first
    board_number = _find_active_release_project(version) if version else None

    # Fallback to config mapping
    if board_number is None:
        board_number = get_project_board_for_version(version)

    if board_number is None:
        log(f"No project board found for version: {version}", node="indexer", level="WARNING")
        return {}

    try:
        veps = get_veps_from_project_board(project_number=board_number)

        # Enhance each VEP with implementation PR data
        for vep_data in veps.values():
            impl_prs = []

            # Parse implementation PRs from the tracker body. Section-aware:
            # PRs listed under Post GA cleanup, related-work disclaimers or
            # child-VEP lists are cross-references, not this tracker's work.
            body = vep_data.get("body", "")
            if body:
                impl_prs.extend(
                    {"number": pr_num,
                     "url": f"https://github.com/kubevirt/kubevirt/pull/{pr_num}"}
                    for pr_num in sorted(parse_enumerated_impl_prs(body))
                )

            # Also check human-maintained text fields (Notes, etc.)
            fields = vep_data.get("fields", {})
            for field_name, field_value in fields.items():
                if field_name not in AGENT_BOARD_FIELDS and isinstance(field_value, str):
                    impl_prs.extend(_parse_impl_prs_from_text(field_value))

            # Deduplicate by PR number
            seen = set()
            unique_prs = []
            for pr in impl_prs:
                if pr["number"] not in seen:
                    seen.add(pr["number"])
                    unique_prs.append(pr)
            vep_data["impl_prs"] = unique_prs

        pr_count = sum(len(v.get("impl_prs", [])) for v in veps.values())
        log(f"Indexed {len(veps)} VEPs from project board #{board_number} with {pr_count} impl PR references", node="indexer")
        return veps
    except Exception as e:
        log(f"Error indexing project board: {e}", node="indexer", level="WARNING")
        return {}


def index_vep_pr_mappings(prs_index: list[dict[str, Any]] | None = None) -> dict[str, list[dict[str, Any]]]:
    """Pre-compute VEP number to PR mappings from kubevirt/kubevirt PRs.

    When the PR title names specific VEPs, maps only to those (title is
    authoritative). Falls back to body matches when the title has no VEP ref.

    Args:
        prs_index: Optional pre-fetched PRs list. If None, will be fetched.

    Returns:
        Dict mapping vep_number (e.g., "176") -> [list of matching PRs]
    """
    log("Computing VEP-to-PR mappings from kubevirt/kubevirt", node="indexer")

    if prs_index is None:
        prs_index = index_kubevirt_prs()

    vep_pattern = re.compile(r'vep[-\s#]?(\d+)', re.IGNORECASE)
    mappings: dict[str, list[dict[str, Any]]] = {}

    for pr in prs_index:
        if not isinstance(pr, dict):
            continue
        # Skip raw_data entries
        if "raw_data" in pr:
            continue

        title = pr.get("title", "") or ""
        body = pr.get("body_preview", "") or pr.get("body", "") or ""

        title_matches = set(vep_pattern.findall(title))
        body_matches = set(vep_pattern.findall(body))

        # Title is authoritative: if it names VEPs, ignore body-only mentions
        matches = title_matches if title_matches else body_matches

        pr_data = {
            "number": pr.get("number"),
            "title": pr.get("title"),
            "state": pr.get("state"),
            "merged": pr.get("merged", False),
            "merged_at": pr.get("merged_at"),
            "url": pr.get("html_url") or pr.get("url"),
            "labels": pr.get("labels", []),
            "created_at": pr.get("created_at"),
            "updated_at": pr.get("updated_at"),
            "base_ref": pr.get("base_ref"),
        }

        for vep_num in matches:
            if vep_num not in mappings:
                mappings[vep_num] = []
            mappings[vep_num].append(pr_data)

    total_prs = sum(len(prs) for prs in mappings.values())
    log(f"Mapped {total_prs} PRs to {len(mappings)} VEPs", node="indexer")
    return mappings


def index_approved_vep_prs(prs_index: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Index PRs with 'approved-vep' label from kubevirt/kubevirt.

    These are PRs that implement approved VEPs. Per vladikr's approach,
    monitoring these helps identify lingering implementation PRs.

    Also detects mismatched PRs: those with 'approved-vep' label but no
    VEP reference in title/body (indicates labeling error).

    Args:
        prs_index: Optional pre-fetched PRs list. If None, will be fetched.

    Returns:
        List of PRs with approved-vep label, enriched with staleness and mismatch info.
    """
    log("Indexing 'approved-vep' labeled PRs", node="indexer")

    if prs_index is None:
        prs_index = index_kubevirt_prs()

    approved_vep_prs = []
    now = datetime.now(UTC)

    # Pattern to detect VEP references (e.g., "VEP-123", "vep 123", "VEP#123")
    vep_pattern = re.compile(r'vep[-\s#]?(\d+)', re.IGNORECASE)

    for pr in prs_index:
        if not isinstance(pr, dict):
            continue
        # Skip raw_data entries
        if "raw_data" in pr:
            continue

        labels = pr.get("labels", [])
        # Handle both string labels and dict labels
        label_names = []
        for label in labels:
            if isinstance(label, str):
                label_names.append(label.lower())
            elif isinstance(label, dict):
                label_names.append(label.get("name", "").lower())

        if "approved-vep" in label_names:
            # Calculate staleness
            updated_at = pr.get("updated_at")
            days_since_update = None
            if updated_at:
                try:
                    if isinstance(updated_at, str):
                        updated_dt = datetime.fromisoformat(updated_at)
                        # Make naive for comparison
                        updated_dt = updated_dt.replace(tzinfo=None)
                    else:
                        updated_dt = updated_at
                    days_since_update = (now - updated_dt).days
                except (ValueError, TypeError):
                    pass

            # Check for VEP reference in title and body
            title = pr.get("title", "")
            body = pr.get("body", "")
            text_to_search = f"{title} {body}"
            vep_matches = vep_pattern.findall(text_to_search)
            has_vep_reference = len(vep_matches) > 0

            approved_vep_prs.append({
                "number": pr.get("number"),
                "title": pr.get("title"),
                "state": pr.get("state"),
                "url": pr.get("html_url") or pr.get("url"),
                "labels": labels,
                "updated_at": updated_at,
                "days_since_update": days_since_update,
                "is_open": pr.get("state") == "open",
                "has_vep_reference": has_vep_reference,
                "is_mismatched": not has_vep_reference,  # Label exists but no VEP ref
                "matched_vep_numbers": vep_matches if has_vep_reference else [],
            })

    # Count mismatched for logging
    mismatched_count = sum(1 for pr in approved_vep_prs if pr.get("is_mismatched"))
    log(f"Found {len(approved_vep_prs)} PRs with 'approved-vep' label ({mismatched_count} mismatched)", node="indexer")
    return approved_vep_prs


def _load_cached_index(cache_file: Path, max_age_minutes: int = 60) -> dict[str, Any] | None:
    """Load cached indexed context if it exists and is fresh.
    
    Args:
        cache_file: Path to the cache file
        max_age_minutes: Maximum age of cache in minutes (default: 60)
    
    Returns:
        Cached indexed context if fresh, None otherwise
    """
    if not cache_file.exists():
        log(f"Cache file not found: {cache_file}", node="indexer", level="DEBUG")
        return None
    
    try:
        with open(cache_file, 'r', encoding='utf-8') as f:
            cache_data = json.load(f)
        
        # Check if cache has timestamp
        cached_at_str = cache_data.get("cached_at")
        if not cached_at_str:
            log("Cache file missing timestamp, will regenerate", node="indexer", level="DEBUG")
            return None
        
        # Parse timestamp
        cached_at = datetime.fromisoformat(cached_at_str)
        age = datetime.now(UTC) - cached_at
        age_minutes = age.total_seconds() / 60
        
        if age_minutes < max_age_minutes:
            log(f"Using cached index (age: {age_minutes:.1f} minutes, max: {max_age_minutes} minutes)", node="indexer")
            # Remove cached_at from returned data (it's metadata, not part of indexed context)
            cached_context = cache_data.copy()
            cached_context.pop("cached_at", None)
            cached_context.pop("cache_age_minutes", None)
            return cached_context
        else:
            log(f"Cache expired (age: {age_minutes:.1f} minutes, max: {max_age_minutes} minutes), will regenerate", node="indexer")
            return None
    
    except (json.JSONDecodeError, ValueError, KeyError, TypeError) as e:
        log(f"Error reading cache file: {e}, will regenerate", node="indexer", level="WARNING")
        return None


def _save_cached_index(cache_file: Path, indexed_context: dict[str, Any]) -> None:
    """Save indexed context to cache file.
    
    Args:
        cache_file: Path to the cache file
        indexed_context: The indexed context to cache
    """
    try:
        # Add timestamp to cache
        cache_data = indexed_context.copy()
        cache_data["cached_at"] = datetime.now(UTC).isoformat()
        
        # Write to cache file
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(cache_data, f, indent=2, default=str)
        
        log(f"Saved indexed context to cache: {cache_file}", node="indexer", level="DEBUG")
    
    except (ValueError, TypeError, OSError, KeyError, json.JSONDecodeError) as e:
        log(f"Error saving cache file: {e}", node="indexer", level="WARNING")
        # Don't fail if cache save fails - indexing still succeeded


def _parse_date_from_text(text: str) -> datetime | None:
    """Parse a date from text, supporting various formats.

    Supports formats like:
    - "2025-01-15"
    - "Jan 15, 2025"
    - "January 15, 2025"
    - "15 Jan 2025"

    Returns:
        datetime if parsed successfully, None otherwise
    """
    import calendar

    # Try ISO format first
    try:
        return datetime.fromisoformat(text.strip())
    except ValueError:
        pass

    # Try common date formats
    date_patterns = [
        r'(\d{4})-(\d{1,2})-(\d{1,2})',  # 2025-01-15
        r'(\d{4})/(\d{1,2})/(\d{1,2})',  # 2025/01/15
        r'(\w+)\s+(\d{1,2}),?\s+(\d{4})',  # Jan 15, 2025 or January 15, 2025
        r'(\d{1,2})\s+(\w+)\s+(\d{4})',  # 15 Jan 2025
    ]

    month_names = {name.lower(): num for num, name in enumerate(calendar.month_name) if num}
    month_abbrs = {name.lower(): num for num, name in enumerate(calendar.month_abbr) if num}

    for pattern in date_patterns:
        match = re.search(pattern, text)
        if match:
            groups = match.groups()
            try:
                if pattern == date_patterns[0] or pattern == date_patterns[1]:  # ISO-like with dashes
                    year, month, day = int(groups[0]), int(groups[1]), int(groups[2])
                elif pattern == date_patterns[2]:  # Month Day, Year
                    month_str, day, year = groups[0].lower(), int(groups[1]), int(groups[2])
                    month = month_names.get(month_str) or month_abbrs.get(month_str[:3])
                    if not month:
                        continue
                else:  # Day Month Year
                    day, month_str, year = int(groups[0]), groups[1].lower(), int(groups[2])
                    month = month_names.get(month_str) or month_abbrs.get(month_str[:3])
                    if not month:
                        continue
                return datetime(year, month, day, tzinfo=UTC)
            except (ValueError, TypeError):
                continue

    return None

def compute_release_phase(release_info: dict) -> tuple[str, dict[str, str | None]]:
    """
    Parses the schedule_content markdown to find key dates:
    - Enhancement Freeze (EF)
    - Code Freeze (CF)
    - Code Thaw (the end of the freeze window, when merging rules return
      to normal)
    - Release date

    Returns:
        One of: "design", "development", "stabilization", "post_release", "unknown"
        - "design": Before Enhancement Freeze - focus on VEP tracking/approval
        - "development": Between EF and Code Freeze - focus on implementation
        - "stabilization": After Code Freeze - prioritize compliance
        - "post_release": Post-release
        - "unknown": Could not determine phase
    """
    schedule_content = release_info.get("schedule_content", "")
    if not schedule_content:
        return "unknown", {}

    dates = {
        "enhancement_freeze": None,
        "code_freeze": None,
        "code_thaw": None,
        "ga": None,
    }
    earliest_schedule_date = None

    for line in schedule_content.splitlines():
        line_clean = line.replace("**", "").strip()
        if not line_clean:
            continue

        # Try to parse date using flexible parser
        parsed_date = _parse_date_from_text(line_clean)
        if not parsed_date:
            continue
        date_obj = parsed_date.date()

        if earliest_schedule_date is None or date_obj < earliest_schedule_date:
            earliest_schedule_date = date_obj

        line_lower = line_clean.lower()

        # Match enhancement freeze with multiple patterns (fallback mechanism)
        enhancement_patterns = [
            "virtualization enhancement proposal (vep) freeze",
            "vep freeze",
            "enhancement freeze",
            "enhancement_freeze"
        ]
        if not dates["enhancement_freeze"] and any(pattern in line_lower for pattern in enhancement_patterns):
            dates["enhancement_freeze"] = date_obj
            log(f"Matched Enhancement Freeze: {date_obj} on line: {line_clean[:100]}", node="indexer", level="DEBUG")

        # Match code freeze with multiple patterns (fallback mechanism)
        code_freeze_patterns = [
            "kubevirt code freeze",
            "code freeze",
            "code_freeze"
        ]
        if not dates["code_freeze"] and any(pattern in line_lower for pattern in code_freeze_patterns):
            dates["code_freeze"] = date_obj
            log(f"Matched Code Freeze: {date_obj} on line: {line_clean[:100]}", node="indexer", level="DEBUG")

        # Match code thaw (the end of the freeze window - merging rules
        # return to normal) with fallback patterns
        code_thaw_patterns = [
            "kubevirt code thaw",
            "code thaw",
            "code_thaw"
        ]
        if not dates["code_thaw"] and any(pattern in line_lower for pattern in code_thaw_patterns):
            dates["code_thaw"] = date_obj
            log(f"Matched Code Thaw: {date_obj} on line: {line_clean[:100]}", node="indexer", level="DEBUG")

        # Match GA/release with multiple patterns (fallback mechanism)
        ga_patterns = [
            "kubevirt ga",
            "ga release",
            "general availability",
            "kubevirt release"
        ]
        if not dates["ga"] and any(pattern in line_lower for pattern in ga_patterns):
            dates["ga"] = date_obj
            log(f"Matched GA: {date_obj} on line: {line_clean[:100]}", node="indexer", level="DEBUG")

    today = datetime.now(UTC).date()

    ef = dates["enhancement_freeze"]
    cf = dates["code_freeze"]
    ga = dates["ga"]

    if ef and today < ef:
        phase = "design"
    elif cf and today < cf:
        phase = "development"
    elif ga and today < ga:
        phase = "stabilization"
    else:
        phase = "post_release"

    deadlines = {
        key: date.isoformat() if date else None
        for key, date in dates.items()
    }
    deadlines["cycle_start"] = earliest_schedule_date.isoformat() if earliest_schedule_date else None

    log(f"Final parsed deadlines: {deadlines}, phase: {phase}", node="indexer")

    return phase, deadlines

def compute_phase_detail(
    phase: str,
    deadlines: dict[str, str | None],
    cycle_start_date: str | None,
    today: date | None = None,
) -> dict[str, Any]:
    """Compute rich temporal context for the current release phase.

    Given the coarse phase string, the parsed freeze deadlines, and the
    authoritative cycle_start_date (previous release's Code Freeze), derive:
    days_into_phase, days_left_in_phase, fraction_through_phase (0.0-1.0),
    the phase start/end boundaries, and the next upcoming freeze (name + date).

    All date-derived fields are None when the relevant boundary date is
    unavailable (missing/unparseable), so callers degrade gracefully.
    """
    if today is None:
        today = datetime.now(UTC).date()

    def _parse(value: str | None) -> date | None:
        if not value:
            return None
        try:
            return date.fromisoformat(value)
        except (ValueError, TypeError):
            return None

    ef = _parse(deadlines.get("enhancement_freeze"))
    cf = _parse(deadlines.get("code_freeze"))
    ga = _parse(deadlines.get("ga"))
    cs = _parse(cycle_start_date)

    # (phase_start, phase_end, human-readable name of the freeze that ends it)
    boundaries: dict[str, tuple[date | None, date | None, str | None]] = {
        "design": (cs, ef, "VEP Freeze"),
        "development": (ef, cf, "Code Freeze"),
        "stabilization": (cf, ga, "GA"),
        "post_release": (ga, None, None),
    }
    start, end, next_freeze_name = boundaries.get(phase, (None, None, None))

    detail: dict[str, Any] = {
        "phase": phase,
        "phase_start": start.isoformat() if start else None,
        "phase_end": end.isoformat() if end else None,
        "days_into_phase": (today - start).days if start else None,
        "days_left_in_phase": (end - today).days if end else None,
        "fraction_through_phase": None,
        "next_freeze": None,
    }

    if start and end and end > start:
        elapsed_days = (today - start).days
        total_days = (end - start).days
        detail["fraction_through_phase"] = round(min(max(elapsed_days / total_days, 0.0), 1.0), 3)

    if next_freeze_name and end:
        detail["next_freeze"] = {"name": next_freeze_name, "date": end.isoformat()}

    log(f"Phase detail computed: {detail}", node="indexer")
    return detail

def compute_veps_missing_prs(
    project_board_items: dict[int, dict[str, Any]],
    vep_to_pr_mappings: dict[str, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """Find tracked VEPs that have no implementation PRs.

    VEPs with status "Tracked" or "At risk" should have implementation PRs.
    This function identifies VEPs on the project board that are missing PRs.

    Prioritizes board data (impl_prs from issue body/fields) over label-based
    VEP-to-PR mappings for more accurate tracking.

    Args:
        project_board_items: Dict mapping issue number to board item data
            (includes impl_prs field if parsed from board)
        vep_to_pr_mappings: Dict mapping VEP number (string) to list of PRs
            (from label-based matching as fallback)

    Returns:
        List of VEPs that are tracked but have no implementation PRs
    """
    missing = []
    for issue_num, item in project_board_items.items():
        if not isinstance(item, dict):
            continue

        fields = item.get("fields", {})
        status = fields.get("Status", "")

        # Only check VEPs that are actively tracked
        if status in ["Tracked", "At risk"]:
            # Check board data first (impl_prs from issue body/fields)
            board_impl_prs = item.get("impl_prs", [])
            has_impl_prs = len(board_impl_prs) > 0

            # Fallback to label-based mappings if no board data
            if not has_impl_prs:
                vep_num = str(issue_num)
                label_prs = vep_to_pr_mappings.get(vep_num, [])
                has_impl_prs = len(label_prs) > 0

            # VEP is missing PRs if neither source has any
            if not has_impl_prs:
                missing.append({
                    "issue_number": issue_num,
                    "title": item.get("title"),
                    "status": status,
                    "url": item.get("url"),
                    "priority": fields.get("Priority"),
                })

    log(f"Found {len(missing)} tracked VEPs without implementation PRs", node="indexer")
    return missing


def create_indexed_context(days_back: int | None = 365, cache_max_age_minutes: int = 60) -> dict[str, Any]:
    """Create a comprehensive indexed context for VEP discovery.
    
    This pre-fetches key information so the LLM has a complete picture
    of what exists before starting discovery. Results are cached to avoid
    re-indexing on every run.
    
    Args:
        days_back: Only include issues/PRs from last N days (None = all items)
                   Default 365 days to avoid overwhelming context
        cache_max_age_minutes: Maximum age of cache in minutes before regenerating (default: 60)
    
    Returns:
        Dict with indexed information:
        - release_info: Current release and schedule
        - enhancements_readme: README.md content with VEP process documentation
        - issues_index: List of issues in enhancements repo
        - prs_index: List of PRs in kubevirt repo
        - vep_files_index: List of VEP files in veps/ directory
        - board_veps: VEPs from GitHub Project V2 board with all fields
        - vep_to_pr_mappings: Pre-computed VEP number to implementation PR mappings
        - approved_vep_prs: PRs with 'approved-vep' label
        - index_completeness: INDEX_INCOMPLETE signals, empty when every listing is complete
    """
    # Try to load from cache first
    cached_context = _load_cached_index(CACHE_FILE, cache_max_age_minutes)
    if cached_context is not None:
        # Verify cache has expected structure
        if all(key in cached_context for key in INDEX_CACHE_REQUIRED_KEYS):
            # Cache is valid and fresh
            log(f"Using cached indexed context (days_back={cached_context.get('days_back', 'unknown')})", node="indexer")
            return cached_context
        else:
            log("Cache file missing required keys, will regenerate", node="indexer", level="WARNING")
    
    # Cache miss or expired - create new index
    log(f"Creating indexed context for VEP discovery (days_back={days_back}, cache_max_age_minutes={cache_max_age_minutes})", node="indexer")

    # First fetch release info to get version for project board lookup
    release_info = index_release_schedule()
    release_version = release_info.get("current_release") if release_info else None

    # Compute PR lookback: ~30 days before enhancement freeze (start of dev cycle)
    # This covers the full development window without fetching years of old PRs
    pr_days_back = 365  # Default: 1 year
    if release_info:
        deadlines = release_info.get("release_deadlines", {})
        ef_str = deadlines.get("enhancement_freeze")
        if ef_str:
            try:
                ef_date = datetime.fromisoformat(ef_str)
                if ef_date.tzinfo is None:
                    ef_date = ef_date.replace(tzinfo=UTC)
                days_since_ef = (datetime.now(UTC) - ef_date).days
                # 30 days before EF + time since EF
                pr_days_back = max(days_since_ef + 30, 90)  # At least 90 days
                log(f"PR lookback: {pr_days_back} days (EF was {days_since_ef} days ago)", node="indexer")
            except (ValueError, AttributeError):
                pass

    # Collected by the fetchers below: a short listing (fewer items than the
    # API's own total) must surface as an INDEX_INCOMPLETE warning and one
    # general alert, not silently shrink the index the analysis trusts.
    index_completeness: list[str] = []

    prs_index = index_kubevirt_prs(days_back=pr_days_back, completeness=index_completeness)

    # Also search for kubevirt PRs referencing VEP issues via GitHub search API
    # list_pull_requests may not return full PR bodies, so search is more reliable
    # for finding PRs that reference enhancements tracking issues
    search_prs = _search_kubevirt_prs_referencing_veps(completeness=index_completeness)
    if search_prs:
        existing_pr_nums = {pr.get("number") for pr in prs_index if isinstance(pr, dict)}
        new_count = 0
        updated_count = 0
        for pr in search_prs:
            pr_num = pr.get("number")
            if pr_num not in existing_pr_nums:
                prs_index.append(pr)
                existing_pr_nums.add(pr_num)
                new_count += 1
            else:
                # Update existing entry with vep_issue_number/merged if missing
                for existing in prs_index:
                    if isinstance(existing, dict) and existing.get("number") == pr_num:
                        if not existing.get("vep_issue_number") and pr.get("vep_issue_number"):
                            existing["vep_issue_number"] = pr["vep_issue_number"]
                            updated_count += 1
                        if not existing.get("vep_issue_candidates") and pr.get("vep_issue_candidates"):
                            existing["vep_issue_candidates"] = pr["vep_issue_candidates"]
                        if not existing.get("merged") and pr.get("merged"):
                            existing["merged"] = pr["merged"]
                            existing["state"] = "merged"
                        if not existing.get("merged_at") and pr.get("merged_at"):
                            existing["merged_at"] = pr["merged_at"]
                        break
        log(f"Search merge: {new_count} new PRs added, {updated_count} existing PRs updated with VEP issue numbers", node="indexer")

    # Get ALL enhancements PRs (proposal PRs can be very old - VEPs exist for years)
    # Don't filter by date for proposal PRs
    enhancements_prs = index_enhancements_prs(days_back=None, completeness=index_completeness)

    # Fetch project board items and VEP-to-PR mappings (needed for compute_veps_missing_prs)
    project_board_items = index_project_board_items(version=release_version)
    vep_to_pr_mappings = index_vep_pr_mappings(prs_index=prs_index)
    issues_index = index_enhancements_issues(days_back=days_back, completeness=index_completeness)

    # Enrichment must cover every open PR the finished index attributes: the
    # per-listing passes ran before the search merge and before reciprocity
    # attribution, so PRs that only became attributable now would otherwise
    # carry no turn facts (see _enrich_attributed_prs).
    _enrich_attributed_prs(prs_index, enhancements_prs, project_board_items, issues_index)

    indexed_context = {
        "release_info": release_info,
        "current_release": release_version,
        "enhancements_readme": index_enhancements_readme(),
        "issues_index": issues_index,
        "prs_index": prs_index,
        "enhancements_prs": enhancements_prs,
        "vep_files_index": index_vep_files(),
        # Board data with impl_prs (source-of-truth for targeted VEPs)
        "board_veps": project_board_items,
        # Pre-computed VEP-to-PR mappings
        "vep_to_pr_mappings": vep_to_pr_mappings,
        # PRs with approved-vep label
        "approved_vep_prs": index_approved_vep_prs(prs_index=prs_index),
        # VEPs that are tracked but have no implementation PRs
        "veps_missing_prs": compute_veps_missing_prs(project_board_items, vep_to_pr_mappings),
        # INDEX_INCOMPLETE signals from the fetchers (empty when complete)
        "index_completeness": index_completeness,
        "indexed_at": datetime.now(UTC).isoformat(),
        "days_back": days_back,
    }
    indexed_context["release_phase"] = release_info.get("release_phase", "unknown") if release_info else "unknown"
    indexed_context["release_deadlines"] = release_info.get("release_deadlines", {}) if release_info else {}
    indexed_context["previous_release"] = release_info.get("previous_release") if release_info else None
    indexed_context["previous_release_code_freeze"] = release_info.get("previous_release_code_freeze") if release_info else None

    # Compute cycle_start_date. The current cycle opens when the *previous*
    # release hits Code Freeze (master reopens for the next release), so the
    # previous release's Code Freeze is the authoritative boundary. The earliest
    # schedule date is a poor proxy - it picks up unrelated rows (e.g. Kubernetes
    # dependency dates) that predate the real cycle start - so it is only a
    # fallback when the previous Code Freeze is unavailable.
    cycle_start_date = None
    deadlines = indexed_context.get("release_deadlines", {})
    prev_cf = indexed_context.get("previous_release_code_freeze")
    if prev_cf:
        try:
            cycle_start_date = date.fromisoformat(prev_cf).isoformat()
            log(f"Cycle start date from previous release code freeze: {cycle_start_date}", node="indexer")
        except (ValueError, TypeError):
            log("Could not parse previous_release_code_freeze for cycle_start_date", node="indexer", level="WARNING")
    if not cycle_start_date:
        cycle_start_from_schedule = deadlines.get("cycle_start")
        if cycle_start_from_schedule:
            cycle_start_date = cycle_start_from_schedule
            log(f"Cycle start date fallback from earliest schedule date: {cycle_start_date}", node="indexer", level="WARNING")
        else:
            log("No cycle_start_date available: no previous CF and no schedule dates", node="indexer", level="WARNING")
    indexed_context["cycle_start_date"] = cycle_start_date
    indexed_context["phase_detail"] = compute_phase_detail(
        indexed_context["release_phase"],
        indexed_context["release_deadlines"],
        cycle_start_date,
    )

    # Log summary
    release = release_version if release_version else "unknown"
    readme_available = "yes" if indexed_context["enhancements_readme"] else "no"
    issues_count = len(indexed_context["issues_index"])
    prs_count = len(indexed_context["prs_index"])
    enhancements_prs_count = len(indexed_context["enhancements_prs"])
    vep_files_count = len(indexed_context["vep_files_index"])
    board_items_count = len(indexed_context["board_veps"])
    vep_pr_mappings_count = len(indexed_context["vep_to_pr_mappings"])
    approved_vep_prs_count = len(indexed_context["approved_vep_prs"])
    veps_missing_prs_count = len(indexed_context["veps_missing_prs"])
    phase = indexed_context["release_phase"]
    deadlines = indexed_context["release_deadlines"]

    log(f"Indexed context created: release={release}, readme={readme_available}, issues={issues_count}, prs={prs_count}, enhancements_prs={enhancements_prs_count}, vep_files={vep_files_count}, phase={phase}, deadlines={deadlines}", node="indexer")
    log(f"  - Project board items: {board_items_count}, VEP-to-PR mappings: {vep_pr_mappings_count}, approved-vep PRs: {approved_vep_prs_count}, VEPs missing PRs: {veps_missing_prs_count}", node="indexer")

    # Diagnostic: log issues excluded as non-VEP related
    all_issues = indexed_context["issues_index"]
    vep_related_count = sum(1 for i in all_issues if i.get("is_vep_related", False))
    non_vep_count = issues_count - vep_related_count
    log(f"  - VEP-related issues: {vep_related_count}, excluded as non-VEP: {non_vep_count}", node="indexer")

    if non_vep_count > 0:
        excluded_issues = [i for i in all_issues if not i.get("is_vep_related", False)]
        excluded_titles = [f"#{i.get('number')}: {i.get('title', 'untitled')[:50]}" for i in excluded_issues[:10]]
        log(f"  - Excluded issues (first 10): {', '.join(excluded_titles)}", node="indexer", level="DEBUG")

    # Save to cache
    _save_cached_index(CACHE_FILE, indexed_context)
    
    # Extract VEP numbers from issues and match them to files
    # This helps identify VEPs that only exist as issues (no file yet)
    vep_related_issues = [i for i in indexed_context.get("issues_index", []) if i.get("is_vep_related", False)]
    vep_files_index = indexed_context.get("vep_files_index", [])
    
    # Extract VEP numbers from issues
    vep_numbers_from_issues = set()
    for issue in vep_related_issues:
        title = issue.get("title", "")
        body = issue.get("body_preview", "")
        # Try to extract VEP number from title/body
        vep_patterns = [
            r'VEP\s*#?\s*(\d+)',
            r'VEP-(\d+)',
            r'vep\s*#?\s*(\d+)',
            r'vep-(\d+)',
        ]
        for pattern in vep_patterns:
            match = re.search(pattern, title + " " + body, re.IGNORECASE)
            if match:
                vep_num = match.group(1)
                vep_numbers_from_issues.add(int(vep_num))
                break
    
    # Extract VEP numbers from files
    vep_numbers_from_files = set()
    vep_numbers_from_files_formatted = []
    for vep_file in vep_files_index:
        vep_number = vep_file.get("vep_number", "")
        # Extract numeric part from vep_number (e.g., "vep-0176" -> 176)
        match = re.search(r'vep-(\d+)', vep_number, re.IGNORECASE)
        if match:
            vep_num = int(match.group(1))
            vep_numbers_from_files.add(vep_num)
            vep_numbers_from_files_formatted.append(f"vep-{vep_num:04d}")
    
    # Find VEPs that exist only as issues (no file)
    vep_numbers_only_in_issues = vep_numbers_from_issues - vep_numbers_from_files
    
    log(f"  - VEP-related issues: {len(vep_related_issues)}", node="indexer")
    log(f"  - VEP files with content: {sum(1 for f in vep_files_index if f.get('content'))}", node="indexer")
    log(f"  - VEP files without content (errors): {sum(1 for f in vep_files_index if not f.get('content'))}", node="indexer")
    log(f"  - Unique VEP numbers from issues: {len(vep_numbers_from_issues)}", node="indexer")
    log(f"  - Unique VEP numbers from files: {len(vep_numbers_from_files)}", node="indexer")
    if vep_numbers_from_files_formatted:
        log(f"  - VEP numbers found in files: {', '.join(sorted(vep_numbers_from_files_formatted))}", node="indexer")
    if vep_numbers_only_in_issues:
        log(f"  - VEPs only in issues (no file): {sorted(vep_numbers_only_in_issues)}", node="indexer")
    
    # DEBUG: Print all indexed VEP files and issues, then exit (only if debug mode is enabled)
    import os
    debug_mode = os.environ.get("DEBUG_MODE")
    if debug_mode == "discover-veps":
        import sys
        vep_related_issues = [issue for issue in indexed_context["issues_index"] if issue.get("is_vep_related", False)]
        
        log("\n" + "="*80, node="indexer", level="INFO")
        log("DEBUG: Indexed Context Summary", node="indexer", level="INFO")
        log("="*80, node="indexer", level="INFO")
        log(f"Release: {release}", node="indexer", level="INFO")
        log(f"VEP Files: {vep_files_count}", node="indexer", level="INFO")
        log(f"Total Issues: {issues_count} ({len(vep_related_issues)} VEP-related)", node="indexer", level="INFO")
        log(f"PRs: {prs_count}", node="indexer", level="INFO")
        log("\n" + "-"*80, node="indexer", level="INFO")
        log(f"VEP Files ({vep_files_count}):", node="indexer", level="INFO")
        log("-"*80, node="indexer", level="INFO")
        for i, vep_file in enumerate(indexed_context["vep_files_index"], 1):
            filename = vep_file.get("filename", "N/A")
            vep_number = vep_file.get("vep_number", "N/A")
            has_content = "✓" if vep_file.get("content") else "✗"
            log(f"{i:2d}. {has_content} {filename:40s} | VEP: {vep_number}", node="indexer", level="INFO")
        
        log("\n" + "-"*80, node="indexer", level="INFO")
        log(f"VEP-Related Issues ({len(vep_related_issues)}):", node="indexer", level="INFO")
        log("-"*80, node="indexer", level="INFO")
        for i, issue in enumerate(vep_related_issues, 1):
            issue_num = issue.get("number", "N/A")
            issue_title = issue.get("title", "N/A")[:50]
            issue_state = issue.get("state", "N/A")
            # Convert issue_num to string if it's an integer
            issue_num_str = str(issue_num) if isinstance(issue_num, int) else issue_num
            log(f"{i:2d}. [{issue_state:6s}] #{issue_num_str:6s} | {issue_title}", node="indexer", level="INFO")
        
        log("="*80, node="indexer", level="INFO")
        log("\nExiting for debug purposes...", node="indexer", level="INFO")
        sys.exit(0)
    
    return indexed_context
