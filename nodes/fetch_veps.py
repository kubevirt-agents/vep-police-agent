"""VEP discovery node - fetches VEPs from indexed context.

Constructs VEPInfo objects directly from indexed data (board_veps, issues, files)
without using LLM, making it fast, reliable, and not subject to token limits.

Also computes the tracker-scope signals in code: the scope class (out /
committed / declared / undeclared) from owner statements, the board Status and
the tracker body, plus the pending-ask (ping) detection on the tracker
comments. Owner intent for a release often lives only in those comments, and
the audit showed treating every board item as committed work produces false
alarms.

Also computes the Code-Freeze merge policy in code: during the freeze
window (Code Freeze to the schedule's Code Thaw) only impl PRs on a merge
route may merge - approved-vep or a critical bugfix - so the window
(schedule phase math) and each open impl PR's route (labels) are facts the
analysis reads instead of guessing.

Also relates VEPs to each other in code (services.related_veps): a child
waiting on a stalled parent, or a design shared across trackers, is only
visible across VEPs.
"""

import re
from datetime import UTC, date, datetime
from typing import Any, Literal

from config import get_release_team_logins
from config.config import (
    AGENT_BOARD_FIELDS,
    DEFAULT_RELEASE,
    ENHANCEMENTS_APPROVER_LOGINS,
    KNOWN_SIGS,
)
from services.attribution import (
    extract_tracking_issue,
    known_tracker_numbers,
    resolve_index_ownership,
    resolve_proposal_pr_ownership,
)
from services.indexer import _parse_iso_datetime, create_indexed_context, is_bot_login
from services.related_veps import build_relations
from services.release_membership import (
    ReleaseBoundary,
    classify_prs_by_release,
    release_boundary,
)
from services.urgency import days_to_next_freeze as _days_to_next_freeze
from services.utils import log
from state import (
    PRInfo,
    RelatedVEP,
    VEPActivity,
    VEPComment,
    VEPCompliance,
    VEPInfo,
    VEPMilestone,
    VEPPing,
    VEPPostFreeze,
    VEPState,
)


def _extract_vep_number_from_text(text: str) -> str | None:
    """Extract VEP number from text (e.g., 'VEP 176' -> 'vep-0176')."""
    if not text:
        return None
    match = re.search(r'vep[- ]?(\d+)', text, re.IGNORECASE)
    if match:
        return f"vep-{int(match.group(1)):04d}"
    return None


def _parse_owner_from_issue(issue: dict[str, Any]) -> str:
    """Extract owner from issue (assignee > author > 'unknown')."""
    # Priority: assignee > author
    assignee = issue.get("assignee")
    if assignee and isinstance(assignee, dict):
        return assignee.get("login", "unknown")

    author = issue.get("author")
    if author and isinstance(author, dict):
        return author.get("login", "unknown")

    return "unknown"


def _parse_sig_from_labels(labels: list[str]) -> str:
    """Extract SIG from labels (sig/compute, sig/network, sig/storage)."""
    for label in labels:
        if label.startswith("sig/"):
            sig = label.split("/", 1)[1]
            if sig in KNOWN_SIGS:
                return sig
    return "unknown"


def _parse_target_release_from_file(vep_file_content: str) -> str | None:
    """Extract target release from VEP file content."""
    if not vep_file_content:
        return None

    # Look for patterns like:
    # - Release: v1.8
    # - Target Release: v1.8
    # - targetRelease: v1.8
    # - This VEP targets alpha for version: 1.8 (kubevirt/enhancements#212 format)
    patterns = [
        r'targets\s+\w+\s+for\s+version:\s*v?([\d.]+)',
        r'target[- ]?release:\s*v?([\d.]+)',
        r'release:\s*v?([\d.]+)',
    ]

    for pattern in patterns:
        match = re.search(pattern, vep_file_content, re.IGNORECASE | re.MULTILINE)
        if match:
            version = match.group(1)
            # Normalize to v1.8 format
            return f"v{version}" if not version.startswith('v') else version

    return None


# ---- Tracker-scope signals (comments, scope, pending ask) ----

_STAGE_ORDER = {"Alpha": 1, "Beta": 2, "Stable": 3}
# "GA" is the tracker-body wording for the board's "Stable" stage.
_STAGE_ALIASES = {"ga": "Stable"}

_MENTION_RE = re.compile(r"@([A-Za-z0-9][A-Za-z0-9-]*)")
# The unnumbered tracker title form ("VEP: <idea>", "VEP - <idea>"):
# off-template trackers (#309, #457) name no number and carry no label.
_UNNUMBERED_VEP_TITLE = re.compile(r"VEP\s*[-:]", re.IGNORECASE)

# An ask referring to the release in force without naming its version.
_GENERIC_RELEASE_RE = re.compile(r"\b(?:this|current|upcoming)\s+(?:release|cycle)\b",
                                 re.IGNORECASE)

# Owner phrases that decline the current release. Checked before the
# commitment patterns so a mixed statement reads as a decline.
_DECLINE_PATTERNS = [
    re.compile(r"\bno\s+(?:immediate\s+|current\s+|other\s+|new\s+)?"
               r"(?:plans|work|development|activity)\b", re.IGNORECASE),
    re.compile(r"\bnot\s+(?:planning|planned|targeting|working|intending)\b",
               re.IGNORECASE),
    re.compile(r"\bnothing\s+(?:else|new|planned|more|further|pending)\b",
               re.IGNORECASE),
    re.compile(r"\b(?:leave|leaving|leaves|stays?|staying|remain|remaining)\s+"
               r"(?:it|this|that)?\s*(?:in|at|as)?\s*(?:alpha|beta|stable|ga)\b",
               re.IGNORECASE),
    # "do not have any plans" declines; "do not have permissions" (the usual
    # tracker-permissions complaint) must not.
    re.compile(r"\bdo(?:es)?\s?n[o']t\s+(?:plan\b|have\s+(?:any\s+|current\s+|"
               r"further\s+)?plans\b)", re.IGNORECASE),
    re.compile(r"\bdrop(?:ping|ped)?\s+(?:it|this|that)\b", re.IGNORECASE),
]

# Owner phrases that commit work to the current release. "We will come back
# to it next release" is deliberately absent: without a concrete stage or
# plan it is aspirational, and the audit treats such trackers as unconfirmed.
_COMMIT_PATTERNS = [
    re.compile(r"\bwill\s+(?:be|land|graduate|ship|target|go)\s+"
               r"(?:to\s+|in\s+|for\s+)?(?:alpha|beta|stable|ga)\b", re.IGNORECASE),
    re.compile(r"\b(?:re-?)?targets?d?\s*(?:ing|ed)?\s*(?:for|to|in|at)?\s*"
               r"(?:alpha|beta|stable|ga)\b", re.IGNORECASE),
    re.compile(r"\bdeferr?\w*\s+(?:[a-z]+\s+){0,2}?to\s+(?:alpha|beta|stable|ga)\b",
               re.IGNORECASE),
    re.compile(r"\bplan(?:s|ned|ning)?\s+(?:for|is)\b[^!?\n]{0,80}"
               r"\b(?:alpha|beta|stable|ga)\b", re.IGNORECASE),
    re.compile(r"\bplans?\s+to\s+(?:graduate|land|implement|work|target|ship|add|"
               r"include|deliver|address|open)\b", re.IGNORECASE),
    re.compile(r"\b(?:tracked|tracking)\s+for\b", re.IGNORECASE),
    re.compile(r"\baim(?:ing|ed)?\s+(?:for|at|to)\b", re.IGNORECASE),
    re.compile(r"\b(?:yes|yeah|yep)\b", re.IGNORECASE),
]

# An owner hands the question to someone else only through an explicit cue -
# a bare @-mention (a reviewer cc'd in a complaint) is not a hand-off.
_DEFERRAL_CUES = [
    re.compile(r"\b(?:please\s+)?ask\s+@([A-Za-z0-9][A-Za-z0-9-]*)", re.IGNORECASE),
    re.compile(r"@([A-Za-z0-9][A-Za-z0-9-]*)\s+knows?\s+better", re.IGNORECASE),
    re.compile(r"@([A-Za-z0-9][A-Za-z0-9-]*)\s+can\s+answer", re.IGNORECASE),
]


def _unquoted(text: str) -> str:
    """Text without GitHub '>'-quoted reply lines: quoted words belong to
    the parent comment, not to the author of the reply."""
    if not text:
        return ""
    return "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith(">")
    )


def _mentions(text: str) -> set[str]:
    """Logins @-mentioned in text, ignoring quoted reply blocks."""
    return {m.group(1).lower() for m in _MENTION_RE.finditer(_unquoted(text))}


def _is_slash_only(body: str) -> bool:
    """Whether every non-empty line of the body is a slash command."""
    lines = [line for line in (body or "").splitlines() if line.strip()]
    return not lines or all(line.lstrip().startswith("/") for line in lines)


def _filter_human_comments(raw_comments: list[dict[str, Any]] | None) -> list[VEPComment]:
    """Keep the tracker comments a human actually wrote.

    Bot comments (lifecycle stale notices, CI) and slash-command-only
    comments are not discussion: they neither state owner intent nor answer
    a pending ask.
    """
    kept: list[VEPComment] = []
    for raw in raw_comments or []:
        if not isinstance(raw, dict):
            continue
        author = raw.get("author")
        if not author or is_bot_login(author):
            continue
        body = raw.get("body") or ""
        if _is_slash_only(body):
            continue
        created_at = _parse_iso_datetime(raw.get("created_at"))
        if created_at is None:
            continue
        kept.append(VEPComment(author=author, created_at=created_at, body=body))
    return kept


def _valid_askers(current_release: str | None) -> set[str]:
    """Logins whose tracker comments can put a pending ask on the owner."""
    askers = {login.lower() for login in get_release_team_logins(current_release)}
    askers.update(login.lower() for login in ENHANCEMENTS_APPROVER_LOGINS)
    return askers


def _mentions_release(body: str, current_release: str | None) -> bool:
    if not current_release:
        return False
    version = re.escape(current_release.lstrip("v"))
    return re.search(rf"\bv?{version}\b", _unquoted(body or "")) is not None


def _refers_to_release(body: str) -> bool:
    """Whether the text refers to the release in force when it was written
    ("this release", "current release", "this cycle", "upcoming release")
    without naming a version. Only meaningful inside the current cycle."""
    return _GENERIC_RELEASE_RE.search(_unquoted(body or "")) is not None


def _detect_pending_ping(
    statements: list[VEPComment],
    owner_logins: set[str],
    askers: set[str],
    now: datetime,
) -> VEPPing | None:
    """The newest unanswered ask to the owner, if any.

    An ask is a comment by a release-team member or enhancements approver
    that @-mentions the owner. A later human comment by anyone the ask
    @-mentions, or by any assignee, answers it; slash commands, bots and
    label changes do not.
    """
    owners = {login.lower() for login in owner_logins if login}
    for ask in reversed(statements):
        if (ask.author or "").lower() not in askers:
            continue
        ask_mentions = _mentions(ask.body)
        mentioned_owners = ask_mentions & owners
        if not mentioned_owners:
            continue
        answered = any(
            (comment.author or "").lower() in ask_mentions | owners
            and comment.created_at > ask.created_at
            for comment in statements
        )
        if not answered:
            return VEPPing(
                asked_by=ask.author or "unknown",
                asked_at=ask.created_at,
                days_unanswered=(now - ask.created_at).days,
                mentions=sorted(mentioned_owners),
            )
    return None


def _statement_intent(body: str, current_release: str | None = None) -> str | None:
    """'out' when the statement declines this release, 'committed' when it
    commits work to it, None when it matches neither. Only the author's own
    words count - quoted reply text does not. Promising updates for the
    current release commits it; the same words for another release do not."""
    unquoted = _unquoted(body)
    if any(p.search(unquoted) for p in _DECLINE_PATTERNS):
        return "out"
    if current_release:
        version = re.escape(current_release.lstrip("v"))
        if re.search(rf"\bupdates?\s+for\s+v?{version}\b", unquoted, re.IGNORECASE):
            return "committed"
    if any(p.search(unquoted) for p in _COMMIT_PATTERNS):
        return "committed"
    return None


def _classify_owner_intent(
    statements: list[VEPComment],
    owner_logins: set[str],
    askers: set[str],
    current_release: str | None,
    cycle_start: datetime | None = None,
) -> tuple[str, VEPComment] | None:
    """The owner's newest recognizable release-intent statement, if any.

    Owner voices start as the assignees and author. An owner hands the
    question to someone else only through an explicit deferral cue
    ("please ask @x", "@x knows better"), and never back to the asker
    being replied to; a bare @-mention does not delegate. A statement only
    counts when it is tied to the current release: it names the release,
    answers an ask that does, or answers a current-cycle ask that refers to
    the release generically - after the previous release is cut, "this
    release" pings ask about this release. A cycle-window ask with no
    release reference (a close/complete check) never ties.
    """
    owners = {login.lower() for login in owner_logins if login}
    release_asks = [
        idx for idx, st in enumerate(statements)
        if (st.author or "").lower() in askers
        and _mentions(st.body) & owners
        and (_mentions_release(st.body, current_release)
             or (cycle_start is not None and st.created_at > cycle_start
                 and _refers_to_release(st.body)))
    ]
    voices = set(owners)
    replied_to_asker: str | None = None
    best: tuple[str, VEPComment] | None = None
    for idx, statement in enumerate(statements):
        author = (statement.author or "").lower()
        if author in askers and _mentions(statement.body) & owners:
            replied_to_asker = author
        if author not in voices:
            continue
        for cue in _DEFERRAL_CUES:
            for delegated in cue.findall(_unquoted(statement.body)):
                delegated = delegated.lower()
                if delegated != author and delegated != replied_to_asker:
                    voices.add(delegated)
        if not (_mentions_release(statement.body, current_release)
                or any(ask_idx < idx for ask_idx in release_asks)):
            continue
        intent = _statement_intent(statement.body, current_release)
        if intent:
            best = (intent, statement)
    return best


def _normalise_stage(word: str) -> str:
    return _STAGE_ALIASES.get(word.lower(), word.capitalize())


def _stage_rank(stage: str) -> int:
    return _STAGE_ORDER.get(stage, 0)


def _version_matches(body_version: str, current_release: str | None) -> bool:
    """Whether a body version string names the current release.

    Handles the template's variants: '1.11', 'v1.11' and 'v1.11.0'.
    """
    if not current_release:
        return False
    try:
        target = tuple(int(part) for part in current_release.lstrip("v").split(".")[:2])
        found = tuple(int(part) for part in body_version.lstrip("v").split(".")[:2])
    except ValueError:
        return False
    return found == target


def _checkbox_stage(line: str) -> tuple[bool, str] | None:
    """(checked, stage) for a timeline checkbox line, else None.

    Post-GA cleanup sections are not graduation stages and are skipped.
    """
    match = re.search(r"\[([ xX])\]\s*([A-Za-z][A-Za-z -]{1,20})", line)
    if not match:
        return None
    stage_text = match.group(2).strip().lower()
    if stage_text.startswith("post"):
        return None
    word_match = re.match(r"(alpha|beta|stable|ga)\b", stage_text)
    if not word_match:
        return None
    return match.group(1).lower() == "x", _normalise_stage(word_match.group(1))


def _body_declared_stage(body: str | None, current_release: str | None) -> tuple[str | None, bool]:
    """The stage the tracker body targets for the current release.

    Returns (stage, credible). A declaration is not credible when the stage
    needs a predecessor that the body does not show as landed: no checked
    off earlier stage (merged implementation PRs also make a timeline
    credible and are considered by the caller).

    Both template forms are read: '<Stage> release target (x.y): 1.11' and
    the checkbox line '[ ] GA (v1.11.0)'.
    """
    if not body or not current_release:
        return None, False

    declared: str | None = None
    for line in body.splitlines():
        if "release target" not in line.lower():
            continue
        stage_match = re.search(r"\b(alpha|beta|stable|ga)\b", line, re.IGNORECASE)
        version_match = re.search(r"v?(\d+\.\d+(?:\.\d+)?)", line)
        if stage_match and version_match and _version_matches(version_match.group(1), current_release):
            declared = _normalise_stage(stage_match.group(1))
            break
    if declared is None:
        for line in body.splitlines():
            version_match = re.search(r"\(\s*(v?\d+\.\d+(?:\.\d+)?)", line)
            if not version_match or not _version_matches(version_match.group(1), current_release):
                continue
            box = _checkbox_stage(line)
            if box:
                declared = box[1]
                break
    if declared is None:
        return None, False

    credible = declared == "Alpha" or any(
        checked and _stage_rank(stage) < _stage_rank(declared)
        for checked, stage in filter(None, map(_checkbox_stage, body.splitlines()))
    )
    return declared, credible


def _body_shipped_stage(body: str | None) -> str | None:
    """The highest stage whose timeline checkbox is checked off."""
    if not body:
        return None
    shipped: str | None = None
    for line in body.splitlines():
        box = _checkbox_stage(line)
        if box and box[0] and (shipped is None or _stage_rank(box[1]) > _stage_rank(shipped)):
            shipped = box[1]
    return shipped


def _resolve_target_stage(
    board_stage: str | None,
    intent_statement: VEPComment | None,
    body_stage: str | None,
) -> str:
    """The stage this cycle targets: board field, then owner statement,
    then the tracker body's declaration; 'unknown' when none names it."""
    if board_stage in ("Alpha", "Beta", "Stable", "Deprecation/Removal"):
        return board_stage
    if intent_statement is not None:
        stage_word = re.search(r"\b(alpha|beta|stable|ga)\b", intent_statement.body, re.IGNORECASE)
        if stage_word:
            return _normalise_stage(stage_word.group(1))
    if body_stage:
        return body_stage
    return "unknown"


def _shipped_with_nothing_new(
    vep: VEPInfo,
    body: str,
    boundary: ReleaseBoundary | None,
    open_proposal_count: int,
) -> str | None:
    """Why the VEP is out of scope by having already shipped, else None.

    The feature's highest checked-off stage reached its target (GA counts
    for any target), and nothing new is open: no open implementation PR, no
    open proposal PR, and no implementation PR that is current-release work.
    """
    shipped_stage = _body_shipped_stage(body)
    if shipped_stage is None:
        return None
    target = vep.resolved_target_stage
    reached_target = (
        shipped_stage == "Stable"
        or (target in _STAGE_ORDER and _stage_rank(shipped_stage) >= _stage_rank(target))
    )
    if not reached_target:
        return None
    if open_proposal_count > 0:
        return None
    current_release_prs, _ = classify_prs_by_release(vep.implementation_prs, boundary)
    if current_release_prs:
        return None
    return f"the {shipped_stage} stage already shipped with nothing new open"


def _compute_scope(
    vep: VEPInfo,
    owner_logins: set[str],
    askers: set[str],
    current_release: str | None,
    boundary: ReleaseBoundary | None,
    open_proposal_count: int,
) -> tuple[str, str]:
    """The VEP's scope class and a one-line reason.

    Precedence: a closed tracker and the owner's own statement are hard
    facts; then a stage that already shipped with nothing new open; then
    the board Status; then the tracker body's declaration.
    """
    status = vep.current_milestone.status
    if vep.status == "closed":
        return "out", "tracking issue is closed"
    if status in ("Removed from Milestone", "Complete"):
        # Unreachable through fetch_veps (those items are skipped at
        # discovery) - kept so every Status the board defines has a scope.
        return "out", f"board Status is {status}"

    intent = _classify_owner_intent(
        vep.owner_statements, owner_logins, askers, current_release,
        boundary.cutoff if boundary else None)
    if intent is not None:
        verdict, statement = intent
        when = statement.created_at.date().isoformat()
        if verdict == "out":
            return "out", f"owner said not this release ({when})"
        return "committed", f"owner committed in a comment ({when})"

    body = (vep.board_fields or {}).get("body") or ""
    shipped = _shipped_with_nothing_new(vep, body, boundary, open_proposal_count)
    if shipped is not None:
        return "out", shipped

    if status in ("Tracked", "At risk", "Exception Required"):
        return "committed", f"board Status is {status}"
    if status == "Proposed for consideration":
        return "declared", "board Status is Proposed for consideration (owner wants this release)"

    declared, credible = _body_declared_stage(body, current_release)
    if declared is not None:
        if not credible and any(pr.state == "merged" for pr in vep.implementation_prs):
            credible = True
        if credible:
            return "declared", f"tracker body targets {declared} for this release"
        return "undeclared", (f"tracker body targets {declared} for this release "
                              "but no earlier stage has merged impl PRs")
    return "undeclared", ("no owner statement, committed Status or body target "
                          "names this release")


def _owner_silence_threshold(release_deadlines: dict[str, Any] | None, now: datetime) -> int:
    """Days of unanswered ask that mark an owner silent: 14 normally, 7 when
    within three weeks of a freeze."""
    days = _days_to_next_freeze(release_deadlines, now)
    return 7 if days is not None and days <= 21 else 14


def _owner_silent(
    pending_ping: VEPPing | None,
    release_deadlines: dict[str, Any] | None,
    now: datetime,
) -> bool:
    """No pending ask means not silent; a pending ask unanswered past the
    threshold (14 days, or 7 within three weeks of a freeze) means silent."""
    if pending_ping is None:
        return False
    return pending_ping.days_unanswered >= _owner_silence_threshold(release_deadlines, now)


def _owner_silent_band(
    silent: bool,
    release_deadlines: dict[str, Any] | None,
    now: datetime,
) -> Literal["watch", "needs_attention"] | None:
    """The attention ceiling for a silent owner, computed in code.

    "watch" normally; "needs_attention" only once the next freeze is within
    three weeks (the release team's RED window for a silent owner). None
    when the owner is not silent.
    """
    if not silent:
        return None
    days = _days_to_next_freeze(release_deadlines, now)
    return "needs_attention" if days is not None and days <= 21 else "watch"


def _owner_silent_via_change_request(
    vep: VEPInfo,
    release_deadlines: dict[str, Any] | None,
    now: datetime,
) -> bool:
    """A standing change request on an open PR of the VEP is also a pending
    ask to the owner. The PR-state derivation already treats a push after
    the request as the answer, so only the silence threshold decides here."""
    threshold = _owner_silence_threshold(release_deadlines, now)
    for prs in (vep.implementation_prs, vep.enhancement_prs):
        for pr in prs:
            if (pr.state or "").lower() != "open":
                continue
            conversation = pr.conversation or {}
            if (conversation.get("waiting_reason") == "unaddressed change request"
                    and (conversation.get("waiting_days") or 0) >= threshold):
                return True
    return False


def _in_code_freeze(release_deadlines: dict[str, Any] | None, now: datetime) -> bool:
    """True inside the Code Freeze window [Code Freeze, Code Thaw).

    The schedule's Code Thaw row ends the freeze ("merging rules back to
    normal"). A missing or unparsable thaw date leaves the window's end
    unknown - the conservative reading keeps the policy out of effect
    instead of extending the freeze on a guess, and the raw schedule dates
    still reach the analysis, so a real freeze is not invisible."""
    deadlines = release_deadlines or {}
    cf_value = deadlines.get("code_freeze")
    thaw_value = deadlines.get("code_thaw")
    if not cf_value or not thaw_value:
        return False
    try:
        cf_date = date.fromisoformat(str(cf_value)[:10])
        thaw_date = date.fromisoformat(str(thaw_value)[:10])
    except ValueError:
        return False
    return cf_date <= now.date() < thaw_date


# The freeze merge routes besides approved-vep: a critical bugfix, per the
# schedule's freeze rule (kind/bug or kind/flake together with
# priority/critical-urgent).
_BUGFIX_KIND_LABELS = ("kind/bug", "kind/flake")
_CRITICAL_PRIORITY_LABEL = "priority/critical-urgent"


def _freeze_merge_eligible(labels: list[str]) -> bool:
    """True when a PR may merge during the Code Freeze window: it
    implements an approved VEP (approved-vep) or is a critical bugfix."""
    label_set = set(labels)
    if "approved-vep" in label_set:
        return True
    return (_CRITICAL_PRIORITY_LABEL in label_set
            and any(kind in label_set for kind in _BUGFIX_KIND_LABELS))


def _apply_post_freeze_policy(
    vep: VEPInfo,
    release_deadlines: dict[str, Any] | None,
    now: datetime | None = None,
) -> None:
    """Compute the Code-Freeze merge policy for a VEP's impl PRs.

    kubevirt's freeze is selective and bounded (Code Freeze to Code Thaw):
    during it only impl PRs on a merge route may merge, so an open impl PR
    on a route is awaiting merge - never incomplete, stale by freeze
    standards, or lacking an exception. The window comes from the schedule
    and the route from the PR labels, both code-computed so the analysis
    cannot guess them. Exception grants are not computable from labels, so
    a route-less PR lands in merge_blocked and the exception check stays
    with the analysis. Only open PRs classify - a merged PR is done either
    way.
    """
    now = now or datetime.now(UTC)
    in_code_freeze = _in_code_freeze(release_deadlines, now)
    eligible: list[int] = []
    blocked: list[int] = []
    if in_code_freeze:
        for pr in vep.implementation_prs or []:
            if (pr.state or "").lower() != "open":
                continue
            target = eligible if _freeze_merge_eligible(pr.labels or []) else blocked
            target.append(pr.number)
    vep.post_freeze = VEPPostFreeze(
        in_code_freeze=in_code_freeze, merge_eligible_impl_prs=eligible,
        merge_blocked_impl_prs=blocked)


def _owner_logins(vep: VEPInfo) -> set[str]:
    """The logins whose replies speak for the VEP: assignees and author."""
    board = vep.board_fields or {}
    logins = set()
    for login in board.get("assignees") or []:
        if isinstance(login, str) and login:
            logins.add(login.lower())
    author = board.get("author")
    if isinstance(author, str) and author:
        logins.add(author.lower())
    if vep.owner and vep.owner != "unknown":
        logins.add(vep.owner.lower())
    return logins


def _apply_tracker_scope_signals(
    vep: VEPInfo,
    current_release: str | None,
    boundary: ReleaseBoundary | None,
    open_proposal_count: int,
    release_deadlines: dict[str, Any] | None,
    now: datetime | None = None,
) -> None:
    """Compute and set the tracker-scope signals on a discovered VEP."""
    now = now or datetime.now(UTC)
    owner_logins = _owner_logins(vep)
    askers = _valid_askers(current_release)
    intent = _classify_owner_intent(
        vep.owner_statements, owner_logins, askers, current_release,
        boundary.cutoff if boundary else None)
    # The target stage is resolved first: the scope's already-shipped check
    # compares the shipped stage against it.
    body = (vep.board_fields or {}).get("body") or ""
    body_stage, _ = _body_declared_stage(body, current_release)
    vep.resolved_target_stage = _resolve_target_stage(
        vep.current_milestone.target_stage,
        intent[1] if intent else None,
        body_stage,
    )
    vep.scope, vep.scope_evidence = _compute_scope(
        vep, owner_logins, askers, current_release, boundary, open_proposal_count)
    vep.pending_ping = _detect_pending_ping(vep.owner_statements, owner_logins, askers, now)
    vep.owner_silent = (
        _owner_silent(vep.pending_ping, release_deadlines, now)
        or _owner_silent_via_change_request(vep, release_deadlines, now)
    )
    vep.owner_silent_band = _owner_silent_band(vep.owner_silent, release_deadlines, now)


def _attach_related_veps(
    discovered_veps: list[VEPInfo],
    board_veps: dict[Any, dict[str, Any]],
    issues_by_number: dict[int, dict[str, Any]],
    enhancements_prs: list[dict[str, Any]],
    known_issue_numbers: set[int],
) -> None:
    """Set each VEP's related VEPs, with a snapshot of their own facts.

    Runs after the scope signals, which the snapshot carries, and before the
    --veps filter, so a related VEP left out of a subset still has a state
    line. Proposal ownership is resolved over every tracker here, not only
    this board's, so an off-board VEP's proposal still identifies it - except
    Removed from Milestone / Complete board items, which are skipped exactly
    as the summary's ownership path skips them, so an evidence line cannot
    credit a proposal to a VEP the summary table does not. Only VEP trackers
    can be related - board items, and off-board issues that carry the
    tracker label or whose title names its own number or is the unnumbered
    "VEP: <name>" form - so a discussion issue or another VEP's work item
    is never shown as one.
    """
    board_by_id: dict[int, dict[str, Any]] = {}
    for key, item in board_veps.items():
        try:
            board_by_id[int(key)] = item or {}
        except (TypeError, ValueError):
            continue
    trackers: dict[int, dict[str, Any]] = {}
    for number in known_issue_numbers:
        issue = issues_by_number.get(number) or {}
        board_item = board_by_id.get(number)
        title = (board_item or {}).get("title") or issue.get("title") or ""
        named = extract_tracking_issue(title, "")
        if board_item is None and not (
            "kind/tracker" in (issue.get("labels") or [])
            or named == number
            or (named is None and _UNNUMBERED_VEP_TITLE.match(title))
        ):
            continue
        trackers[number] = {
            "title": title,
            "body": (board_item or {}).get("body") or issue.get("body") or "",
            "parent": issue.get("parent"),
        }

    proposals = [pr for pr in enhancements_prs if isinstance(pr, dict) and pr.get("number")]
    ownership = resolve_proposal_pr_ownership(
        {number: tracker["body"] for number, tracker in trackers.items()
         if ((board_by_id.get(number) or {}).get("fields") or {}).get("Status")
         not in ("Removed from Milestone", "Complete")},
        {pr["number"]: pr.get("vep_issue_number") for pr in proposals},
        known_issues=known_issue_numbers,
        pr_candidates={pr["number"]: pr["vep_issue_candidates"]
                       for pr in proposals if pr.get("vep_issue_candidates")},
    )
    owners = {pr_num: owner for pr_num, (owner, _conflict) in ownership.items() if owner is not None}
    relations = build_relations(trackers, proposals, owners)

    discovered_by_id = {vep.tracking_issue_id: vep for vep in discovered_veps}
    for vep in discovered_veps:
        related = []
        for other_id, evidence in sorted(relations.get(vep.tracking_issue_id, {}).items()):
            other = discovered_by_id.get(other_id)
            board_item = board_by_id.get(other_id)
            state = (issues_by_number.get(other_id) or {}).get("state") or (board_item or {}).get("state")
            related.append(RelatedVEP(
                tracking_issue_id=other_id,
                title=trackers[other_id]["title"],
                evidence=evidence,
                on_board=board_item is not None,
                tracker_state=(state or "open").lower(),
                status=((board_item.get("fields") or {}).get("Status") or "unset")
                if board_item is not None else None,
                scope=other.scope if other else None,
                target_stage=other.resolved_target_stage if other else None,
            ))
        vep.related_veps = related


def _carry_previous_attention(existing_veps: list, discovered_veps: list) -> None:
    """Thread the previous cycle's computed level and LLM move onto the
    rebuilt VEPs as code-only memory.

    The analysis reads it for the move-hysteresis check (a move sticks
    only when it repeats on an unchanged computed level), and the payload
    builder strips the whole analysis dict, so it never reaches the LLM.
    """
    prior_by_id: dict[int, dict[str, Any]] = {}
    for vep in existing_veps:
        attention = (getattr(vep, "analysis", None) or {}).get("attention") or {}
        if attention.get("computed_level") or attention.get("level_move"):
            prior_by_id[vep.tracking_issue_id] = {
                "computed_level": attention.get("computed_level"),
                "level_move": attention.get("level_move"),
            }
    for vep_info in discovered_veps:
        previous = prior_by_id.get(vep_info.tracking_issue_id)
        if previous:
            vep_info.analysis = {"previous_attention": previous}


def _filter_veps(discovered_veps: list, vep_filter: list[str]) -> list:
    """Keep only the VEPs named by --veps tokens (debug subset).

    Tokens are tracking issue numbers ("491") or VEP names ("vep-0491",
    "VEP 491"). Returns the filtered list; logs what was kept so a subset
    run is visible in the logs.
    """
    filter_ids: set[int] = set()
    filter_names: set[str] = set()
    for token in vep_filter:
        token = token.strip()
        if not token:
            continue
        if token.isdigit():
            filter_ids.add(int(token))
            continue
        name = _extract_vep_number_from_text(token)
        if name:
            filter_names.add(name)
            filter_ids.add(int(name.removeprefix("vep-")))
        else:
            log(f"Could not parse VEP filter token: {token!r} (expected '491' or 'vep-0491')",
                node="fetch_veps", level="WARNING")

    kept = [
        vep for vep in discovered_veps
        if vep.tracking_issue_id in filter_ids or vep.name in filter_names
    ]
    log(f"VEP filter active: kept {len(kept)}/{len(discovered_veps)} VEP(s) "
        f"(filter: {', '.join(t.strip() for t in vep_filter if t.strip())})",
        node="fetch_veps", level="WARNING")
    if not kept:
        log("VEP filter matched no VEPs", node="fetch_veps", level="WARNING")
    return kept


def _create_vep_from_board_item(
    issue_number: int,
    board_vep: dict[str, Any],
    issues_by_number: dict[int, dict[str, Any]],
    vep_files_by_number: dict[str, dict[str, Any]],
    current_release: str
) -> VEPInfo | None:
    """Create VEPInfo from board item, enriching with issue and file data."""

    tracking_issue_id = int(issue_number)

    # Get corresponding issue
    issue = issues_by_number.get(tracking_issue_id)
    if not issue:
        log(f"No issue found for board VEP #{tracking_issue_id}, using board data only", node="fetch_veps", level="DEBUG")

    title = board_vep.get("title") or (issue.get("title") if issue else "Unknown VEP")
    # The VEP number is the tracking issue number. Titles can name another
    # number (tracker #525 is titled "VEP 519: ...").
    vep_number = f"vep-{tracking_issue_id:04d}"
    vep_file = vep_files_by_number.get(tracking_issue_id)

    # Parse owner (issue assignee/author > board assignees > board author)
    owner = "unknown"
    if issue:
        owner = _parse_owner_from_issue(issue)
    elif board_vep.get("assignees"):
        assignees = board_vep.get("assignees", [])
        if assignees and len(assignees) > 0:
            owner = assignees[0] if isinstance(assignees[0], str) else assignees[0].get("login", "unknown")
    elif board_vep.get("author"):
        owner = board_vep["author"]

    board_fields = board_vep.get("fields", {})

    # Parse SIG from labels (issue labels, else the board's label data)
    labels = (issue.get("labels", []) if issue
              else (board_fields.get("Labels") or board_vep.get("labels", [])))
    owning_sig = _parse_sig_from_labels(labels)

    # Tracking issue state, "open" or "closed" (the board reports it upper-case)
    status = issue.get("state", "open") if issue else board_vep["state"].lower()

    # Human tracker comments: owner intent and pending asks live here
    owner_statements = _filter_human_comments(board_vep.get("comments"))

    # Parse timestamps
    created_at = datetime.fromisoformat(issue.get("created_at")) if issue and issue.get("created_at") else datetime.now(UTC)
    board_updated = _parse_iso_datetime(board_vep.get("updated_at"))
    last_updated = (datetime.fromisoformat(issue.get("updated_at")) if issue and issue.get("updated_at")
                    else (board_updated if board_updated is not None else datetime.now(UTC)))

    # Ensure timezone-aware (GitHub timestamps are UTC)
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=UTC)
    if last_updated.tzinfo is None:
        last_updated = last_updated.replace(tzinfo=UTC)

    # Calculate days since update
    days_since_update = (datetime.now(UTC) - last_updated).days

    # Parse target release from VEP file or use current release
    target_release = current_release
    if vep_file and vep_file.get("content"):
        parsed_release = _parse_target_release_from_file(vep_file["content"])
        if parsed_release:
            target_release = parsed_release

    # Build milestone from the human-set board fields. An empty field stays
    # "unset" / "unknown" - a guessed value would be presented as fact.
    milestone_status = board_fields.get("Status")

    # Skip VEPs that are removed from milestone or completed
    if milestone_status in ["Removed from Milestone", "Complete"]:
        log(f"Skipping VEP #{tracking_issue_id} ({title}) - status: {milestone_status}", node="fetch_veps", level="DEBUG")
        return None

    promotion_phase = board_fields.get("Promotion Phase")
    exception_phase = board_fields.get("Exception Phase", "None")
    target_stage = board_fields.get("Target Stage")

    current_milestone = VEPMilestone(
        version=current_release or "unknown",
        status=milestone_status if milestone_status in ['Proposed for consideration', 'Tracked', 'Unchanged', 'Removed from Milestone', 'Exception Required', 'At risk', 'Complete'] else 'unset',
        promotion_phase=promotion_phase if promotion_phase in ['Net New', 'Remaining', 'Graduating', 'Deprecation'] else 'unknown',
        exception_phase=exception_phase if exception_phase in ['Accepted', 'Pending', 'Rejected', 'Completed', 'None'] else 'None',
        target_stage=target_stage if target_stage in ['Alpha', 'Beta', 'Stable', 'Deprecation/Removal'] else 'unknown',
        all_code_prs_merged=False  # Will be determined by analyze_combined
    )

    compliance = VEPCompliance(
        tracker_closed=status == "closed",
        prs_linked=len(board_vep.get("impl_prs", [])) > 0,
        labels_valid=owning_sig != "unknown"
    )

    # Build activity
    activity = VEPActivity(
        last_activity=last_updated,
        days_since_update=days_since_update,
        review_lag_days=None  # Will be calculated by check_activity node
    )

    # Build implementation PRs from board data
    # Note: board_vep.impl_prs only has {number, url} from _parse_impl_prs_from_text
    # We create minimal PRInfo objects - full data will be fetched by check_activity if needed
    # IMPORTANT: Skip enhancements PRs - they are proposal PRs, not implementation PRs
    implementation_prs = []
    for pr_data in board_vep.get("impl_prs", []):
        if pr_data.get("number"):
            pr_url = pr_data.get("url", "")
            # Skip enhancements PRs (they are proposal PRs, not implementation PRs)
            if "enhancements" in pr_url:
                continue
            # Use current time as placeholder for required datetime fields
            # These will be updated when full PR data is fetched
            now = datetime.now(UTC)
            pr = PRInfo(
                number=pr_data.get("number"),
                title=f"PR #{pr_data.get('number')}",  # Placeholder title
                url=pr_url,
                state="unknown",  # Will be updated when fetched
                created_at=now,
                updated_at=now,
                author="unknown"
            )
            implementation_prs.append(pr)

    # Create VEPInfo
    vep_info = VEPInfo(
        tracking_issue_id=tracking_issue_id,
        name=vep_number,
        title=title,
        owner=owner,
        owning_sig=owning_sig,
        status=status,
        last_updated=last_updated,
        created_at=created_at,
        current_milestone=current_milestone,
        compliance=compliance,
        activity=activity,
        tracking_issue=None,  # Will be enriched by other nodes if needed
        enhancement_prs=[],  # Will be populated by other nodes
        implementation_prs=implementation_prs,
        target_release=target_release,
        owner_statements=owner_statements,
        board_fields={
            **board_vep,
            "fields": {k: v for k, v in board_fields.items() if k not in AGENT_BOARD_FIELDS},
        },
    )

    return vep_info


def _index_incomplete_alerts(warnings: list[str]) -> list[dict[str, Any]]:
    """Turn index-completeness signals into one general alert for the digest.

    An incomplete index silently corrupts every downstream judgment, so a
    short listing is surfaced like any other high-severity finding instead
    of living only in the log.
    """
    if not warnings:
        return []
    return [{
        "subject": "index_incomplete",
        "severity": "high",
        "vep_id": 0,
        "vep_name": "general",
        "vep_title": "",
        "title": f"GitHub index incomplete ({len(warnings)} source(s))",
        "message": ", ".join(warnings),
        "metadata": {"warnings": list(warnings)},
    }]


def fetch_veps_node(state: VEPState) -> Any:
    """Discover VEPs from indexed context.

    Constructs VEPInfo objects directly from board_veps, issues, and files
    without using LLM. Fast, reliable, and not subject to token limits.

    Process:
    1. Get indexed context (board_veps is source of truth)
    2. For each board VEP, create VEPInfo by merging:
       - board_veps: tracking_issue_id, impl_prs, board_fields
       - issues: title, owner, status, timestamps
       - vep_files: target_release from content
    3. Return all board-tracked VEPs
    """
    existing_veps = state.get("veps", [])
    existing_count = len(existing_veps)
    log(f"Fetching VEPs from indexed context | Current VEPs: {existing_count}", node="fetch_veps")

    last_check_times = state.get("last_check_times", {})
    last_check_times["fetch_veps"] = datetime.now(UTC)

    # Remove this task from queue
    next_tasks = state.get("next_tasks", [])
    if next_tasks and next_tasks[0] == "fetch_veps":
        next_tasks = next_tasks[1:]

    # Get indexed context
    log("Creating indexed context for VEP discovery", node="fetch_veps")
    index_cache_minutes = state.get("index_cache_minutes", 60)
    indexed_context = create_indexed_context(cache_max_age_minutes=index_cache_minutes)

    # A short listing (fewer items than the API's own total) must reach the
    # alert digest, not only the log: the whole cycle's judgments rest on
    # the index being complete.
    index_alerts = _index_incomplete_alerts(indexed_context.get("index_completeness") or [])
    if index_alerts:
        log(f"Index incomplete: {index_alerts[0]['message']}", node="fetch_veps", level="WARNING")

    # The indexed context is the single source of the current release: it is
    # the version the board items were read under, and a stale state value
    # (previous cycle, before a release switch) must not keep the cycle on
    # the previous release's board.
    current_release = indexed_context.get("current_release") or state.get("current_release") or DEFAULT_RELEASE

    # Get source data
    board_veps = indexed_context.get("board_veps", {})  # Dict[issue_number -> board_data]
    issues_index = indexed_context.get("issues_index", [])
    vep_files_index = indexed_context.get("vep_files_index", [])

    # Build lookups
    issues_by_number = {issue.get("number"): issue for issue in issues_index if issue.get("number")}
    vep_files_by_number = {}
    for vep_file in vep_files_index:
        vep_num = vep_file.get("vep_number")
        if vep_num:
            # Extract number from vep-0176 -> 176
            match = re.search(r'(\d+)', vep_num)
            if match:
                vep_files_by_number[int(match.group(1))] = vep_file

    # Build kubevirt PR lookup for enriching implementation PRs with merge status
    prs_index = indexed_context.get("prs_index", [])
    kubevirt_prs_by_number = {}
    for pr in prs_index:
        if isinstance(pr, dict) and pr.get("number"):
            kubevirt_prs_by_number[pr["number"]] = pr

    log(f"Indexed context loaded: {len(board_veps)} board VEPs, {len(issues_by_number)} issues, {len(vep_files_by_number)} VEP files, {len(kubevirt_prs_by_number)} kubevirt PRs", node="fetch_veps")

    # ---- Precompute PR ownership (one PR -> one VEP) ----
    # Shared assembly (services.attribution.resolve_index_ownership): the
    # same inputs the indexer's late enrichment pass resolves against, so
    # the two cannot drift.
    enhancements_prs = indexed_context.get("enhancements_prs", [])
    ownership, proposal_ownership = resolve_index_ownership(
        board_veps, issues_index, prs_index, enhancements_prs,
    )

    # Proposal-PR ownership: same reciprocity model, so the state's
    # enhancement_prs agree with the summary table (a tracker listing with
    # nothing competing owns a PR that declares nothing).
    enhancements_by_number = {
        pr["number"]: pr for pr in enhancements_prs
        if isinstance(pr, dict) and pr.get("number")
    }
    enhancements_prs_by_vep: dict[int, list[dict[str, Any]]] = {}
    for pr_num, (owner, _conflict) in proposal_ownership.items():
        if owner is None or pr_num not in enhancements_by_number:
            continue
        enhancements_prs_by_vep.setdefault(owner, []).append(enhancements_by_number[pr_num])

    # Create VEPInfo objects from board VEPs
    discovered_veps = []
    for issue_number, board_vep in board_veps.items():
        vep_info = _create_vep_from_board_item(
            issue_number,
            board_vep,
            issues_by_number,
            vep_files_by_number,
            current_release
        )
        if vep_info:
            # Enrich implementation PRs with actual state from kubevirt prs_index
            # and filter out backport PRs (targeting non-main branches)
            enriched_impl_prs = []
            for pr in vep_info.implementation_prs:
                pr_data = kubevirt_prs_by_number.get(pr.number)
                if pr_data:
                    # Skip backport PRs (PRs targeting non-main branches like release-1.x)
                    base_ref = pr_data.get("base_ref")
                    if base_ref and base_ref not in ("main", "master"):
                        continue
                    pr.state = "merged" if pr_data.get("merged") else pr_data.get("state", pr.state)
                    pr.title = pr_data.get("title", pr.title)
                    pr.author = pr_data.get("author") or pr.author
                    if pr_data.get("url"):
                        pr.url = pr_data.get("html_url") or pr_data.get("url") or pr.url
                    if pr_data.get("created_at"):
                        try:
                            pr.created_at = datetime.fromisoformat(pr_data["created_at"])
                        except (ValueError, AttributeError):
                            pass
                    if pr_data.get("updated_at"):
                        try:
                            pr.updated_at = datetime.fromisoformat(pr_data["updated_at"])
                        except (ValueError, AttributeError):
                            pass
                    if pr_data.get("merged_at"):
                        try:
                            pr.merged_at = datetime.fromisoformat(pr_data["merged_at"])
                        except (ValueError, AttributeError):
                            pass
                    pr.labels = [l for l in (pr_data.get("labels") or []) if isinstance(l, str)]
                    pr.is_draft = bool(pr_data.get("is_draft"))
                    pr.conversation = pr_data.get("conversation") or {}
                    enriched_impl_prs.append(pr)
                else:
                    log(f"VEP {vep_info.name}: dropping board PR #{pr.number} "
                        f"(not in prs_index, likely outside lookback window)",
                        node="fetch_veps")
            vep_info.implementation_prs = enriched_impl_prs

            # Also add implementation PRs discovered via vep_issue_number in prs_index
            existing_pr_numbers = {pr.number for pr in vep_info.implementation_prs}
            for pr_data in prs_index:
                if not isinstance(pr_data, dict):
                    continue
                # A PR belongs here when it declares this tracker - either via
                # its highest-priority reference or via any candidate that
                # names this tracker (a garbage first candidate must not hide
                # a later one that names this tracker).
                declares = (
                    pr_data.get("vep_issue_number") == issue_number
                    or issue_number in (pr_data.get("vep_issue_candidates") or [])
                )
                if declares:
                    pr_num = pr_data.get("number")
                    pr_url = pr_data.get("html_url") or pr_data.get("url", "")
                    # Skip enhancements PRs (they are proposal PRs, not implementation PRs)
                    if "enhancements" in pr_url:
                        continue
                    # Skip backport PRs (PRs targeting non-main branches like release-1.x)
                    base_ref = pr_data.get("base_ref")
                    if base_ref and base_ref not in ("main", "master"):
                        continue
                    if pr_num and pr_num not in existing_pr_numbers:
                        existing_pr_numbers.add(pr_num)
                        now = datetime.now(UTC)
                        created = now
                        updated = now
                        try:
                            if pr_data.get("created_at"):
                                created = datetime.fromisoformat(pr_data["created_at"])
                            if pr_data.get("updated_at"):
                                updated = datetime.fromisoformat(pr_data["updated_at"])
                        except (ValueError, AttributeError):
                            pass
                        merged_at = None
                        if pr_data.get("merged_at"):
                            try:
                                merged_at = datetime.fromisoformat(pr_data["merged_at"])
                            except (ValueError, AttributeError):
                                pass
                        pr = PRInfo(
                            number=pr_num,
                            title=pr_data.get("title", f"PR #{pr_num}"),
                            url=pr_url or f"https://github.com/kubevirt/kubevirt/pull/{pr_num}",
                            state="merged" if pr_data.get("merged") else pr_data.get("state", "unknown"),
                            created_at=created,
                            updated_at=updated,
                            author=pr_data.get("author") or "unknown",
                            merged_at=merged_at,
                            labels=[l for l in (pr_data.get("labels") or []) if isinstance(l, str)],
                            is_draft=bool(pr_data.get("is_draft")),
                            conversation=pr_data.get("conversation") or {},
                        )
                        vep_info.implementation_prs.append(pr)

            # Also add implementation PRs from vep_to_pr_mappings (maps PRs by "vep-62" patterns in title/body)
            # Note: vep_to_pr_mappings matches VEP mentions in both title AND body.
            # Body mentions can be false positives (e.g., "depends on VEP-104" in a VEP-141 PR).
            # Skip PRs whose title clearly indicates a DIFFERENT VEP.
            vep_to_pr_mappings = indexed_context.get("vep_to_pr_mappings", {})
            vep_key = str(issue_number)
            title_vep_pattern = re.compile(r'vep[-\s#]?0*(\d+)', re.IGNORECASE)
            for pr_data in vep_to_pr_mappings.get(vep_key, []):
                pr_num = pr_data.get("number")
                pr_url = pr_data.get("url", "")
                if "enhancements" in pr_url:
                    continue
                # Skip backport PRs (PRs targeting non-main branches like release-1.x)
                # vep_to_pr_mappings may lack base_ref; fall back to prs_index
                base_ref = pr_data.get("base_ref")
                if not base_ref and pr_num:
                    idx = kubevirt_prs_by_number.get(pr_num)
                    if idx:
                        base_ref = idx.get("base_ref")
                if base_ref and base_ref not in ("main", "master"):
                    continue
                # Skip if PR title references a different VEP number
                pr_title = pr_data.get("title", "")
                title_vep_matches = title_vep_pattern.findall(pr_title)
                if title_vep_matches and str(issue_number) not in title_vep_matches:
                    continue
                if pr_num and pr_num not in existing_pr_numbers:
                    existing_pr_numbers.add(pr_num)
                    now = datetime.now(UTC)
                    created = now
                    updated = now
                    merged_at = None
                    try:
                        if pr_data.get("created_at"):
                            created = datetime.fromisoformat(pr_data["created_at"])
                        if pr_data.get("updated_at"):
                            updated = datetime.fromisoformat(pr_data["updated_at"])
                        if pr_data.get("merged_at"):
                            merged_at = datetime.fromisoformat(pr_data["merged_at"])
                    except (ValueError, AttributeError):
                        pass
                    # vep_to_pr_mappings entries lack conversation/labels; fall back to prs_index
                    conversation = pr_data.get("conversation")
                    labels = [l for l in (pr_data.get("labels") or []) if isinstance(l, str)]
                    is_draft = bool(pr_data.get("is_draft"))
                    if pr_num:
                        idx = kubevirt_prs_by_number.get(pr_num)
                        if idx:
                            conversation = conversation or idx.get("conversation")
                            labels = labels or [l for l in (idx.get("labels") or []) if isinstance(l, str)]
                            is_draft = is_draft or bool(idx.get("is_draft"))
                    pr = PRInfo(
                        number=pr_num,
                        title=pr_data.get("title", f"PR #{pr_num}"),
                        url=pr_url or f"https://github.com/kubevirt/kubevirt/pull/{pr_num}",
                        state="merged" if pr_data.get("merged") else pr_data.get("state", "unknown"),
                        created_at=created,
                        updated_at=updated,
                        author="unknown",
                        merged_at=merged_at,
                        labels=labels,
                        is_draft=is_draft,
                        conversation=conversation or {},
                    )
                    vep_info.implementation_prs.append(pr)

            # Populate enhancement PRs (proposal PRs from kubevirt/enhancements),
            # with the same cycle scoping as the summary table: closed-unmerged
            # and pre-cycle merged proposals are not current-cycle work.
            try:
                issue_num_int = int(issue_number)
            except (ValueError, TypeError):
                issue_num_int = issue_number
            cycle_start_date_str = indexed_context.get("cycle_start_date")
            for pr_data in enhancements_prs_by_vep.get(issue_num_int, []):
                pr_state = (pr_data.get("state") or "unknown").lower()
                merged_at_str = pr_data.get("merged_at")
                if pr_state == "closed" and not merged_at_str:
                    continue
                if cycle_start_date_str and merged_at_str and str(merged_at_str)[:10] <= cycle_start_date_str:
                    continue
                now = datetime.now(UTC)
                created = now
                updated = now
                merged_at = None
                try:
                    if pr_data.get("created_at"):
                        created = datetime.fromisoformat(pr_data["created_at"])
                    if pr_data.get("updated_at"):
                        updated = datetime.fromisoformat(pr_data["updated_at"])
                    if merged_at_str:
                        merged_at = datetime.fromisoformat(str(merged_at_str))
                except (ValueError, AttributeError):
                    pass
                pr = PRInfo(
                    number=pr_data.get("number"),
                    title=pr_data.get("title", ""),
                    url=pr_data.get("html_url") or pr_data.get("url", ""),
                    state=pr_state,
                    created_at=created,
                    updated_at=updated,
                    author=pr_data.get("author") or "unknown",
                    merged_at=merged_at,
                    labels=[l for l in (pr_data.get("labels") or []) if isinstance(l, str)],
                    is_draft=bool(pr_data.get("is_draft")),
                    conversation=pr_data.get("conversation") or {},
                )
                vep_info.enhancement_prs.append(pr)

            # Update all_code_prs_merged based on enriched PR states
            if vep_info.implementation_prs:
                all_merged = all(pr.state == "merged" for pr in vep_info.implementation_prs)
                vep_info.current_milestone.all_code_prs_merged = all_merged
                merged_count = sum(1 for pr in vep_info.implementation_prs if pr.state == "merged")
                total_count = len(vep_info.implementation_prs)
                if merged_count > 0:
                    log(f"  VEP #{issue_number} ({vep_info.name}): {merged_count}/{total_count} impl PRs merged", node="fetch_veps", level="DEBUG")

            discovered_veps.append(vep_info)

    # ---- Cross-VEP impl-PR reconciliation (one PR -> one VEP) ----
    # Each VEP's implementation_prs above was gathered independently per VEP:
    # board data (per-issue body enumeration via board_vep["impl_prs"]),
    # prs_index self-references, and title-based vep_to_pr_mappings - with no
    # cross-VEP dedup. The same impl PR can be enumerated by more than one
    # tracking issue's body (e.g. both VEP 25's and VEP 416's issues linking
    # PR #18750), which double-lists it across VEPs. The ownership map was
    # precomputed above the loop (same reconciliation the summary table
    # applies) so the two call sites can't drift apart.
    for vep_info in discovered_veps:
        reconciled_prs = []
        for pr in vep_info.implementation_prs:
            owner, conflict = ownership.get(pr.number, (None, False))
            if owner == vep_info.tracking_issue_id or (owner is None and not conflict):
                reconciled_prs.append(pr)
            else:
                reason = (
                    f"owned by VEP #{owner}" if owner is not None
                    else "declares a tracker off this board or ambiguous cross-issue attribution"
                )
                log(f"VEP {vep_info.name}: dropping impl PR #{pr.number} ({reason}, reconciliation)",
                    node="fetch_veps")
        if len(reconciled_prs) != len(vep_info.implementation_prs):
            vep_info.implementation_prs = reconciled_prs
            if reconciled_prs:
                all_merged = all(pr.state == "merged" for pr in reconciled_prs)
                vep_info.current_milestone.all_code_prs_merged = all_merged
            else:
                vep_info.current_milestone.all_code_prs_merged = False

    # ---- Tracker-scope signals (scope class, target stage, pending ask) ----
    # Runs after impl-PR reconciliation: the already-shipped scope check
    # needs the final, reconciled implementation-PR states.
    boundary = release_boundary(indexed_context)
    release_deadlines = indexed_context.get("release_deadlines") or {}
    if current_release and not get_release_team_logins(current_release):
        log(f"No release-team logins seeded for {current_release}: "
            f"release-team asks to owners will not be detected",
            node="fetch_veps", level="WARNING")
    scope_counts: dict[str, int] = {}
    for vep_info in discovered_veps:
        issue_num = vep_info.tracking_issue_id
        open_proposals = sum(
            1 for pr in enhancements_prs_by_vep.get(issue_num, [])
            if isinstance(pr, dict) and (pr.get("state") or "").lower() == "open"
        )
        _apply_tracker_scope_signals(
            vep_info, current_release, boundary, open_proposals, release_deadlines)
        _apply_post_freeze_policy(vep_info, release_deadlines)
        scope_counts[vep_info.scope] = scope_counts.get(vep_info.scope, 0) + 1
        if vep_info.pending_ping is not None:
            log(f"VEP {vep_info.name}: pending ask by {vep_info.pending_ping.asked_by} "
                f"unanswered for {vep_info.pending_ping.days_unanswered} day(s)",
                node="fetch_veps")
    log(f"Tracker scope: {scope_counts}", node="fetch_veps")

    # ---- Cross-VEP relations (first pass: links plus fact snapshots) ----
    # The analysis adds each related VEP's computed level in a second pass,
    # once every VEP's level exists. The tracker set is the issue index plus
    # the board, same inputs the ownership assembly resolves against.
    _attach_related_veps(discovered_veps, board_veps, issues_by_number,
                         enhancements_prs,
                         known_tracker_numbers(board_veps, issues_by_number))
    related_count = sum(1 for vep in discovered_veps if vep.related_veps)
    log(f"Cross-VEP relations: {related_count} VEP(s) linked to another VEP", node="fetch_veps")

    # ---- Debug subset filter (--veps) ----
    # Applied after reconciliation so the filtered VEPs still get fully
    # reconciled impl-PR lists. Runs on a subset never touch the board,
    # sheets, or notifications (main.py forces the skip flags).
    vep_filter = state.get("vep_filter") or []
    if vep_filter:
        discovered_veps = _filter_veps(discovered_veps, vep_filter)

    # Thread the previous cycle's level memory onto the rebuilt VEPs.
    _carry_previous_attention(existing_veps, discovered_veps)

    # Log summary
    log("="*80, node="fetch_veps")
    log("VEP DISCOVERY SUMMARY", node="fetch_veps")
    log("="*80, node="fetch_veps")
    log(f"Total VEPs discovered: {len(discovered_veps)}", node="fetch_veps")
    log(f"  - Source: {len(board_veps)} VEPs from project board", node="fetch_veps")
    log(f"  - Enriched with: {len(issues_by_number)} issues, {len(vep_files_by_number)} VEP files", node="fetch_veps")

    if discovered_veps:
        # Status breakdown
        open_count = sum(1 for vep in discovered_veps if vep.status == "open")
        closed_count = len(discovered_veps) - open_count
        log(f"  - Status: {open_count} open, {closed_count} closed", node="fetch_veps")

        # SIG breakdown
        sig_counts = {}
        for vep in discovered_veps:
            sig_counts[vep.owning_sig] = sig_counts.get(vep.owning_sig, 0) + 1
        sig_breakdown = ", ".join([f"{sig}: {count}" for sig, count in sorted(sig_counts.items())])
        log(f"  - SIG breakdown: {sig_breakdown}", node="fetch_veps")

        # Discovered VEP list
        vep_names = sorted([vep.name for vep in discovered_veps])
        log(f"  - Discovered VEPs: {', '.join(vep_names)}", node="fetch_veps")

    log("="*80, node="fetch_veps")

    return {
        "veps": discovered_veps,
        "current_release": current_release,
        "last_check_times": last_check_times,
        "next_tasks": next_tasks,
        "sheets_need_update": True,
        **({"alerts": index_alerts} if index_alerts else {}),
    }
