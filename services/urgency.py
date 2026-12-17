"""Deterministic attention levels - the urgency rubric computed in code.

The level is a pure function of the code-computed facts (tracker scope,
owner silence, per-PR turn state, attribution and release membership), so
it can never depend on LLM output or per-VEP tables. The analysis LLM may
move the computed level by one step with a reason code (applied and counted
in nodes.analyze_combined); this module only computes the anchor.

Bands (plan item 6, Addendum 2026-11-30 accepted):
- scope caps come first: OUT is ok, UNDECLARED caps at watch.
- a silent owner is watch at most, needs_attention only inside the three
  weeks before a freeze (never during design once the cycle's design PR
  merged: the freeze the band escalates for is met) - unless the owner is
  visibly working, i.e. an open PR of the VEP had human activity within
  the discussion window.
- waiting on maintainers with no human engagement: needs_attention once
  the silence passes four weeks (NO_RESPONSE_DAYS), or two weeks near a
  freeze (NO_RESPONSE_DAYS_NEAR_FREEZE); active discussion caps at watch.
- design phase with no proposal for the target stage (nothing open, and
  nothing merged this cycle): needs_attention once half the phase is gone
  and the owner has been inactive 21+ days, watch while the owner is
  active.
- past the design phase: VEP Freeze passed with no current-cycle VEP PR
  merged and no exception, whatever the implementation state (missed VEP
  Freeze) - inside the Code Freeze window too.
- implementation phase: no impl PRs from 60% of the phase; blocked on the
  author 14+ days within 30 days of Code Freeze.
- inside the Code Freeze window: open impl PRs without a merge route and
  without an exception are needs_attention, merge-routed ones watch.
"""

from datetime import UTC, date, datetime
from typing import Any, NamedTuple

from services.indexer import is_blocking_label, is_bot_login
from services.release_membership import classify_prs_by_release

OK = "ok"
WATCH = "watch"
NEEDS_ATTENTION = "needs_attention"

# No maintainer engagement this long on a PR that waits on them escalates
# to needs_attention - four weeks, or two weeks near a freeze (Addendum
# 2026-11-30, accepted).
NO_RESPONSE_DAYS = 28
NO_RESPONSE_DAYS_NEAR_FREEZE = 14
NEAR_FREEZE_DAYS = 21
# Human discussion this fresh caps a maintainer-side wait at watch.
DISCUSSION_DAYS = 14
# Design phase, no proposal: an owner inactive this long, past half the
# phase, means needs_attention.
OWNER_INACTIVE_DAYS = 21
PHASE_HALF = 0.5
# Implementation phase, no impl PRs yet: ok early, watch mid-phase,
# needs_attention from 60% of the phase (plan item 6).
IMPL_EARLY_FRACTION = 0.25
IMPL_LATE_FRACTION = 0.6
# An impl PR blocked on the author this long, this close to Code Freeze,
# escalates.
AUTHOR_BLOCKED_DAYS = 14
CF_URGENT_DAYS = 30
# Fresh human activity on an open PR overrides the owner-silent flag (the
# pending ask may be months old while the owner works the PRs).
SILENCE_OVERRIDE_DAYS = 14


def days_to_next_freeze(release_deadlines: dict[str, Any] | None, now: datetime) -> int | None:
    """Days until the nearest future freeze (VEP or Code), None unknown."""
    if not release_deadlines:
        return None
    freezes: list[date] = []
    for key in ("enhancement_freeze", "code_freeze"):
        value = release_deadlines.get(key)
        if not value:
            continue
        try:
            freeze_date = date.fromisoformat(str(value)[:10])
        except ValueError:
            continue
        if freeze_date >= now.date():
            freezes.append(freeze_date)
    if not freezes:
        return None
    return (min(freezes) - now.date()).days


def _parse_dt(value: Any) -> datetime | None:
    """Parse a GitHub timestamp (datetime, date or ISO string) to aware UTC."""
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=UTC)
    elif isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None
    else:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _days_since(value: Any, now: datetime) -> int | None:
    parsed = _parse_dt(value)
    return max(0, (now - parsed).days) if parsed else None


class PRWaitFacts:
    """One open PR reduced to the facts the rubric bands read.

    Uses the code-computed turn state when the conversation carries it
    (services.indexer.derive_pr_conversation_signals) and derives an
    equivalent from the older review-derived shape otherwise - frozen
    replay fixtures and caches written before the turn-state derivation
    only have reviews, approval counts and the newest comment.
    """

    def __init__(self, pr, now: datetime):
        conv = getattr(pr, "conversation", None) or {}
        self.number = getattr(pr, "number", None)
        # The grounded conversation carries the author on every enriched
        # path, with the listing-derived field as the fallback for stale
        # caches.
        author = conv.get("author") or getattr(pr, "author", None)
        waiting_on = conv.get("waiting_on")

        if waiting_on == "author":
            self.author_turn = True
        else:
            # The listing-level draft flag and labels cover conversations
            # that predate the turn-state derivation.
            self.author_turn = bool(conv.get("changes_requested_unaddressed")) \
                or bool(conv.get("is_draft")) or bool(getattr(pr, "is_draft", False)) \
                or any(is_blocking_label(label) for label in conv.get("blocking_labels") or []) \
                or any(is_blocking_label(label) for label in getattr(pr, "labels", None) or [])

        has_lgtm = bool(conv.get("has_lgtm"))
        has_approved = bool(conv.get("has_approved"))
        approved_count = conv.get("approved_count") or 0
        if conv.get("waiting_reason") == "approved" or (waiting_on is None and has_lgtm and has_approved):
            self.approval = "full"
        elif waiting_on == "approver":
            self.approval = "partial"
        elif waiting_on == "reviewers":
            # A push awaiting (re-)review means lgtm is missing: approving
            # reviews older than that push are not current approval.
            self.approval = "none"
        elif has_lgtm or approved_count >= 2:
            # lgtm without approve, or two approving reviews: at most the
            # final sign-off remains. One approving review leaves the
            # approver step.
            self.approval = "partial" if has_lgtm else "full"
        elif approved_count == 1:
            self.approval = "partial"
        else:
            self.approval = "none"
        self.waiting_on = waiting_on

        if waiting_on in ("reviewers", "approver"):
            self.reviewer_wait_days = conv.get("waiting_days")
        elif not self.author_turn and self.approval == "none" and conv:
            # Older shape: the reviewers' turn started when the author
            # last asked for review.
            self.reviewer_wait_days = _days_since(conv.get("last_commit_pushed_at"), now)
        else:
            self.reviewer_wait_days = None
        # Turn duration as computed (any side) - the author-blocked band
        # reads it directly.
        self.waiting_days = conv.get("waiting_days")

        self.engagement_days = self._maintainer_engagement_days(conv, author, now)
        # Engagement older than the maintainers' turn (a change request the
        # author has since pushed for) does not make them late.
        clocks = [d for d in (self.engagement_days, self.reviewer_wait_days) if d is not None]
        self.no_response_days = min(clocks) if clocks else None
        self.push_days = _days_since(conv.get("last_commit_pushed_at"), now)
        self.human_activity_days = conv.get("days_since_last_human_activity")

    @staticmethod
    def _maintainer_engagement_days(conv: dict[str, Any], author: str | None,
                                     now: datetime) -> int | None:
        """Days since the latest human event not authored by the PR author.

        Reviews and comments count, bot activity does not. The author is
        the grounded conversation's, falling back to the listing field. A
        cache written before either carried it makes the author's own
        comment count - accepted, the LLM may still adjust.
        """
        events: list[datetime] = []
        for review in conv.get("reviews") or []:
            if review.get("author") != author:
                at = _parse_dt(review.get("submitted_at"))
                if at:
                    events.append(at)
        for comment in conv.get("recent_comments") or []:
            login = comment.get("author")
            if login != author and not is_bot_login(login):
                at = _parse_dt(comment.get("created_at"))
                if at:
                    events.append(at)
        login = conv.get("last_comment_author")
        if login and login != author and not is_bot_login(login):
            at = _parse_dt(conv.get("last_comment_date"))
            if at:
                events.append(at)
        return (now - max(events)).days if events else None


class VEPFreezeFacts(NamedTuple):
    """The VEP-Freeze compliance facts of one VEP."""

    ef_passed: bool
    has_exception: bool
    current_proposal_merged: bool

    @property
    def missed_vep_freeze(self) -> bool:
        """VEP Freeze passed with no current-cycle VEP PR merged and no
        freeze exception - a policy violation, whatever the implementation
        state."""
        return (self.ef_passed and not self.current_proposal_merged
                and not self.has_exception)


def vep_freeze_facts(vep, cycle_start_date: date | None = None) -> VEPFreezeFacts:
    """One derivation of the VEP-Freeze compliance facts, shared by the
    urgency bands (VEPFacts) and the analysis-side all-merged shortcut.

    `cycle_start_date` is None when the caller has no phase facts (the
    shortcut): fetch already limits enhancement_prs to current-cycle merges
    there, so every merged entry counts.
    """
    context = getattr(vep, "context", None)
    deadline = (context.deadline if context else None) or {}
    exceptions = (context.exceptions if context else None) or {}
    proposals = [p for p in (getattr(vep, "enhancement_prs", None) or [])
                 if p.state == "merged" and p.merged_at]
    current_merged = bool(proposals) and (
        cycle_start_date is None
        or any((_parse_dt(p.merged_at) or datetime.min.replace(tzinfo=UTC)).date()
               >= cycle_start_date for p in proposals))
    return VEPFreezeFacts(
        ef_passed=bool(deadline.get("ef_passed")),
        has_exception=(bool(exceptions.get("exception_issue_number"))
                       or bool(getattr(vep, "exceptions", None))),
        current_proposal_merged=current_merged)


class VEPFacts:
    """The per-VEP inputs of the level computation."""

    def __init__(self, vep, phase: str, phase_facts: dict[str, Any], boundary, now: datetime):
        self.scope = getattr(vep, "scope", "unset") or "unset"
        self.fraction = phase_facts.get("fraction_through_phase")
        days_to_freeze = phase_facts.get("days_to_next_freeze")
        self.near_freeze = days_to_freeze is not None and days_to_freeze <= NEAR_FREEZE_DAYS
        self.days_to_cf = phase_facts.get("days_to_code_freeze")

        proposals = list(getattr(vep, "enhancement_prs", None) or [])
        self.open_proposals = [PRWaitFacts(p, now) for p in proposals if p.state == "open"]
        freeze = vep_freeze_facts(vep, phase_facts.get("cycle_start_date"))
        self.current_proposal_merged = freeze.current_proposal_merged
        self.has_exception = freeze.has_exception
        self.missed_vep_freeze = freeze.missed_vep_freeze

        impl_prs = list(getattr(vep, "implementation_prs", None) or [])
        effective = impl_prs
        if boundary is not None and impl_prs:
            current, _previous = classify_prs_by_release(impl_prs, boundary)
            effective = current or []
        self.open_impl = [PRWaitFacts(p, now) for p in effective if p.state == "open"]
        self.has_impl = bool(effective)
        self.all_impl_done = self.has_impl and all(p.state != "open" for p in effective)

        statements = list(getattr(vep, "owner_statements", None) or [])
        activity_signals = [_days_since(s.created_at, now) for s in statements[-1:]]
        for facts in self.open_proposals + self.open_impl:
            for days in (facts.push_days, facts.human_activity_days):
                if days is not None:
                    activity_signals.append(days)
        self.owner_inactive_days = min(activity_signals) if activity_signals else None

        self.pending_ping = getattr(vep, "pending_ping", None)
        self.owner_silent = bool(getattr(vep, "owner_silent", False))
        # Fresh human work on an open PR overrides the silence flag: the
        # pending ask may be months old while the owner is active on the
        # PRs (fetch-time ping detection only sees tracker comments).
        fresh_work = [f.human_activity_days for f in self.open_proposals + self.open_impl
                      if f.human_activity_days is not None]
        self.silent_effective = self.owner_silent and not (
            fresh_work and min(fresh_work) <= SILENCE_OVERRIDE_DAYS)
        # A merged current-cycle design already met VEP Freeze during design:
        # the freeze the band escalates for is satisfied, so it stays watch.
        self.silent_band_needs = (self.silent_effective and self.near_freeze
                                  and not (phase == "design" and self.current_proposal_merged))

        post_freeze = getattr(vep, "post_freeze", None)
        self.in_code_freeze = bool(post_freeze and getattr(post_freeze, "in_code_freeze", False))
        self.merge_blocked_impl_prs = list(getattr(post_freeze, "merge_blocked_impl_prs", None) or []) \
            if post_freeze else []
        self.merge_eligible_impl_prs = list(getattr(post_freeze, "merge_eligible_impl_prs", None) or []) \
            if post_freeze else []

        activity = getattr(vep, "activity", None)
        staleness_signals = [f.human_activity_days for f in self.open_proposals + self.open_impl
                             if f.human_activity_days is not None]
        if not staleness_signals and activity is not None:
            staleness_signals = [activity.days_since_update]
        self.days_since_human_activity = min(staleness_signals) if staleness_signals else None


def _reason(kind: str, text: str) -> dict[str, str]:
    return {"kind": kind, "text": text}


def _attention(level, reasons, summary, action=None, staleness_days=None, phase="") -> dict[str, Any]:
    return {
        "attention_level": level,
        "attention_reasons": reasons,
        "health_summary": summary,
        "compliance_flags": [],
        "suggested_action": action,
        "staleness": {"days_since_human_activity": staleness_days},
        "phase": phase,
    }


def compute_urgency(vep, phase: str, phase_facts: dict[str, Any], boundary=None,
                    now: datetime | None = None) -> dict[str, Any]:
    """The deterministic attention verdict for one VEP.

    `phase_facts` carries the schedule-relative inputs so this stays pure:
    fraction_through_phase, days_to_next_freeze, days_to_code_freeze and
    cycle_start_date (a date). Returns a VEPAttention-shaped dict - the
    anchor for the LLM's one-level adjustment and the fallback verdict
    when the LLM drops a VEP.
    """
    now = now or datetime.now(UTC)
    facts = VEPFacts(vep, phase, phase_facts, boundary, now)

    # Refresh the stored band to the analysis-time value whenever the owner
    # is silent, so the LLM payload (which says "trust the band") can never
    # contradict computed_attention with the fetch-side band - which is
    # phase/merge blind - even when fresh PR work overrides the silence.
    if facts.owner_silent and hasattr(vep, "owner_silent_band"):
        vep.owner_silent_band = "needs_attention" if facts.silent_band_needs else "watch"

    if facts.scope == "out":
        return _attention(OK, [_reason("board", "Out of scope for this release.")],
                          "Out of scope for this release.",
                          "release team to remove it from this release's board",
                          facts.days_since_human_activity, phase)

    attention = _phase_attention(facts, phase, facts.days_since_human_activity)
    if facts.scope == "undeclared":
        # The scope table: an unconfirmed target is watch at most, and a
        # VEP with nothing open is ok - the board confirm-or-drop row.
        # Implementation PRs do not keep the target open during design:
        # before VEP Freeze they are not a commitment signal.
        open_impl = facts.open_impl if phase != "design" else []
        something_open = (facts.pending_ping is not None
                          or facts.open_proposals or open_impl)
        if not something_open:
            if phase == "design":
                reason = "Target release unconfirmed, no open proposal or pending ask."
                summary = "Unconfirmed target with no open proposal or pending ask."
            else:
                reason = "Target release unconfirmed, nothing open."
                summary = "Unconfirmed target with nothing open."
            return _attention(OK,
                              [_reason("board", reason)],
                              summary,
                              "owner to confirm the current release or drop it",
                              facts.days_since_human_activity, phase)
        if attention["attention_level"] == NEEDS_ATTENTION:
            attention["attention_level"] = WATCH
            attention["attention_reasons"].insert(
                0, _reason("board", "Target release unconfirmed, capped at watch."))
    return attention


def _phase_attention(facts: VEPFacts, phase: str, staleness_days) -> dict[str, Any]:
    if phase == "design":
        return _design_attention(facts, phase, staleness_days)
    # The missed-freeze violation is implementation-blind, so it must
    # precede the freeze and development bands, which read impl state.
    if facts.missed_vep_freeze:
        return _attention(NEEDS_ATTENTION,
                          [_reason("compliance", "No VEP PR merged this cycle and VEP Freeze passed without an exception.")],
                          "No VEP PR merged by VEP Freeze and no exception on record.",
                          "release team to check the freeze exception path", staleness_days, phase)
    if facts.in_code_freeze:
        return _freeze_attention(facts, phase, staleness_days)
    return _development_attention(facts, phase, staleness_days)


def _design_attention(facts: VEPFacts, phase: str, staleness_days) -> dict[str, Any]:
    # Implementation state never enters this band: before VEP Freeze only
    # proposals, owner activity and pending asks set the level.
    if facts.silent_effective:
        if facts.silent_band_needs:
            return _attention(NEEDS_ATTENTION,
                              [_reason("activity", "Pending ask to the owner unanswered inside the three weeks before the freeze.")],
                              "Owner silent on a pending ask with the freeze close.",
                              "owner to answer the pending ask", staleness_days, phase)
        action = ("owner to answer the pending ask" if facts.current_proposal_merged
                  else "owner to confirm the current release or drop it")
        return _attention(WATCH,
                          [_reason("activity", "Pending ask to the owner unanswered past the silence threshold.")],
                          "Owner silent on a pending ask.",
                          action, staleness_days, phase)

    if facts.open_proposals:
        return _open_proposal_band(facts, phase, staleness_days)

    if facts.current_proposal_merged:
        return _attention(OK,
                          [_reason("coverage", "Design merged for the targeted stage.")],
                          "Design merged for the targeted stage.", None, staleness_days, phase)

    if (facts.owner_inactive_days is not None and facts.owner_inactive_days >= OWNER_INACTIVE_DAYS
            and facts.fraction is not None and facts.fraction >= PHASE_HALF):
        return _attention(NEEDS_ATTENTION,
                          [_reason("coverage", "No proposal for the targeted stage."),
                           _reason("activity", f"No human activity for {facts.owner_inactive_days} days."),
                           _reason("temporal", "Past half of the design phase.")],
                          "No proposal for the targeted stage and the owner is inactive.",
                          "release team to confirm the target with the owner or drop it",
                          staleness_days, phase)

    return _attention(WATCH,
                      [_reason("coverage", "No proposal for the targeted stage yet.")],
                      "No proposal for the targeted stage yet.",
                      "owner to open a proposal for the targeted stage", staleness_days, phase)


def _open_proposal_band(facts: VEPFacts, phase: str, staleness_days) -> dict[str, Any]:
    open_prs = facts.open_proposals
    # The worst signal wins: a PR stuck on the reviewers with no maintainer
    # engagement escalates even when another PR of the same VEP is the
    # author's to advance, and an approved PR is not "waiting on reviewers".
    waiting_side = [p for p in open_prs if not p.author_turn and p.approval != "full"]
    wait, freshest, no_response = _wait_summary(waiting_side, facts.near_freeze)
    if waiting_side and no_response is not None:
        return _attention(NEEDS_ATTENTION,
                          [_reason("review", f"No maintainer engagement on the proposal for {no_response} days.")],
                          f"Proposal waiting on reviewers for {no_response} days with no response.",
                          "release team to ping the proposal reviewers", staleness_days, phase)

    if any(p.author_turn for p in open_prs):
        numbers = ", ".join(f"#{p.number}" for p in open_prs if p.author_turn)
        return _attention(WATCH,
                          [_reason("review", f"Proposal {numbers} is the author's to advance (draft, hold or unaddressed change request).")],
                          "The proposal is waiting on its author.",
                          "author to address the blockers on the proposal PR", staleness_days, phase)

    full = [p for p in open_prs if p.approval == "full"]
    if full:
        engagements = [p.engagement_days for p in full if p.engagement_days is not None]
        stalled = not engagements or min(engagements) > DISCUSSION_DAYS
        if stalled:
            return _attention(WATCH,
                              [_reason("review", "Proposal approved but stalled without recent discussion.")],
                              "Proposal approved but stalled.",
                              "release team to ping for the final sign-off", staleness_days, phase)
        return _attention(OK,
                          [_reason("review", "Proposal approved and progressing.")],
                          "Proposal approved and progressing.", None, staleness_days, phase)

    if any(p.approval == "partial" for p in open_prs):
        return _attention(OK,
                          [_reason("review", "Only the final approval remains on the proposal.")],
                          "Only the final approval remains on the proposal.",
                          "approver to review the proposal", staleness_days, phase)

    if (wait is not None and wait >= 7) or (freshest is not None and freshest >= 7):
        days = wait if wait is not None and wait >= 7 else freshest
        return _attention(WATCH,
                          [_reason("review", f"Proposal waiting on reviewers for {days} days.")],
                          f"Proposal waiting on reviewers for {days} days.", None, staleness_days, phase)

    if wait is None and freshest is None:
        # Open with no recorded review state - nothing proves it healthy.
        return _attention(WATCH,
                          [_reason("review", "Proposal open with no review state recorded.")],
                          "Proposal open with no review state recorded.", None, staleness_days, phase)

    return _attention(OK,
                      [_reason("review", "Proposal under review with recent activity.")],
                      "Proposal under review with recent activity.", None, staleness_days, phase)


def _wait_summary(prs, near_freeze: bool) -> tuple[int | None, int | None, int | None]:
    """Worst reviewer wait, freshest no-response clock, and the worst
    per-PR no-response clock past the threshold.

    A PR's no-response clock is its maintainer engagement capped at its
    reviewer wait, or whichever of the two is known. Per PR, worst wins:
    fresh discussion on one PR does not mask another PR of the same VEP
    never having been reviewed.
    """
    waits = [p.reviewer_wait_days for p in prs if p.reviewer_wait_days is not None]
    clocks = [p.no_response_days for p in prs if p.no_response_days is not None]
    threshold = NO_RESPONSE_DAYS_NEAR_FREEZE if near_freeze else NO_RESPONSE_DAYS
    no_response = max((d for d in clocks if d >= threshold), default=None)
    return (max(waits) if waits else None,
            min(clocks) if clocks else None,
            no_response)


def _freeze_attention(facts: VEPFacts, phase: str, staleness_days) -> dict[str, Any]:
    if facts.merge_blocked_impl_prs and not facts.has_exception:
        numbers = ", ".join(f"#{n}" for n in facts.merge_blocked_impl_prs)
        return _attention(NEEDS_ATTENTION,
                          [_reason("compliance", f"Implementation PR(s) {numbers} have no freeze merge route or exception.")],
                          "Open implementation PRs blocked by the Code Freeze without an exception.",
                          "owner to request a freeze exception or wait for the thaw", staleness_days, phase)
    if facts.merge_eligible_impl_prs or (facts.merge_blocked_impl_prs and facts.has_exception):
        return _attention(WATCH,
                          [_reason("compliance", "Implementation PR on a freeze merge route, awaiting merge.")],
                          "Implementation PR awaiting merge on a freeze route.", None, staleness_days, phase)
    return _development_attention(facts, phase, staleness_days)


def _development_attention(facts: VEPFacts, phase: str, staleness_days) -> dict[str, Any]:
    if not facts.open_impl:
        if facts.all_impl_done:
            return _attention(OK,
                              [_reason("coverage", "All implementation PRs merged or closed.")],
                              "All implementation PRs merged or closed.", None, staleness_days, phase)
        fraction = facts.fraction
        if fraction is not None and fraction >= IMPL_LATE_FRACTION:
            return _attention(NEEDS_ATTENTION,
                              [_reason("coverage", "No implementation PRs past 60% of the phase.")],
                              "No implementation PRs this late in the phase.",
                              "owner to open implementation PRs", staleness_days, phase)
        if fraction is not None and fraction < IMPL_EARLY_FRACTION:
            return _attention(OK,
                              [_reason("coverage", "Implementation not started yet, early in the phase.")],
                              "Implementation not started yet, early in the phase.",
                              None, staleness_days, phase)
        return _attention(WATCH,
                          [_reason("coverage", "No implementation PRs yet.")],
                          "No implementation PRs yet.",
                          "owner to open implementation PRs", staleness_days, phase)

    # A PR stuck on the reviewers with no maintainer engagement escalates
    # even when another PR of the same VEP is the author's to advance.
    waiting_side = [p for p in facts.open_impl if not p.author_turn and p.approval != "full"]
    wait, freshest, no_response = _wait_summary(waiting_side, facts.near_freeze)
    if waiting_side and no_response is not None:
        return _attention(NEEDS_ATTENTION,
                          [_reason("review", f"No maintainer engagement on the implementation PRs for {no_response} days.")],
                          f"Implementation waiting on reviewers for {no_response} days with no response.",
                          "release team to ping the implementation reviewers", staleness_days, phase)

    author_turn = [p for p in facts.open_impl if p.author_turn]
    if author_turn:
        waits = [p.waiting_days for p in author_turn if p.waiting_days is not None]
        if not waits:
            waits = [p.push_days for p in author_turn if p.push_days is not None]
        worst = max(waits) if waits else None
        if (worst is not None and worst >= AUTHOR_BLOCKED_DAYS
                and facts.days_to_cf is not None and facts.days_to_cf < CF_URGENT_DAYS):
            return _attention(NEEDS_ATTENTION,
                              [_reason("review", f"Implementation blocked on the author for {worst} days with Code Freeze close.")],
                              "Implementation blocked on the author close to Code Freeze.",
                              "author to clear the blockers on the implementation PRs", staleness_days, phase)
        return _attention(WATCH,
                          [_reason("review", "Implementation PRs are the author's to advance.")],
                          "Implementation waiting on the author.",
                          "author to address the blockers on the implementation PRs", staleness_days, phase)

    if (wait is not None and wait >= 7) or (freshest is not None and freshest >= 7):
        return _attention(WATCH,
                          [_reason("review", "Implementation PRs open and waiting on reviewers.")],
                          "Implementation PRs open and waiting on reviewers.", None, staleness_days, phase)
    return _attention(WATCH,
                      [_reason("review", "Implementation PRs open and progressing.")],
                      "Implementation PRs open and progressing.", None, staleness_days, phase)
