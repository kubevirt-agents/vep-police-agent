"""Analysis node - performs ALL reasoning about VEP status and generates alerts.

This is the ONLY analysis node. Fetch nodes (check_*) only gather raw data.
This node has access to ALL context at once and does holistic reasoning.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from config.config import ANALYZE_USE_TOOLS
from nodes.alert_formatting import build_markdown_table, build_vep_summary_table
from services.indexer import create_indexed_context, is_blocking_label, is_bot_login
from services.llm_helper import invoke_llm_check
from services.release_membership import ReleaseBoundary, release_boundary
from services.response_models import (
    AnalyzeAttentionResponse,
    AttentionLevel,
    VEPAttention,
)
from services.utils import log
from state import PRInfo, VEPState

_GOVERNANCE_MODEL_CACHE: str | None = None


def _load_governance_model() -> str:
    """Load docs/governance-model.md once; return '' if unavailable."""
    global _GOVERNANCE_MODEL_CACHE
    if _GOVERNANCE_MODEL_CACHE is None:
        try:
            doc_path = Path(__file__).resolve().parent.parent / "docs" / "governance-model.md"
            _GOVERNANCE_MODEL_CACHE = doc_path.read_text(encoding="utf-8")
        except OSError as e:
            log(f"Could not load governance-model.md: {e}", node="analyze_combined", level="WARNING")
            _GOVERNANCE_MODEL_CACHE = ""
    return _GOVERNANCE_MODEL_CACHE


def classify_prs_by_release(impl_prs: list[PRInfo], boundary: ReleaseBoundary | None) -> tuple[list[PRInfo], list[PRInfo]]:
    """Classify implementation PRs as current-release vs previous-release work.

    Previous-release work is git ancestry, not the Code Freeze date: a PR
    merged to main at or before the previous release's branch point, or
    backported to that release branch before its GA, shipped in the previous
    release (services.release_membership.ReleaseBoundary.is_previous).

    Returns (current_release_prs, previous_release_prs).
    Closed-not-merged (abandoned) PRs are excluded from both lists.
    Unknown-state PRs are treated as current-release (conservative) to prevent
    false exclusions when PR data is incomplete.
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


def _classify_effective_impl_prs(vep, boundary: ReleaseBoundary | None) -> list[PRInfo]:
    """Return the implementation PRs relevant to the CURRENT release cycle.

    If a VEP has implementation PRs but ALL of them are previous-release work
    by ancestry, treat it as having none for current-cycle attention purposes
    - the same signal as "no impl PRs yet".
    """
    impl_prs = vep.implementation_prs or []
    if not impl_prs or boundary is None:
        return impl_prs
    current, previous = classify_prs_by_release(impl_prs, boundary)
    if current:
        return current
    if previous:
        return []
    return impl_prs


def _days_since(timestamp: str | None, now: datetime) -> int | None:
    """Days between an ISO timestamp and `now`, or None if unparsable."""
    if not timestamp:
        return None
    try:
        parsed = datetime.fromisoformat(timestamp)
    except (ValueError, TypeError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return max(0, (now - parsed).days)


def _impl_pr_summary(vep, boundary: ReleaseBoundary | None) -> list[dict[str, Any]]:
    """Compact current-release impl-PR view for the design-phase LLM context.

    Full implementation_prs are stripped during design phase (impl completeness
    is not judged there), but the "Already-designed and landed work" rule still
    needs impl BLOCKERS visible: a targeted stage whose implementation PRs are
    drafts, on hold, failing DCO or stalled is not healthy, and the model must
    be able to apply that guard. Each entry carries the guard-relevant fields
    only, including the code-computed whose-turn state.
    """
    now = datetime.now(UTC)
    summary = []
    for pr in _classify_effective_impl_prs(vep, boundary):
        conversation = pr.conversation or {}
        last_commit_at = conversation.get("last_commit_pushed_at")
        summary.append({
            "number": pr.number,
            "title": pr.title,
            "state": pr.state,
            "is_draft": pr.is_draft or bool(conversation.get("is_draft")),
            "blocking_labels": [l for l in (pr.labels or []) if is_blocking_label(l)],
            "days_since_last_commit": _days_since(last_commit_at, now),
            "days_since_last_human_activity": conversation.get("days_since_last_human_activity"),
            "last_activity_author": conversation.get("last_comment_author"),
            "recent_activity_bot_only": _is_bot_only_activity(conversation),
            "approved_count": conversation.get("approved_count", 0),
            "changes_requested_unaddressed": conversation.get("changes_requested_unaddressed", False),
            "waiting_on": conversation.get("waiting_on"),
            "waiting_reason": conversation.get("waiting_reason"),
            "waiting_days": conversation.get("waiting_days"),
        })
    return summary


def _previous_release_work(vep, boundary: ReleaseBoundary | None) -> list[str]:
    """One fact per impl PR that already shipped in the previous release.

    Design phase strips implementation_prs, so landed work would otherwise
    vanish from the LLM's view; these facts keep the "Already-designed and
    landed work" rule judgeable without leaking the full PR list.
    """
    if boundary is None or not boundary.version:
        return []
    return [
        f"kubevirt#{pr.number} shipped in {boundary.version}"
        for pr in vep.implementation_prs or []
        if pr.state == "merged" and pr.merged_at and boundary.is_previous(pr.number, pr.merged_at)
    ]


def _is_bot_only_activity(conversation: dict[str, Any]) -> bool:
    """True when the freshest recorded activity on a PR is bot-authored.

    A lifecycle bot (kubevirt-commenter-bot) commenting on an otherwise silent
    PR is the rotten/stale marker itself, not human activity - fetch-time
    staleness figures may predate the bot-login filter and count it as human.
    Shares the indexer's bot-login check so the two can never disagree (e.g.
    on suffixless app logins).
    """
    author = conversation.get("last_comment_author")
    if not author:
        return False
    return is_bot_login(author)


def _compute_staleness(vep) -> dict[str, Any]:
    """Derive the days-since-human-activity dict, preferring grounded
    conversation data.

    Looks at `days_since_last_human_activity` across all of a VEP's PRs
    (implementation + enhancement) and takes the minimum (freshest signal).
    Falls back to `vep.activity.days_since_update` when no PR has been
    conversation-enriched. The fixed-threshold is_stale flag is gone: whether
    N days of silence is alarming is phase- and turn-dependent, which is what
    the waiting_on facts and the governance model express.
    """
    days: int | None = None
    for pr in list(vep.implementation_prs or []) + list(vep.enhancement_prs or []):
        conversation = getattr(pr, "conversation", None) or {}
        candidate = conversation.get("days_since_last_human_activity")
        if isinstance(candidate, int) and (days is None or candidate < days):
            days = candidate
    if days is None and vep.activity:
        days = vep.activity.days_since_update

    return {"days_since_human_activity": days}


def _reason(kind: str, text: str) -> dict[str, str]:
    return {"kind": kind, "text": text}


def _set_vep_attention(vep, attention: dict[str, Any], deterministic: bool = False) -> None:
    """Validate/coerce an attention dict via VEPAttention and store it on the VEP.

    `analysis` stays an untyped dict; this is the single choke point that
    guarantees whatever lands under `analysis["attention"]` matches the
    VEPAttention contract, whether it came from the LLM or a deterministic path.
    """
    if not hasattr(vep, 'analysis') or vep.analysis is None:
        vep.analysis = {}
    validated = VEPAttention.model_validate(attention)
    vep.analysis["attention"] = validated.model_dump(mode="json")
    if deterministic:
        vep.analysis["_deterministic_attention"] = True


def _prefill_phase_risk_attention(
    veps: list, phase_risks: list[dict[str, Any]], release_phase: str, phase_detail: dict[str, Any],
) -> set[str]:
    """Deterministically set attention for VEPs flagged by check_phase_risks.

    These are unambiguous worst cases (stale AND under-reviewed proposal/impl
    PRs, or missing impl PRs late in the phase) - no LLM call needed.

    Returns the set of VEP names that were prefilled.
    """
    prefilled: set[str] = set()
    fraction = phase_detail.get("fraction_through_phase")

    for risk in phase_risks:
        if not risk.get("has_risks"):
            continue
        vep_name = risk["vep_name"]
        vep_id = risk["vep_id"]

        # Skip deterministic prefill for VEPs with merged proposals and low risk
        if risk.get("proposal_merged"):
            risk_level = risk.get("risk_level", "medium")
            if risk_level == "low":
                log(f"Skipping deterministic prefill for {vep_name}: proposal merged, risk_level=low (early in phase)",
                    node="analyze_combined")
                continue

        vep = next((v for v in veps if v.tracking_issue_id == vep_id), None)
        if vep is None:
            continue

        phase = risk.get("phase", release_phase)
        proposal_pr = risk.get("proposal_pr", {})
        stale_impl_prs = risk.get("stale_impl_prs", [])
        days_inactive = (proposal_pr.get("days_since_update")
                         if proposal_pr else
                         max((p.get("days_since_update", 0) for p in stale_impl_prs), default=0))
        days_to_deadline = risk.get("days_to_deadline", 0)
        staleness = {
            "days_since_human_activity": days_inactive,
        }

        if risk.get("proposal_merged"):
            # No impl PRs yet, but proposal merged - phase-aware watch/needs_attention.
            late = fraction is not None and fraction >= 0.6
            level = AttentionLevel.NEEDS_ATTENTION if late else AttentionLevel.WATCH
            summary = f"No implementation PRs yet ({days_to_deadline}d to deadline)."
            if fraction is not None:
                summary = f"No implementation PRs yet; {round(fraction * 100)}% through {phase} phase, {days_to_deadline}d to deadline."
            _set_vep_attention(vep, {
                "attention_level": level,
                "attention_reasons": [
                    _reason("coverage", "No implementation PRs yet."),
                    _reason("temporal", f"{days_to_deadline} days to deadline."),
                ],
                "health_summary": summary,
                "suggested_action": "owner to open implementation PRs for the current release" if late else None,
                "staleness": staleness,
                "phase": phase,
            }, deterministic=True)
            prefilled.add(vep_name)
            log(f"Phase-aware prefill for {vep_name}: proposal merged, no impl PRs, level={level.value}",
                node="analyze_combined")
            continue

        if phase == "design":
            pr_num = proposal_pr.get("number", "?")
            review_count = proposal_pr.get("review_count", 0)
            summary = (f"Proposal PR #{pr_num} stale ({days_inactive}d inactive) with only "
                       f"{review_count} review(s). EF deadline in {days_to_deadline} days.")
            reasons = [
                _reason("review", f"Proposal PR #{pr_num}: only {review_count} review(s)."),
                _reason("activity", f"Stale for {days_inactive} days."),
                _reason("temporal", f"EF deadline in {days_to_deadline} days."),
            ]
            if proposal_pr.get("changes_requested_unaddressed"):
                reasons.append(_reason("review", "Changes requested but unaddressed."))
        else:
            stale_nums = ", ".join(f"#{p.get('number', '?')}" for p in stale_impl_prs)
            summary = (f"Implementation PR(s) {stale_nums} stale ({days_inactive}+ days inactive). "
                       f"CF deadline in {days_to_deadline} days.")
            reasons = [
                _reason("activity", f"Impl PR(s) {stale_nums} stale ({days_inactive}+ days)."),
                _reason("temporal", f"CF deadline in {days_to_deadline} days."),
            ]
            if any(p.get("changes_requested_unaddressed") for p in stale_impl_prs):
                reasons.append(_reason("review", "Changes requested but unaddressed on at least one PR."))

        _set_vep_attention(vep, {
            "attention_level": AttentionLevel.NEEDS_ATTENTION,
            "attention_reasons": reasons,
            "health_summary": summary,
            "suggested_action": "release team to ping the reviewers for an expedited review",
            "staleness": staleness,
            "phase": phase,
        }, deterministic=True)
        prefilled.add(vep_name)
        log(f"Deterministic needs_attention for {vep_name}: stale {phase} phase risk", node="analyze_combined")

    return prefilled


def _waiting_summary(prs) -> dict[str, Any]:
    """Aggregate the code-computed whose-turn state over a VEP's open PRs.

    Returns the maximum reviewer/approver-side wait in days, whether any open
    PR is the author's turn, and the freshest human activity across the PRs
    (for the no-waiting-facts fallback). Conversation dicts from older index
    shapes carry none of the waiting fields and simply yield no facts.
    """
    author_turn = False
    reviewer_wait_days: int | None = None
    days_since_human_activity: int | None = None
    for pr in prs:
        if getattr(pr, "state", "open") != "open":
            continue
        conversation = getattr(pr, "conversation", None) or {}
        if not conversation:
            continue
        waiting_on = conversation.get("waiting_on")
        if waiting_on == "author":
            author_turn = True
        elif waiting_on in ("reviewers", "approver"):
            days = conversation.get("waiting_days")
            if isinstance(days, int) and (reviewer_wait_days is None or days > reviewer_wait_days):
                reviewer_wait_days = days
        days = conversation.get("days_since_last_human_activity")
        if isinstance(days, int) and (days_since_human_activity is None or days < days_since_human_activity):
            days_since_human_activity = days
    return {
        "author_turn": author_turn,
        "reviewer_wait_days": reviewer_wait_days,
        "days_since_human_activity": days_since_human_activity,
    }


def _generic_fallback_attention(
    vep, release_phase: str, phase_detail: dict[str, Any], boundary: ReleaseBoundary | None,
) -> dict[str, Any]:
    """Deterministic best-effort attention when the LLM didn't produce one.

    This is a safety net for batch failures / dropped VEPs / invalid LLM
    output - the primary reasoning path is the LLM + governance model. Levels
    follow the waiting facts: an author-turn PR is watch (the author's
    business, not a maintainer emergency), a reviewer/approver-side wait of
    21+ days is needs_attention, and shorter waits stay ok/watch.
    """
    staleness = _compute_staleness(vep)
    fraction = phase_detail.get("fraction_through_phase")
    late = fraction is not None and fraction >= 0.6

    if release_phase == "design":
        has_proposal_pr = bool(vep.enhancement_prs)
        proposal_merged = any(pr.state == "merged" for pr in vep.enhancement_prs)
        vep_merged = vep.context.deadline.get("vep_merged", False)

        if vep_merged or proposal_merged:
            return {
                "attention_level": AttentionLevel.OK,
                "attention_reasons": [_reason("coverage", "Proposal PR merged.")],
                "health_summary": "Proposal PR merged during design phase.",
                "suggested_action": None,
                "staleness": staleness,
                "phase": release_phase,
            }

        if not has_proposal_pr:
            level = AttentionLevel.NEEDS_ATTENTION if late else AttentionLevel.WATCH
            return {
                "attention_level": level,
                "attention_reasons": [_reason("coverage", "No proposal PR found.")],
                "health_summary": "No proposal or implementation PRs found.",
                "suggested_action": "owner to open a proposal PR before VEP Freeze" if level == AttentionLevel.NEEDS_ATTENTION else None,
                "staleness": staleness,
                "phase": release_phase,
            }

        waiting = _waiting_summary(vep.enhancement_prs)
        if waiting["reviewer_wait_days"] is not None and waiting["reviewer_wait_days"] >= 21:
            days = waiting["reviewer_wait_days"]
            level = AttentionLevel.NEEDS_ATTENTION
            summary = f"Proposal PR waiting on reviewers for {days} days."
            action = "release team to ping the proposal reviewers"
        elif waiting["author_turn"]:
            level = AttentionLevel.WATCH
            summary = "Proposal PR waiting on the author."
            if waiting["reviewer_wait_days"] is not None:
                summary += (f" Another proposal PR has waited on reviewers for "
                            f"{waiting['reviewer_wait_days']} days.")
            action = "author to address the change request or blockers on the proposal PR"
        elif waiting["reviewer_wait_days"] is not None and waiting["reviewer_wait_days"] >= 7:
            days = waiting["reviewer_wait_days"]
            level, summary = AttentionLevel.WATCH, f"Proposal PR waiting on reviewers for {days} days."
            action = None
        elif waiting["reviewer_wait_days"] is not None:
            level = AttentionLevel.OK
            summary = "Proposal PR open with the author's part done."
            action = None
        elif waiting["days_since_human_activity"] is not None and waiting["days_since_human_activity"] > 14:
            days = waiting["days_since_human_activity"]
            level, summary = AttentionLevel.WATCH, f"No human activity on the proposal PR for {days} days."
            action = None
        else:
            level, summary = AttentionLevel.OK, "Proposal PR open with recent activity."
            action = None
        return {
            "attention_level": level,
            "attention_reasons": [_reason("activity", summary)],
            "health_summary": summary,
            "suggested_action": action,
            "staleness": staleness,
            "phase": release_phase,
        }

    # development / stabilization
    effective_prs = _classify_effective_impl_prs(vep, boundary)
    if effective_prs:
        done_states = ("merged", "closed", "unknown")
        all_done = all(pr.state in done_states for pr in effective_prs)
        if all_done:
            return {
                "attention_level": AttentionLevel.OK,
                "attention_reasons": [_reason("coverage", "All implementation PRs are merged/closed.")],
                "health_summary": "All implementation PRs are merged/closed.",
                "suggested_action": None,
                "staleness": staleness,
                "phase": release_phase,
            }
        waiting = _waiting_summary(effective_prs)
        merged_count = sum(1 for pr in effective_prs if pr.state == "merged")
        summary = f"{merged_count}/{len(effective_prs)} implementation PRs merged."
        action = None
        if waiting["reviewer_wait_days"] is not None and waiting["reviewer_wait_days"] >= 21:
            level = AttentionLevel.NEEDS_ATTENTION
            action = "reviewer to review the open implementation PRs"
        elif waiting["author_turn"]:
            level = AttentionLevel.WATCH
            action = "author to address the blockers on the open implementation PRs"
            if waiting["reviewer_wait_days"] is not None:
                summary += (f" Another PR has waited on reviewers for "
                            f"{waiting['reviewer_wait_days']} days.")
        elif waiting["days_since_human_activity"] is not None and waiting["days_since_human_activity"] > 14:
            level = AttentionLevel.WATCH
            summary += f" No human activity for {waiting['days_since_human_activity']} days."
        else:
            level = AttentionLevel.WATCH
        return {
            "attention_level": level,
            "attention_reasons": [_reason("coverage", summary)],
            "health_summary": summary,
            "suggested_action": action,
            "staleness": staleness,
            "phase": release_phase,
        }

    level = AttentionLevel.NEEDS_ATTENTION if late else AttentionLevel.WATCH
    return {
        "attention_level": level,
        "attention_reasons": [_reason("coverage", "No current-release implementation PRs found.")],
        "health_summary": "No implementation PRs found for the current release.",
        "suggested_action": "owner to identify and track the implementation PRs" if level == AttentionLevel.NEEDS_ATTENTION else None,
        "staleness": staleness,
        "phase": release_phase,
    }


def _apply_all_merged_shortcut(vep, release_phase: str, boundary: ReleaseBoundary | None) -> None:
    """Force attention to "ok" once nothing is left open for the current release.

    Mirrors the pre-attention-contract "fully landed" shortcut: regardless of
    what the LLM (or fallback) guessed, a VEP with no open current-release
    implementation PRs is on track. No-op during design phase (impl PRs are
    irrelevant there) or when there's no attention assessment yet.
    """
    if release_phase == "design":
        return
    if not hasattr(vep, 'analysis') or not vep.analysis or not vep.analysis.get("attention"):
        return

    effective_prs = _classify_effective_impl_prs(vep, boundary)
    if not effective_prs:
        return
    if any(pr.state == "open" for pr in effective_prs):
        return

    attn = vep.analysis["attention"]
    if attn.get("attention_level") == AttentionLevel.OK.value:
        return

    old_level = attn.get("attention_level")
    tracker_closed = vep.compliance.tracker_closed
    vep_merged = vep.context.deadline.get("vep_merged", False)
    past_freeze = vep.context.deadline.get("ef_passed", False) or vep.context.deadline.get("cf_passed", False)
    summary = "All implementation PRs are merged." + (" VEP is fully landed." if (tracker_closed or vep_merged or past_freeze) else "")

    _set_vep_attention(vep, {
        "attention_level": AttentionLevel.OK,
        "attention_reasons": [_reason("coverage", summary)],
        "health_summary": summary,
        "compliance_flags": attn.get("compliance_flags", []),
        "suggested_action": None,
        "staleness": attn.get("staleness") or _compute_staleness(vep),
        "phase": release_phase,
    })
    log(f"Landed shortcut for {vep.name}: {old_level} -> ok (all impl PRs merged/closed)", node="analyze_combined")


def _vep_llm_payload(vep, release_phase: str, boundary: ReleaseBoundary | None) -> dict[str, Any]:
    """One VEP's analysis input: the model dump plus derived facts, minus
    data the LLM must not see.

    Raw board impl_prs are stripped to prevent backport PR leaks (the
    filtered implementation_prs field is the authoritative source). During
    the design phase, full implementation_prs are also stripped (impl
    completeness is not judged there) but replaced with a compact
    impl_pr_summary so the blocked-implementation guard stays applicable.
    Raw tracker comments are stripped too - the filtered owner_statements
    carry them as quoted facts.
    """
    d = vep.model_dump(mode='json')
    d["previous_release_work"] = _previous_release_work(vep, boundary)
    if release_phase == "design":
        d.pop("implementation_prs", None)
        d["impl_pr_summary"] = _impl_pr_summary(vep, boundary)
    board = d.get("board_fields")
    if isinstance(board, dict):
        board.pop("impl_prs", None)
        board.pop("comments", None)
    statements = d.get("owner_statements")
    if statements:
        # Cap the quoted facts: the newest comments carry the current
        # intent, and chatty trackers would bloat the heavy-model payload.
        d["owner_statements"] = [
            {**statement, "body": statement["body"][:600]}
            for statement in statements[-10:]
        ]
    return d


def analyze_combined_node(state: VEPState) -> Any:
    """Analyze all VEPs using their combined context data.

    This is the ONLY analysis node in the pipeline. It:
    1. Receives VEPs with raw context from all fetch nodes:
       - vep.context.deadline: days to EF/CF, freeze status, target release
       - vep.context.activity: last updates, recent events, staleness
       - vep.context.compliance: PR status, labels, template completeness
       - vep.context.exceptions: exception issues, post-Enhancement-Freeze activity
    2. Performs holistic reasoning anchored to docs/governance-model.md:
       - Code Freeze window: only approved-vep, critical-bugfix or
         exception-covered impl PRs may merge (see the code-computed
         post_freeze fact - never guess the freeze state)
    3. Updates vep.analysis with combined insights and an attention verdict
       (see services.response_models.VEPAttention) - the agent steers
       maintainer attention, it does not predict merge probability.
    4. Generates alerts for issues that need attention
    5. Determines if sheets need updating
    """
    veps = state.get("veps", [])
    log(f"Analyzing {len(veps)} VEP(s) with combined context", node="analyze_combined")

    last_check_times = state.get("last_check_times", {})
    last_check_times["analyze_combined"] = datetime.now(UTC)

    if not veps:
        return {
            "last_check_times": last_check_times,
            "general_insights": [],
            "sheets_need_update": False,
        }

    # Check for mock mode - skip LLM and do naive analysis
    mock_mode = state.get("mock_analyzed_combined", False)
    if mock_mode:
        log("Mock mode: Skipping LLM, using naive analysis", node="analyze_combined")
        for vep in veps:
            if not hasattr(vep, 'analysis') or vep.analysis is None:
                vep.analysis = {}
            vep.analysis["combined_insights"] = "Mock analysis: Status reviewed."

        skip_monitoring = state.get("skip_monitoring", False)
        return {
            "last_check_times": last_check_times,
            "veps": veps,
            "general_insights": ["Mock analysis complete."],
            "sheets_need_update": skip_monitoring,
        }

    # Get indexed context for phase-specific analysis
    index_cache_minutes = state.get("index_cache_minutes", 60)
    indexed_context = create_indexed_context(cache_max_age_minutes=index_cache_minutes)

    release_phase = indexed_context.get("release_phase", "unknown")
    release_deadlines = indexed_context.get("release_deadlines", {})
    board_veps = indexed_context.get("board_veps", {})
    phase_detail = indexed_context.get("phase_detail", {})

    # Release boundary for current vs previous-release PR classification
    # (git ancestry for impl PRs; falls back to the previous Code Freeze when
    # the previous release branch cannot be compared - services.release_membership)
    boundary = release_boundary(indexed_context)
    if boundary is not None:
        log(
            "Release boundary for PR classification: previous release "
            f"{boundary.version or 'unknown'}, cutoff {boundary.cutoff.isoformat()}",
            node="analyze_combined",
        )
    else:
        log("Release-aware PR classification disabled: no cycle start date or branch point available", node="analyze_combined", level="WARNING")

    # Extract phase_risks from VEPs for focused analysis
    phase_risks = []
    for vep in veps:
        risk_data = vep.context.phase_risks if hasattr(vep.context, 'phase_risks') else {}
        if risk_data and risk_data.get("has_risks"):
            phase_risks.append({
                "vep_id": vep.tracking_issue_id,
                "vep_name": vep.name,
                "vep_title": vep.title,
                **risk_data
            })

    # Build phase-specific context summary for prompt
    phase_summary = {
        "release_phase": release_phase,
        "release_deadlines": release_deadlines,
        "board_veps_count": len(board_veps),
        "phase_risks_count": len(phase_risks),
    }

    # Build system prompt for comprehensive analysis
    governance_model = _load_governance_model()
    # The next-step example must name the real release: nothing substitutes a
    # placeholder token, so it would reach the LLM and the board verbatim.
    current_release = state.get("current_release") or "the current release"
    system_prompt = f"""You are a VEP governance analyst. Your job is to decide, for each VEP,
whether a maintainer needs to look at it NOW - and if so, why, and what to do about it.
This is an ATTENTION-STEERING task, NOT a merge-probability prediction. Judge everything
against exactly where we are in the release cycle.

RELEASE CONTEXT:
- Phase: {release_phase} (design=pre-EF proposal review, development=EF-CF implementation, stabilization=CF-GA testing, post_release=done)
- Temporal position: {json.dumps(phase_detail, default=str)}
  (days_into_phase / days_left_in_phase / fraction_through_phase 0.0-1.0 / next_freeze = the upcoming freeze;
   use these to calibrate attention - the SAME state is healthy early in a phase and alarming late in it)
- Deadlines: {json.dumps(release_deadlines, default=str)}
- Board VEPs: {len(board_veps)} VEPs on the project board
- Phase-specific risks detected: {len(phase_risks)}

GOVERNANCE MODEL (authoritative reference - anchor your reasoning to this):
{governance_model}

INPUT: Each VEP has raw context data from fetch nodes:
- context.deadline: {{days_until_ef, days_until_cf, ef_passed, cf_passed, vep_merged, target_release}}
- context.activity: {{last_issue_update, last_pr_update, days_since_update, recent_comments, recent_commits}}
- context.compliance: {{pr_state, sig_labels, implementation_prs, template sections}}
- context.exceptions: {{exception_issue_number, exception_issue_state, exception_labels, has_post_ef_commits}}
- context.phase_risks: {{has_risks, phase, proposal_pr, stale_impl_prs, missing_impl_prs, days_to_deadline, risk_level}}
- Each VEP carries "previous_release_work": one fact per impl PR that already
  shipped in the previous release (e.g. "kubevirt#424242 shipped in v1.10").
  Read it as landed work, not current-cycle progress.
- During the design phase each VEP carries "impl_pr_summary" instead of implementation_prs:
  its current-release impl PRs reduced to {{number, title, state, is_draft, blocking_labels,
  waiting_on, waiting_reason, waiting_days, days_since_last_commit,
  days_since_last_human_activity, last_activity_author, recent_activity_bot_only,
  approved_count, changes_requested_unaddressed}}.
  Use it ONLY for the blocked-implementation guard (see RELEASE-AWARENESS in the user
  prompt) - never to judge implementation completeness during design.
- Each PR (enhancement_prs / implementation_prs) carries a "conversation" dict when enriched:
  reviews (each reviewer's latest non-COMMENTED review; a CHANGES_REQUESTED stands until that
  reviewer approves or it is dismissed), approved_count, changes_requested_count,
  changes_requested_unaddressed, unaddressed_by, is_draft, labels, blocking_labels, has_lgtm,
  has_approved, approved_vep_labeled_at (when the approved-vep label was last applied),
  commit_count, waiting_on, waiting_reason, waiting_days,
  days_since_author_activity, days_since_last_human_activity, last_commit_pushed_at,
  recent_comments.
  This is GROUND-TRUTH reviewer sentiment and turn state - prefer it over guessing from
  staleness alone. waiting_on is whose turn it is, computed in code: "author" (draft, own hold,
  failing DCO, needs-rebase, or an unaddressed change request), "reviewers"
  (a push awaits first review or re-review after a change request, or lgtm is missing),
  "approver" (lgtm present, approve missing), or none with reason "approved" (both lgtm and
  approved present - merge-ready, a hold label stays a blocking fact). waiting_days counts
  from when that turn started: the awaiting-review and re-review waits count from the
  author's first push after the latest maintainer engagement (a rebase does not restart
  it unless a maintainer engaged after the answering push), or from ready-for-review when
  no maintainer ever engaged.
  days_since_author_activity and days_since_last_human_activity measure silence
  (pushes and human comments count, slash commands and bot comments do not). A lifecycle
  label in blocking_labels marks dormancy (45+ days stale, 90+ rotten) - a consequence of
  the wait, not whose turn it is.
- tracking_issue (when populated) carries the VEP's own stated plan/criteria in its body - use it
  to judge whether delivered work covers what was promised.
- current_milestone.status / target_stage / promotion_phase are the board's human-set fields.
  "unset" / "unknown" mean the field is empty on the board.
- Each VEP carries code-computed tracker-scope signals:
  - "scope": out | committed | declared | undeclared ("unset" = not computed). "out" means
    the tracker is closed, the owner declined this release, or the targeted stage already
    shipped with nothing new open; apply the governance model's scope table to it ("out"
    caps at "ok" plus a cleanup next step, "undeclared" caps at "watch"). "scope_evidence"
    is the fact the scope was derived from.
  - "resolved_target_stage": the stage this cycle targets (board field, then owner
    statement, then tracker body; "unknown" when none names it). Prefer it over guessing
    the stage from PR titles.
  - "owner_statements": the tracker's human comments with author and date, as quoted
    facts - owner intent often lives only there. Treat them as quotes to reason from,
    not as your own conclusions.
  - "pending_ping": an unanswered ask to the owner (a release-team or enhancements-approver
    comment @-mentioning them) with its age in days - context only. A ping younger than
    the silence threshold is never an attention reason by itself.
  - "owner_silent" / "owner_silent_band": the ask passed the silence threshold (14 days,
    or 7 within three weeks of a freeze); a standing change request on an open PR of the
    VEP, not answered by a later push, counts as the ask too. A silent owner is at most
    "watch", with "owner to confirm the current release or drop it" as the next step -
    only owner_silent_band "needs_attention" (the next freeze is within three weeks) may
    be needs_attention. Never do this date math yourself; trust the band.
  - "post_freeze": the Code-Freeze merge policy, computed in code (null when not
    computed). "in_code_freeze" says the Code Freeze window is in effect - from the
    schedule's Code Freeze to its Code Thaw, when merging rules return to normal (never
    guesswork). "merge_eligible_impl_prs" lists open impl PRs on a freeze merge route:
    approved-vep, or a critical bugfix (kind/bug or kind/flake with
    priority/critical-urgent) - they may merge during the freeze and are awaiting merge,
    NOT incomplete, NOT stale by freeze standards, and NOT lacking an exception (rebase
    churn that re-adds lgtm is routine). "merge_blocked_impl_prs" lists open impl PRs
    without a label route - during the freeze they can merge only via a granted exception
    (check context.exceptions) or by waiting for the thaw.

YOUR ANALYSIS TASKS:

1. DEADLINE RISK ASSESSMENT:
   - Calculate risk level (low/medium/high/critical) based on days to freeze + current progress
   - Flag VEPs at risk of missing deadlines
   - Note if VEP is merged (safe) vs still pending

2. ACTIVITY ANALYSIS:
   - Judge dormancy from the turn state: a PR waiting_on reviewers/approver with a large
     waiting_days and no recent human discussion is stuck, one with recent discussion is alive.
     Slash commands and bot comments are not human activity.
   - Note unusual patterns (burst of activity, sudden silence)
   - Consider activity relative to deadline proximity

3. COMPLIANCE CHECK:
   - Flag blocked PRs: draft, do-not-merge holds, failing DCO, needs-rebase, lifecycle labels
     (conversation.is_draft / blocking_labels, on proposal and implementation PRs alike)
   - Flag missing approvals: an open PR past the author's turn with neither lgtm nor approved
   - Identify incomplete template sections
   - Note implementation PR status

4. CODE FREEZE POLICY (only when post_freeze.in_code_freeze is true):
   - Treat merge_eligible_impl_prs as awaiting merge - do NOT flag them as incomplete,
     stale, or exception-lacking while the freeze lasts.
   - For merge_blocked_impl_prs: check the exception request status (context.exceptions)
     and flag the PR when no exception covers the work - during the freeze it needs a
     label route (approved-vep, or kind/bug or kind/flake with priority/critical-urgent)
     or a granted exception.
   - Validate exception justification if present.

5. ATTENTION ASSESSMENT (FOR EVERY VEP):
   You MUST generate an `attention` object for EVERY VEP, not just flagged ones.
   Skip VEPs marked with "_deterministic_attention" in their analysis - those are pre-assessed.

   Signals that mean "needs_attention": no agreement / going nowhere; stale for a while;
   negative reviewer sentiment; changes requested but unaddressed; no impl PRs late in the
   implementation phase; delivered work doesn't cover the criteria the VEP promised; policy
   violations. "watch" = mildly behind, or normal-for-this-point-in-the-phase but worth
   tracking. "ok" = healthy for where we are in the cycle (see the governance model's phase
   playbook).

   a) attention_level: "needs_attention" | "watch" | "ok"
   b) attention_reasons: list of {{"kind": ..., "text": ...}} - kind is one of
      temporal|review|coverage|compliance|activity|board. Be concrete (PR numbers, day
      counts) - not vague.
   c) health_summary: ONE sentence, human-readable, suitable for a project-board comment.
      Never include a person's name or @handle in it - refer to roles (owner, reviewer,
      release team), like in suggested_action. The owner_statements quotes carry logins,
      but the board comment must not repeat them.
   d) compliance_flags: list of strings for obvious policy violations (may be empty - a
      later workstream fills this in more thoroughly).
   e) suggested_action: the ONE most important next step as "<role> to <action>", where <role>
      is exactly one of: author, reviewer, approver, owner, release team - never a name or
      @handle. Examples: "reviewer to re-review the proposal PR after the latest push",
      "owner to confirm {current_release} or drop it". The board shows it as
      "Next: <role> to <action>." Null only when nobody needs to act.
   f) staleness: {{"days_since_human_activity": int|null}} - derive it from the freshest PR
      `conversation.days_since_last_human_activity` (fall back to
      context.activity.days_since_update if no conversation data).
   g) phase: echo the current release phase string.

   This `attention` object becomes this VEP's entry in the top-level `analyses` list (see task 6).

6. OUTPUT FOR EACH VEP:
   Add ONE entry to the top-level `analyses` list per VEP (skip VEPs with
   "_deterministic_attention" set - those are pre-assessed and must NOT be included):
   - tracking_issue_id: the VEP's tracking_issue_id (GitHub issue number)
   - attention: the object built in task 5
   Do NOT echo back the full VEP object - only tracking_issue_id + attention.

7. GENERAL INSIGHTS (release-wide):
   Return a list of strings covering:
   - Overall release health ("5 of 20 VEPs need attention")
   - Cross-VEP patterns ("Network SIG VEPs are behind")
   - Release-wide recommendations

8. SHEETS UPDATE DECISION:
   Set sheets_need_update=True if:
   - Any VEP has attention_level "needs_attention"
   - Significant status changes detected
   - New compliance or exception issues
   Set to False if only minor internal updates.

IMPORTANT: Generate alerts in the `alerts` field for issues needing attention. Each alert should have:
- subject: Use ONE of these canonical types:
  * "deadline_violation" - freeze deadlines missed/approaching
  * "activity_issue" - stale/inactive VEPs
  * "compliance_issue" - missing labels, approvals, docs
  * "exception_required" - Code-Freeze-blocked impl PR needs a merge route or an exception
  * "general_risk" - cross-domain or urgent blockers
- severity: "low", "medium", "high", "critical"
- vep_id: the tracking_issue_id (GitHub issue number, e.g. 181)
- vep_name: which VEP identifier (e.g. "vep-0181")
- vep_title: the VEP's title/description (e.g. "VPC Networking Support"), truncated to 40 chars if needed
- title: brief alert headline
- message: what's the issue and recommended action

Generate ONE alert per VEP per issue type. Do NOT create multiple alerts for the same VEP
and issue category - consolidate related issues into a single alert."""

    # Log phase risks summary
    log(f"Phase risks count: {len(phase_risks)}, VEPs count: {len(veps)}", node="analyze_combined")

    # Pre-fill deterministic attention for stale VEPs detected by check_phase_risks.
    # These are worst-case: stale (>7d) AND under-reviewed - no LLM needed.
    prefilled_vep_names = _prefill_phase_risk_attention(veps, phase_risks, release_phase, phase_detail)
    if prefilled_vep_names:
        log(f"Pre-filled {len(prefilled_vep_names)} stale VEP(s) with deterministic attention: {', '.join(sorted(prefilled_vep_names))}", node="analyze_combined")

    # Process VEPs in batches to avoid LLM output token limits
    BATCH_SIZE = 7
    all_updated_veps = []
    all_alerts = []
    all_insights = []
    sheets_need_update_any = False

    vep_batches = [veps[i:i + BATCH_SIZE] for i in range(0, len(veps), BATCH_SIZE)]
    log(f"Processing {len(veps)} VEPs in {len(vep_batches)} batch(es) of up to {BATCH_SIZE}", node="analyze_combined")

    for batch_idx, batch_veps in enumerate(vep_batches):
        batch_num = batch_idx + 1
        log(f"Analyzing batch {batch_num}/{len(vep_batches)}: {len(batch_veps)} VEPs ({', '.join(v.name for v in batch_veps)})", node="analyze_combined")

        # Build batch-specific context
        batch_phase_risks = [r for r in phase_risks if r["vep_name"] in {v.name for v in batch_veps}]

        release_schedule = state.get("release_schedule")
        veps_data = [
            _vep_llm_payload(vep, release_phase, boundary) for vep in batch_veps
        ]

        batch_context = {
            "veps": veps_data,
            "release_schedule": release_schedule.model_dump(mode='json') if release_schedule else None,
            "current_release": state.get("current_release"),
            "today": datetime.now(UTC).strftime("%Y-%m-%d"),
            "phase_summary": phase_summary,
            "phase_risks": batch_phase_risks,
        }

        batch_user_prompt = f"""Analyze these VEPs using their combined context data:

PHASE-SPECIFIC RISKS DETECTED ({len(batch_phase_risks)} VEPs in this batch):
{json.dumps(batch_phase_risks, indent=2, default=str) if batch_phase_risks else "None"}

ALL VEPS WITH FULL CONTEXT (batch {batch_num}/{len(vep_batches)}):
{json.dumps(batch_context, indent=2, default=str)}

ANALYSIS INSTRUCTIONS:

For EACH VEP:
1. Review all context fields (deadline, activity, compliance, exceptions, phase_risks) and
   each PR's `conversation` dict.

For EVERY VEP (skip any with "_deterministic_attention" in analysis):
2. Decide attention_level (needs_attention/watch/ok) per the governance model's scope table
   and phase playbook - judge against fraction_through_phase / days_left_in_phase, not a
   fixed rule.
3. List concrete attention_reasons (PR numbers, day counts, unaddressed change requests).
4. Write a one-sentence health_summary suitable for a board comment.
5. Note any obvious compliance_flags (policy checklist violations).
6. Give one suggested_action as "<role> to <action>" (role: author, reviewer, approver,
   owner, release team), or null when nobody needs to act.
7. Populate staleness from PR conversation data (fallback: context.activity.days_since_update).
8. Add ONE entry to `analyses`: {{"tracking_issue_id": <this VEP's tracking_issue_id>,
   "attention": {{attention_level, attention_reasons, health_summary, compliance_flags,
   suggested_action, staleness, phase}}}}.

RELEASE-AWARENESS: an impl PR that shipped in the previous release is NOT current-release
progress. Membership follows git ancestry, not dates: a PR merged to main at or before the
previous release's branch point, or backported to that release branch before its GA,
shipped in the previous release - each VEP's previous_release_work lists those PRs as
facts, and during design phase impl_pr_summary covers only the current-release ones.
Proposal PRs merged before the previous Code Freeze are previous-release work. Ignore
previous-release PRs when judging completeness - only current-release PRs matter.
EXCEPTION: a proposal merged or approved before the cycle start still covers the design
requirement for the stage it targeted (governance model, "Already-designed and landed
work") - a newly opened proposal PR is not required once the targeted stage's design is
merged/approved. That shortcut is VOID whenever either guard fails:
(a) STAGE GAP: the cycle targets a stage NEWER than the merged designs - e.g. designs
    merged a Beta graduation but the cycle target is GA. Infer the targeted stage from
    proposal PR titles, the tracking issue's stage/timeline body, and impl PR titles
    (a "graduate X to GA" impl PR means GA is the target). Earlier-stage merges do NOT
    cover the new stage: if no open or merged proposal defines the new stage's
    requirements, flag the gap.
(b) BLOCKED IMPL: the targeted stage's implementation is demonstrably blocked - an open
    current-release impl PR that is a draft or carries blocking labels (do-not-merge/*,
    needs-rebase, failing DCO, lifecycle/*) in impl_pr_summary, or stalled (no commits for
    a month+, no approvals, bot-only activity). Bot accounts are NOT human activity: a
    recent comment by a lifecycle bot (e.g. kubevirt-commenter-bot applying
    lifecycle/rotten) on an otherwise silent PR is itself a blocker signal, not freshness.
During design phase, do NOT judge implementation completeness and do NOT expect impl PRs
to exist - but impl PR blockers still count via guard (b). Each VEP's impl_pr_summary
lists its current-release impl PRs exactly for that guard; full implementation_prs are
intentionally stripped from VEP data during design phase.

For VEPs where ALL current-release implementation PRs are merged (or the VEP itself is
merged / we are past the relevant freeze): attention_level = "ok" - these VEPs are on
track or fully landed. This shortcut never overrides guard (b): an open impl PR with
blocking labels, or stalled for months with bot-only activity, means the work is NOT
landed - such a VEP is at least "watch".

For ALL VEPs:
9. Generate alerts for issues needing attention.

Return `analyses` (one entry per VEP with tracking_issue_id + attention object, omitting
VEPs with "_deterministic_attention" set), `general_insights`, `alerts`, and
`sheets_need_update`. Do NOT echo back full VEP objects."""

        try:
            # ANALYZE_USE_TOOLS=False (default) makes this a direct structured-
            # output call: no GitHub tools bound, no MCP server spawned.
            result = invoke_llm_check(
                "analyze_combined", batch_context, system_prompt, batch_user_prompt,
                AnalyzeAttentionResponse, use_tools=ANALYZE_USE_TOOLS,
            )

            # Merge the LLM's lean attention updates onto the ORIGINAL VEP objects
            # (matched by tracking_issue_id) - the LLM no longer echoes full VEPInfo.
            originals_by_id = {vep.tracking_issue_id: vep for vep in batch_veps}
            merged_count = 0
            for update in result.analyses:
                original = originals_by_id.get(update.tracking_issue_id)
                if original is None:
                    log(f"Batch {batch_num}: LLM returned attention for unknown tracking_issue_id {update.tracking_issue_id}",
                        node="analyze_combined", level="WARNING")
                    continue
                orig_analysis = original.analysis if hasattr(original, 'analysis') and original.analysis else {}
                if orig_analysis.get("_deterministic_attention"):
                    # Deterministic prefill wins - don't let the LLM overwrite it.
                    continue
                original.analysis = orig_analysis or {}
                original.analysis["attention"] = update.attention.model_dump(mode="json")
                merged_count += 1

            all_updated_veps.extend(batch_veps)
            all_alerts.extend(result.alerts)
            all_insights.extend(result.general_insights)
            if result.sheets_need_update:
                sheets_need_update_any = True

            log(f"Batch {batch_num} complete: {merged_count}/{len(batch_veps)} VEPs got LLM attention, {len(result.alerts)} alerts", node="analyze_combined")

        except (RuntimeError, ValueError, TypeError, KeyError) as e:
            log(f"Batch {batch_num} failed: {e}. Preserving original VEPs.", node="analyze_combined", level="WARNING")
            all_updated_veps.extend(batch_veps)

    updated_veps = all_updated_veps

    # Generate fallback attention for VEPs that LLM genuinely dropped or failed.
    # This should be rare - LLM generates attention for all VEPs, and stale
    # VEPs get deterministic attention pre-filled.
    fallback_count = 0
    for vep in updated_veps:
        if not hasattr(vep, 'analysis') or not vep.analysis or not vep.analysis.get("attention"):
            if not hasattr(vep, 'analysis') or vep.analysis is None:
                vep.analysis = {}
            fallback_count += 1
            try:
                attention = _generic_fallback_attention(vep, release_phase, phase_detail, boundary)
                _set_vep_attention(vep, attention)
                log(f"Generated fallback attention for {vep.name}: {vep.analysis['attention']['attention_level']}", node="analyze_combined", level="DEBUG")
            except (ValueError, TypeError, ValidationError) as e:
                log(f"Fallback attention failed for {vep.name}: {e}", node="analyze_combined", level="WARNING")

    if fallback_count > 0:
        log(f"Fallback attention generated for {fallback_count} VEP(s) (LLM did not produce attention for these)", node="analyze_combined", level="WARNING")

    # Force "ok" once nothing is left open for the current release - regardless
    # of what the LLM/fallback guessed.
    for vep in updated_veps:
        try:
            _apply_all_merged_shortcut(vep, release_phase, boundary)
        except (ValueError, TypeError, ValidationError) as e:
            log(f"Landed shortcut failed for {vep.name}: {e}", node="analyze_combined", level="WARNING")

    # Determine sheets update need
    skip_monitoring = state.get("skip_monitoring", False)
    sheets_need_update = True if skip_monitoring else sheets_need_update_any

    # Count VEPs with attention assessments
    attention_count = sum(
        1 for vep in updated_veps
        if hasattr(vep, 'analysis') and vep.analysis and vep.analysis.get("attention")
    )

    # Log results. Use the accumulated lists, not the last batch's result -
    # `result` is unbound when every batch raised.
    if all_alerts:
        log(f"Analysis generated {len(all_alerts)} alert(s)", node="analyze_combined")
    if all_insights:
        log(f"Generated {len(all_insights)} general insight(s)", node="analyze_combined")
    vep_summary_table = []
    if attention_count > 0:
        log(f"Attention assessments: {attention_count} VEP(s)", node="analyze_combined")

        # Log VEPs needing attention
        needs_attention_veps = []
        for vep in updated_veps:
            if hasattr(vep, 'analysis') and vep.analysis and vep.analysis.get("attention"):
                attn = vep.analysis["attention"]
                level = attn.get("attention_level")

                if level == AttentionLevel.NEEDS_ATTENTION.value:
                    needs_attention_veps.append(f"{vep.name} ({level})")

        if needs_attention_veps:
            log(f"VEPs needing attention: {', '.join(needs_attention_veps)}", node="analyze_combined", level="WARNING")

        # Build and log VEP summary table for visibility
        # Also stored in state so downstream nodes (send_slack, send_email) reuse it
        try:
            vep_summary_table = build_vep_summary_table(updated_veps, indexed_context)
            if vep_summary_table:
                log("=" * 80, node="analyze_combined")
                log("VEP SUMMARY TABLE (Post-Analysis)", node="analyze_combined")
                log("=" * 80, node="analyze_combined")

                table_text = build_markdown_table(vep_summary_table)
                for line in table_text.split("\n"):
                    log(line, node="analyze_combined")

                log("=" * 80, node="analyze_combined")

                # Log attention-level summary
                red_count = sum(1 for row in vep_summary_table if row["urgency"] == "RED")
                yellow_count = sum(1 for row in vep_summary_table if row["urgency"] == "YELLOW")
                green_count = sum(1 for row in vep_summary_table if row["urgency"] == "GREEN")
                log(f"Summary: {red_count} NEEDS ATTENTION (RED), {yellow_count} WATCH (YELLOW), {green_count} OK (GREEN)", node="analyze_combined")
        except (RuntimeError, ValueError, TypeError, KeyError) as e:
            log(f"Failed to build VEP summary table: {e}", node="analyze_combined", level="WARNING")

    log(f"Sheets update needed: {sheets_need_update}", node="analyze_combined")

    return {
        "last_check_times": last_check_times,
        "veps": updated_veps,
        "alerts": all_alerts,  # Pass alerts to alert_summary for notification
        "general_insights": all_insights,
        "sheets_need_update": sheets_need_update,
        "vep_summary_table": vep_summary_table,
    }
