"""Analysis node - performs ALL reasoning about VEP status and generates alerts.

This is the ONLY analysis node. Fetch nodes (check_*) only gather raw data.
This node has access to ALL context at once and does holistic reasoning.
"""

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from config.config import ANALYZE_USE_TOOLS
from nodes.alert_formatting import (
    build_markdown_table,
    build_vep_summary_table,
    row_verdict,
)
from nodes.check_compliance import COMPLIANCE_FIELDS
from services.comment_contract import (
    COMMENT_RULES,
    auto_comment,
    build_fact_sheet,
    person_logins,
    render_comment,
    validate_comment,
)
from services.indexer import create_indexed_context, is_blocking_label, is_bot_login
from services.llm_helper import invoke_llm_check
from services.release_membership import (
    ReleaseBoundary,
    classify_prs_by_release,
    release_boundary,
)
from services.response_models import (
    AnalyzeAttentionResponse,
    AttentionLevel,
    CommentRewriteResponse,
    VEPAttention,
)
from services.urgency import (
    NEEDS_ATTENTION,
    OK,
    WATCH,
    compute_urgency,
    days_to_next_freeze,
    vep_freeze_facts,
)
from services.utils import log
from state import PRInfo, RelatedVEP, VEPState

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


def _impl_pr_summary(vep, boundary: ReleaseBoundary | None, now: datetime) -> list[dict[str, Any]]:
    """Compact current-release impl-PR view for the design-phase LLM context.

    Full implementation_prs are stripped during design phase (implementation
    never affects the level before VEP Freeze); the summary keeps impl PR
    titles and state visible so the model can infer the cycle's targeted
    stage from them (the STAGE GAP check) - the only design-phase use the
    prompt allows.
    """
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
    vanish from the LLM's view; these facts keep the previous-release
    membership rule judgeable without leaking the full PR list.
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


def _set_vep_attention(vep, attention: dict[str, Any]) -> None:
    """Validate/coerce an attention dict via VEPAttention and store it on the VEP.

    `analysis` stays an untyped dict; this is the single choke point that
    guarantees whatever lands under `analysis["attention"]` matches the
    VEPAttention contract, whether it came from the LLM or was computed.
    """
    if not hasattr(vep, 'analysis') or vep.analysis is None:
        vep.analysis = {}
    validated = VEPAttention.model_validate(attention)
    vep.analysis["attention"] = validated.model_dump(mode="json")


_LEVEL_STEP = {OK: 0, WATCH: 1, NEEDS_ATTENTION: 2}
_STEP_LEVEL = {0: OK, 1: WATCH, 2: NEEDS_ATTENTION}


def _phase_facts(indexed_context: dict[str, Any], release_deadlines: dict[str, Any],
                 now: datetime) -> dict[str, Any]:
    """The schedule-relative inputs of the deterministic level computation."""
    cycle_start = indexed_context.get("cycle_start_date")
    try:
        cycle_start_date = date.fromisoformat(str(cycle_start)[:10]) if cycle_start else None
    except (ValueError, TypeError):
        cycle_start_date = None
    days_to_cf = None
    cf_value = release_deadlines.get("code_freeze")
    if cf_value:
        try:
            days_to_cf = (date.fromisoformat(str(cf_value)[:10]) - now.date()).days
        except (ValueError, TypeError):
            days_to_cf = None
    return {
        "fraction_through_phase": (indexed_context.get("phase_detail") or {}).get("fraction_through_phase"),
        "days_to_next_freeze": days_to_next_freeze(release_deadlines, now),
        "days_to_code_freeze": days_to_cf,
        "cycle_start_date": cycle_start_date,
    }


def _apply_level_protocol(vep, update, prev_attention: dict[str, Any] | None,
                          counters: dict[str, int]) -> None:
    """Merge one LLM attention update onto the code-computed level.

    The LLM may keep the computed level or move it exactly one step, and a
    move must carry a reason code; anything wider or uncoded is rejected
    back to the computed level, as is an IMPL_BLOCKED move during the
    design phase (implementation never sets the level before VEP Freeze).
    Hysteresis: while the computed level is unchanged, a move only takes
    effect once it repeats across two runs (the previous attempt direction
    is read from the state cache), so LLM flip-flopping never reaches the
    board. Fresh facts (a changed computed level) apply immediately. All
    outcomes are counted.
    """
    computed = (vep.analysis or {}).get("attention") or {}
    det_level = computed.get("computed_level") or computed.get("attention_level")
    llm_level = update.attention.attention_level.value
    delta = _LEVEL_STEP.get(llm_level, 0) - _LEVEL_STEP.get(det_level, 0)

    if delta == 0:
        attention = update.attention.model_dump(mode="json")
        attention["computed_level"] = det_level
        attention["comment_source"] = "llm"
        _set_vep_attention(vep, attention)
        return

    counters["attempted"] += 1
    if abs(delta) > 1:
        counters["clamped"] += 1
        log(f"{vep.name}: LLM level {llm_level} vs computed {det_level} is more than one step, "
            f"keeping the computed level", node="analyze_combined", level="WARNING")
        return

    reason_code = update.attention.level_move_reason
    if reason_code is None:
        counters["rejected"] += 1
        log(f"{vep.name}: LLM moved the level to {llm_level} without a reason code, "
            f"keeping the computed level", node="analyze_combined", level="WARNING")
        return

    if reason_code == "IMPL_BLOCKED" and computed.get("phase") == "design":
        counters["rejected"] += 1
        log(f"{vep.name}: LLM move {reason_code} to {llm_level} rejected in the design phase "
            f"(implementation never sets the level before VEP Freeze), "
            f"keeping the computed level", node="analyze_combined", level="WARNING")
        return

    prev_computed = (prev_attention or {}).get("computed_level")
    prev_move = (prev_attention or {}).get("level_move") or {}
    held = (prev_computed == det_level
            and prev_move.get("direction") != delta)
    if held:
        counters["held"] += 1
        log(f"{vep.name}: LLM move {reason_code} to {llm_level} held by hysteresis "
            f"(computed level unchanged)", node="analyze_combined")
        # The attempt is recorded so the same direction next run applies.
        computed["level_move"] = {"direction": delta, "reason_code": reason_code, "applied": False}
        _set_vep_attention(vep, computed)
        return

    counters["applied"] += 1
    attention = update.attention.model_dump(mode="json")
    attention["attention_level"] = _STEP_LEVEL[_LEVEL_STEP[det_level] + delta]
    attention["computed_level"] = det_level
    attention["level_move"] = {"direction": delta, "reason_code": reason_code, "applied": True}
    attention["comment_source"] = "llm"
    _set_vep_attention(vep, attention)
    log(f"{vep.name}: LLM moved the level {det_level} -> {attention['attention_level']} "
        f"({reason_code})", node="analyze_combined")


def _apply_all_merged_shortcut(vep, release_phase: str, boundary: ReleaseBoundary | None) -> bool:
    """Force attention to "ok" once nothing is left open for the current release.

    Mirrors the pre-attention-contract "fully landed" shortcut: regardless of
    what the LLM (or fallback) guessed, a VEP with no open current-release
    implementation PRs is on track. No-op during design phase (impl PRs are
    irrelevant there), when there's no attention assessment yet, or when an
    in-scope VEP missed VEP Freeze (no current-cycle VEP PR merged and no
    exception - a violation however the impl PRs stand; out-of-scope VEPs
    compute ok via the scope cap and the violation does not apply to them).
    Returns whether the level was reset; a reset replaces any recorded LLM
    move with a SETTLED one so the move counters stay honest.
    """
    if release_phase == "design":
        return False
    if not hasattr(vep, 'analysis') or not vep.analysis or not vep.analysis.get("attention"):
        return False
    if vep_freeze_facts(vep).missed_vep_freeze and vep.scope != "out":
        return False

    effective_prs = _classify_effective_impl_prs(vep, boundary)
    if not effective_prs:
        return False
    if any(pr.state == "open" for pr in effective_prs):
        return False

    attn = vep.analysis["attention"]
    if attn.get("attention_level") == AttentionLevel.OK.value:
        return False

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
        "computed_level": attn.get("computed_level"),
        "level_move": {"direction": -1, "reason_code": "SETTLED", "applied": True},
    })
    log(f"Landed shortcut for {vep.name}: {old_level} -> ok (all impl PRs merged/closed)", node="analyze_combined")
    return True


def _computed_state(vep) -> tuple[str | None, str | None]:
    """A VEP's computed level and the first fact behind it."""
    attention = (vep.analysis or {}).get("attention") or {}
    reasons = attention.get("attention_reasons") or []
    return attention.get("computed_level"), (reasons[0].get("text") if reasons else None)


def _related_line(related: RelatedVEP, computed: tuple[str | None, str | None] | None) -> str:
    """One line per related VEP: how the two are linked, then the related
    VEP's own code-computed state this cycle."""
    facts = [f"on this board, Status {related.status}" if related.on_board
             else "not on this release's board"]
    if related.scope:
        facts.append(f"scope {related.scope}")
    if related.target_stage and related.target_stage != "unknown":
        facts.append(f"target {related.target_stage}")
    facts.append(f"tracker {related.tracker_state}")
    state = ", ".join(facts)
    level, reason = computed or (None, None)
    if level:
        state += f"; computed level {level}" + (f": {reason}" if reason else "")
    links = "; ".join(related.evidence[:3])
    return f'VEP {related.tracking_issue_id} "{related.title[:80]}" ({links}): {state}'


def _vep_llm_payload(vep, release_phase: str, boundary: ReleaseBoundary | None,
                     computed_states: dict[int, tuple[str | None, str | None]] | None = None,
                     *, now: datetime) -> dict[str, Any]:
    """One VEP's analysis input: the model dump plus derived facts, minus
    data the LLM must not see.

    Raw board impl_prs are stripped to prevent backport PR leaks (the
    filtered implementation_prs field is the authoritative source). During
    the design phase, full implementation_prs are also stripped
    (implementation never affects the level before VEP Freeze) but replaced
    with a compact impl_pr_summary so the targeted-stage inference stays
    applicable.
    Raw tracker comments are stripped too - the filtered owner_statements
    carry them as quoted facts. The prior `analysis` (including the
    previous urgency) is stripped as well: previous levels are change-
    detection state for the code, never prompt context - feeding them
    back invites the model to defend its own past verdicts. The
    compliance context keeps only the facts check_compliance fetches:
    state caches written before it stopped fetching PR lists still carry
    them, and PR facts come from the attribution layer alone.

    Related VEPs become one line each; `computed_states` (tracking id ->
    computed level and its first fact, this cycle) adds the level of every
    related VEP analyzed this run.
    """
    d = vep.model_dump(mode='json')
    d.pop("analysis", None)
    compliance = (d.get("context") or {}).get("compliance")
    if compliance:
        d["context"]["compliance"] = {k: v for k, v in compliance.items() if k in COMPLIANCE_FIELDS}
    d["related_veps"] = [
        _related_line(related, (computed_states or {}).get(related.tracking_issue_id))
        for related in vep.related_veps
    ]
    d["previous_release_work"] = _previous_release_work(vep, boundary)
    if release_phase == "design":
        d.pop("implementation_prs", None)
        d["impl_pr_summary"] = _impl_pr_summary(vep, boundary, now)
    attention = (vep.analysis or {}).get("attention") or {}
    if attention:
        d["computed_attention"] = {
            "level": attention.get("computed_level") or attention.get("attention_level"),
            "reasons": [r.get("text") for r in attention.get("attention_reasons") or []],
            "next_step": attention.get("suggested_action"),
        }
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


_REWRITE_SYSTEM_PROMPT = f"""You rewrite VEP project-board comments that failed validation.

Each item gives a VEP's fact_sheet, its attention level with the reasons behind it, the
rejected comment and the exact rules it broke. For EVERY item return its tracking_issue_id
with a new health_summary and suggested_action that fix every violation and still explain
the attention level.

{COMMENT_RULES}"""


def _enforce_comment_contract(veps, computed_attention: dict[int, dict[str, Any]],
                              fact_sheets: dict[int, dict[str, Any]]) -> None:
    """Make every VEP's board comment satisfy the contract (services.comment_contract).

    LLM comments are validated in code. The failed ones go back to the LLM
    once, in one call, with their violations. A comment that still fails -
    or one whose text came from code (the LLM dropped the VEP, its level
    move was rejected or held, the landed shortcut reset it) - is replaced
    by the "(auto)" template built from the computed verdict and the fact
    sheet. Levels are never touched here.
    """
    logins = {vep.tracking_issue_id: person_logins(vep) for vep in veps}
    llm_written = 0
    failed: dict[int, list[str]] = {}
    for vep in veps:
        attention = vep.analysis["attention"]
        if attention.get("comment_source") != "llm":
            continue
        llm_written += 1
        comment = render_comment(attention.get("health_summary"), attention.get("suggested_action"))
        errors = validate_comment(comment, fact_sheets[vep.tracking_issue_id], logins[vep.tracking_issue_id])
        if errors:
            failed[vep.tracking_issue_id] = errors
            log(f"{vep.name}: board comment failed validation ({'; '.join(errors)}): {comment!r}",
                node="analyze_combined", level="WARNING")

    rewrites = _rewrite_comments(veps, failed, fact_sheets, logins) if failed else {}

    auto = 0
    for vep in veps:
        vep_id = vep.tracking_issue_id
        attention = dict(vep.analysis["attention"])
        if vep_id in rewrites:
            attention["health_summary"], attention["suggested_action"] = rewrites[vep_id]
            attention["comment_source"] = "llm_retry"
        elif attention.get("comment_source") == "llm" and vep_id not in failed:
            continue
        else:
            attention["health_summary"], attention["suggested_action"] = auto_comment(
                computed_attention[vep_id], attention, fact_sheets[vep_id])
            attention["comment_source"] = "auto"
            auto += 1
        _set_vep_attention(vep, attention)

    after_rewrite = len(failed) - len(rewrites)
    log(f"Board comments: {llm_written} written by the LLM, {len(failed)} failed validation, "
        f"{len(rewrites)} fixed by the rewrite, {auto} (auto) ({after_rewrite} after a failed "
        f"rewrite, {auto - after_rewrite} without an LLM comment)", node="analyze_combined")


def _rewrite_comments(veps, failed: dict[int, list[str]], fact_sheets: dict[int, dict[str, Any]],
                      logins: dict[int, set[str]]) -> dict[int, tuple[str, str]]:
    """One batched LLM call rewriting the failed comments. Returns the
    rewrites that pass validation, as (health_summary, suggested_action)."""
    items = []
    for vep in veps:
        if vep.tracking_issue_id not in failed:
            continue
        attention = vep.analysis["attention"]
        items.append({
            "tracking_issue_id": vep.tracking_issue_id,
            "attention_level": attention.get("attention_level"),
            "attention_reasons": [r.get("text") for r in attention.get("attention_reasons") or []],
            "fact_sheet": fact_sheets[vep.tracking_issue_id],
            "rejected_comment": render_comment(attention.get("health_summary"),
                                               attention.get("suggested_action")),
            "violations": failed[vep.tracking_issue_id],
        })
    context = {"comments": items}
    user_prompt = f"""Rewrite these {len(items)} board comment(s):

{json.dumps(context, indent=2, default=str)}

Return `comments`: one {{tracking_issue_id, health_summary, suggested_action}} per item."""
    log(f"Rewriting {len(items)} board comment(s) that failed validation", node="analyze_combined")
    try:
        result = invoke_llm_check("analyze_combined", context, _REWRITE_SYSTEM_PROMPT, user_prompt,
                                  CommentRewriteResponse, use_tools=False)
    except (RuntimeError, ValueError, TypeError, KeyError) as e:
        log(f"Board comment rewrite failed: {e}", node="analyze_combined", level="WARNING")
        return {}

    rewrites = {}
    for rewrite in result.comments:
        vep_id = rewrite.tracking_issue_id
        if vep_id not in failed:
            continue
        comment = render_comment(rewrite.health_summary, rewrite.suggested_action)
        errors = validate_comment(comment, fact_sheets[vep_id], logins[vep_id])
        if errors:
            log(f"VEP {vep_id}: rewritten board comment still fails ({'; '.join(errors)}): {comment!r}",
                node="analyze_combined", level="WARNING")
            continue
        rewrites[vep_id] = (rewrite.health_summary, rewrite.suggested_action)
    return rewrites


def analyze_combined_node(state: VEPState) -> Any:
    """Analyze all VEPs using their combined context data.

    This is the ONLY analysis node in the pipeline. It:
    1. Receives VEPs with raw context from all fetch nodes:
       - vep.context.deadline: days to EF/CF, freeze status, target release
       - vep.context.activity: last updates, recent events, staleness
       - vep.context.compliance: PR status, labels, template completeness
       - vep.context.exceptions: exception issues, post-Enhancement-Freeze activity
    2. Computes each VEP's attention level in code (services.urgency - the
       rubric as a function of scope, owner silence, PR turn state and
       release membership), then asks the LLM to write the verdict around
       that anchor: it may keep the level or move it one step with a
       reason code (moves are clamped, coded and counted, with hysteresis
       against flip-flopping). VEPs the LLM drops keep the computed
       verdict.
    3. Performs holistic reasoning anchored to docs/governance-model.md:
       - Code Freeze window: only approved-vep, critical-bugfix or
         exception-covered impl PRs may merge (see the code-computed
         post_freeze fact - never guess the freeze state)
    4. Updates vep.analysis with combined insights and an attention verdict
       (see services.response_models.VEPAttention) - the agent steers
       maintainer attention, it does not predict merge probability. The
       board comment is written only from each VEP's fact sheet and checked
       in code (services.comment_contract): failures get one batched
       rewrite, then a code template marked "(auto)".
    5. Generates alerts for issues that need attention
    6. Determines if sheets need updating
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
    # cycle_start is the earliest schedule row, which picks up unrelated
    # dates that predate the real cycle: the prompt keeps the freeze dates
    # only. The cycle position reaches the model through phase_detail, and
    # the code reads the authoritative cycle_start_date separately.
    prompt_deadlines = {k: v for k, v in release_deadlines.items() if k != "cycle_start"}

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

    # Compute every VEP's attention level in code before the LLM runs: the
    # computed verdict is the anchor the LLM may adjust by one level, and
    # the fallback for VEPs the LLM drops. The previous run's level (from
    # the code-only memory fetch_veps threads through, or a state-cache
    # warm start) is captured first - it feeds the hysteresis check in
    # code, never the prompt.
    now = state.get("analysis_now") or datetime.now(UTC)
    phase_facts = _phase_facts(indexed_context, release_deadlines, now)
    prev_attention: dict[int, dict[str, Any] | None] = {}
    computed_attention: dict[int, dict[str, Any]] = {}
    for vep in veps:
        prior = (vep.analysis or {}) if hasattr(vep, "analysis") else {}
        # A final attention from a state-cache warm start is fresher than
        # the fetch-threaded memory of the cycle before it.
        prev_attention[vep.tracking_issue_id] = (
            prior.get("attention") or prior.get("previous_attention"))
        try:
            computed = compute_urgency(vep, release_phase, phase_facts, boundary, now)
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            # Fail visibly: a dropped computation must not render as a
            # silent green board row.
            log(f"Computed urgency failed for {vep.name}: {e}", node="analyze_combined", level="WARNING")
            computed = {
                "attention_level": WATCH,
                "attention_reasons": [_reason("activity", "Computed urgency failed; defaulting to watch.")],
                "health_summary": "Computed urgency failed.",
                "suggested_action": "release team to check this VEP by hand",
                "staleness": {"days_since_human_activity": None},
                "phase": release_phase,
            }
        computed["computed_level"] = computed["attention_level"]
        _set_vep_attention(vep, computed)
        computed_attention[vep.tracking_issue_id] = dict(vep.analysis["attention"])

    # The board's PR fields do not depend on the LLM: build the summary rows
    # first, so each VEP's fact sheet lists exactly the PRs its Proposal PRs
    # and Impl PRs fields will show - the only PRs its comment may cite.
    # The verdict columns are refreshed once the comments are final.
    try:
        vep_summary_table = build_vep_summary_table(veps, indexed_context)
    except (RuntimeError, ValueError, TypeError, KeyError) as e:
        log(f"Failed to build VEP summary table: {e}", node="analyze_combined", level="WARNING")
        vep_summary_table = []
    rows_by_vep = {row["vep_number"]: row for row in vep_summary_table}
    fact_sheets = {vep.tracking_issue_id: build_fact_sheet(vep, rows_by_vep.get(vep.tracking_issue_id), now)
                   for vep in veps}

    # Second pass of the cross-VEP context: with every computed level in
    # place, each related VEP's state line can carry it. Captured before the
    # batches, which replace the attention with the LLM's.
    computed_states = {vep.tracking_issue_id: _computed_state(vep) for vep in veps}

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
        "release_deadlines": prompt_deadlines,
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
- Deadlines: {json.dumps(prompt_deadlines, default=str)}
- Board VEPs: {len(board_veps)} VEPs on the project board
- Phase-specific risks detected: {len(phase_risks)}

GOVERNANCE MODEL (authoritative reference - anchor your reasoning to this):
{governance_model}

INPUT: Each VEP has raw context data from fetch nodes:
- context.deadline: {{days_until_ef, days_until_cf, ef_passed, cf_passed, vep_merged, target_release}}
- context.activity: {{last_issue_update, last_pr_update, days_since_update, recent_comments, recent_commits}}
- context.compliance: {{sig_labels, release_labels, other_labels, template sections}}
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
  Use it ONLY to infer the cycle's targeted stage (the STAGE GAP check in RELEASE-AWARENESS
  in the user prompt) - never to judge implementation completeness or health during design.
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
- Each VEP carries "computed_attention": the attention level computed in code from the
  measured facts (scope, silence, turn state, phase position), with the facts behind it
  and its next step. It is the rubric's verdict - the anchor your own attention_level
  must keep or move by exactly one level (see task 5).
- Each VEP carries "fact_sheet": the facts its board comment may state (see BOARD COMMENT
  CONTRACT) - tracker, related_veps (the only other VEPs a comment may name), board_status,
  scope, target_stage, pending_ask_days, and the PRs the board's PR fields show
  (proposal_prs, impl_prs), each with number and state; merged
  ones with merged_on, open ones with turn (author | reviewer | approver | null when fully
  approved), turn_reason, waiting_days and days_since_maintainer_engagement.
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
    VEP, not answered by a later push, counts as the ask too - during the design phase
    only on proposal PRs. A silent owner is at most "watch", with "owner to confirm the
    current release or drop it" as the next step - during the design phase, "owner to
    answer the pending ask" once this cycle's design PR is merged. Only owner_silent_band
    "needs_attention" (the next freeze is within three weeks) may be needs_attention,
    and, during the design phase, never for a merged design: the freeze the band
    escalates for is already met. Never do this date math yourself; trust the band.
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
- Each VEP carries "related_veps": one line per other VEP the index links to this one, computed
  in code - first how they are linked (a GitHub sub-issue link, a tracker or proposal naming
  the other VEP or linking its proposal, a proposal editing the other VEP's design directory,
  with the quoted text where there is one), then that VEP's own state this cycle (board
  Status, scope, target stage, tracker state, and its computed level with the fact behind it).
  A related VEP's state can matter here: a child cannot land before a stalled parent design.
  Only the listed links exist - never infer a relation from similar titles.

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
     (conversation.is_draft / blocking_labels, on proposal PRs always, on implementation
     PRs only outside the design phase)
   - Flag missing approvals: an open PR past the author's turn with neither lgtm nor approved
   - Identify incomplete template sections
   - Note implementation PR status outside the design phase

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

   THE LEVEL IS COMPUTED IN CODE. Each VEP's computed_attention.level is the rubric's
   verdict from the measured facts. Your attention_level must either KEEP it or move it
   by EXACTLY ONE level (ok <-> watch <-> needs_attention). Wider or uncoded moves are
   rejected. A move REQUIRES a level_move_reason, one of:
   - CONTESTED (+1): an approver or SIG objection stands with no revision addressing it -
     the direction itself is disputed.
   - STAGE_GAP (+1): the merged or approved design does not cover the cycle's targeted
     stage - a new stage needs its own proposal.
   - IMPL_BLOCKED (+1): the implementation is demonstrably blocked or stalled beyond what
     the computed facts captured - never during the design phase.
   - UNRESOLVED (+1): an open decision or long-parked state the code cannot see (e.g.
     parked at a stage for several releases, a hanging question to the team).
   - PROGRESSING (-1): visible progress or health the computed facts under-weight.
   - SETTLED (-1): the work is landed or the thread is closed, nothing pending - the
     computed facts read stale context.
   Moves are counted and held to a hysteresis check, so move a level only when the code
   is genuinely wrong. Everything else in the attention object is yours to write, and it
   must be consistent with the level you return.

   "watch" = mildly behind, or normal-for-this-point-in-the-phase but worth tracking.
   "ok" = healthy for where we are in the cycle (see the governance model's phase
   playbook).

   a) attention_level: "needs_attention" | "watch" | "ok" - computed_attention.level kept
      or moved by one step as above.
   b) attention_reasons: list of {{"kind": ..., "text": ...}} - kind is one of
      temporal|review|coverage|compliance|activity|board. Be concrete (PR numbers, day
      counts) - not vague.
   c) health_summary: ONE sentence of fact from the fact_sheet, human-readable, the first
      half of the board comment (see BOARD COMMENT CONTRACT below). Never include a person's
      name or @handle in it - refer to roles (owner, reviewer, release team), like in
      suggested_action. The owner_statements quotes carry logins, but the board comment
      must not repeat them. When a related VEP's state affects this
      VEP (e.g. its parent's design is stalled or contested, or a dependency is out of
      scope), say so and name it as "VEP <number>".
   d) compliance_flags: list of strings for obvious policy violations (may be empty - a
      later workstream fills this in more thoroughly).
   e) suggested_action: the ONE most important next step as "<role> to <action>", where <role>
      is exactly one of: author, reviewer, approver, owner, release team - never a name or
      @handle. Examples: "reviewer to re-review the proposal PR after the latest push",
      "owner to confirm {current_release} or drop it". The board shows it as
      "Next: <role> to <action>." Always set - when the VEP is healthy, name the step that
      keeps it moving (e.g. the open PR's turn in the fact_sheet).
   f) staleness: {{"days_since_human_activity": int|null}} - derive it from the freshest PR
      `conversation.days_since_last_human_activity` (fall back to
      context.activity.days_since_update if no conversation data).
   g) phase: echo the current release phase string.
   h) level_move_reason: the reason code above, set exactly when your attention_level
      differs from computed_attention.level.

   This `attention` object becomes this VEP's entry in the top-level `analyses` list (see task 6).

{COMMENT_RULES}

6. OUTPUT FOR EACH VEP:
   Add ONE entry to the top-level `analyses` list per VEP:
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

    # Process VEPs in batches to avoid LLM output token limits
    BATCH_SIZE = 7
    move_counters = {"attempted": 0, "applied": 0, "held": 0, "rejected": 0, "clamped": 0}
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
            {**_vep_llm_payload(vep, release_phase, boundary, computed_states, now=now),
             "fact_sheet": fact_sheets[vep.tracking_issue_id]}
            for vep in batch_veps
        ]

        batch_context = {
            "veps": veps_data,
            "release_schedule": release_schedule.model_dump(mode='json') if release_schedule else None,
            "current_release": state.get("current_release"),
            "today": now.strftime("%Y-%m-%d"),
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

For EVERY VEP:
2. Decide attention_level (needs_attention/watch/ok): keep computed_attention.level, or
   move it exactly one level with a level_move_reason (see task 5 in the system prompt).
3. List concrete attention_reasons (PR numbers, day counts, unaddressed change requests).
4. Write a one-sentence health_summary from the fact_sheet only (BOARD COMMENT CONTRACT),
   naming a related VEP as "VEP <number>" when its state (related_veps) affects this one.
5. Note any obvious compliance_flags (policy checklist violations).
6. Always give one suggested_action as "<role> to <action>" (role: author, reviewer,
   approver, owner, release team).
7. Populate staleness from PR conversation data (fallback: context.activity.days_since_update).
8. Add ONE entry to `analyses`: {{"tracking_issue_id": <this VEP's tracking_issue_id>,
   "attention": {{attention_level, attention_reasons, health_summary, compliance_flags,
   suggested_action, staleness, phase, level_move_reason}}}}.

RELEASE-AWARENESS: an impl PR that shipped in the previous release is NOT current-release
progress. Membership follows git ancestry, not dates: a PR merged to main at or before the
previous release's branch point, or backported to that release branch before its GA,
shipped in the previous release - each VEP's previous_release_work lists those PRs as
facts, and during design phase impl_pr_summary covers only the current-release ones.
Proposal PRs merged before the previous Code Freeze are previous-release work. Ignore
previous-release PRs when judging completeness - only current-release PRs matter.
A VEP PR must merge BY VEP Freeze to carry this cycle: a new VEP, a graduation update,
or a retarget update. Before VEP Freeze an open current-cycle proposal is in progress,
not a gap ("proposal PR exists & under review" is healthy); a design merged before the
cycle start does NOT cover this cycle's target.
STAGE GAP: the cycle targets a stage NEWER than the current-cycle designs - e.g.
designs merged a Beta graduation but the cycle target is GA. Infer the targeted
stage from proposal PR titles, the tracking issue's stage/timeline body, and impl
PR titles (a "graduate X to GA" impl PR means GA is the target). If no open or
merged current-cycle proposal defines the targeted stage's requirements, flag the
gap - also for a VEP whose design already merged this cycle: a merged design that
does not cover the targeted stage stays a gap.
Implementation NEVER affects the level before VEP Freeze: during design phase do NOT
judge implementation completeness, do NOT expect impl PRs to exist, and never raise a
level over implementation state. Each VEP's impl_pr_summary lists its current-release
impl PRs only to infer the targeted stage; full implementation_prs are intentionally
stripped from VEP data during design phase.

Outside the design phase, for VEPs where ALL current-release implementation PRs are
merged (or the VEP itself is merged / we are past the relevant freeze - except
a missed VEP Freeze, below):
attention_level = "ok" - these VEPs are on track or fully landed. An open impl PR with
blocking labels, or stalled for months with bot-only activity, means the work is NOT
landed - such a VEP is at least "watch". An in-scope VEP that missed VEP Freeze
(past the freeze, no current-cycle VEP PR merged, no exception) is never on track
however its impl PRs stand - keep its computed level, never SETTLE such a VEP.

For ALL VEPs:
9. Generate alerts for issues needing attention.

Return `analyses` (one entry per VEP with tracking_issue_id + attention object),
`general_insights`, `alerts`, and `sheets_need_update`. Do NOT echo back full VEP objects."""

        try:
            # ANALYZE_USE_TOOLS=False (default) makes this a direct structured-
            # output call: no GitHub tools bound, no MCP server spawned.
            result = invoke_llm_check(
                "analyze_combined", batch_context, system_prompt, batch_user_prompt,
                AnalyzeAttentionResponse, use_tools=ANALYZE_USE_TOOLS,
            )

            # Merge the LLM's lean attention updates onto the ORIGINAL VEP objects
            # (matched by tracking_issue_id) - the LLM no longer echoes full VEPInfo.
            # Each update passes the one-level protocol: the computed level is
            # kept, or moved one step with a reason code (clamped, counted,
            # hysteresis-checked).
            originals_by_id = {vep.tracking_issue_id: vep for vep in batch_veps}
            merged_count = 0
            for update in result.analyses:
                original = originals_by_id.get(update.tracking_issue_id)
                if original is None:
                    log(f"Batch {batch_num}: LLM returned attention for unknown tracking_issue_id {update.tracking_issue_id}",
                        node="analyze_combined", level="WARNING")
                    continue
                try:
                    _apply_level_protocol(original, update,
                                          prev_attention.get(original.tracking_issue_id), move_counters)
                    merged_count += 1
                except (ValueError, TypeError, ValidationError) as e:
                    log(f"Batch {batch_num}: level protocol failed for {original.name}: {e}",
                        node="analyze_combined", level="WARNING")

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

    # VEPs the LLM dropped or failed on keep the computed attention that was
    # stored before the batches ran - the deterministic verdict is the
    # fallback. Count them so a silent regression is visible in the logs.
    fallback_count = sum(
        1 for vep in updated_veps
        if not (hasattr(vep, 'analysis') and vep.analysis and vep.analysis.get("attention")))
    if fallback_count > 0:
        log(f"{fallback_count} VEP(s) kept the computed attention (LLM did not return one for these)",
            node="analyze_combined", level="WARNING")

    if any(move_counters.values()):
        log(f"LLM level moves: {move_counters['attempted']} attempted "
            f"({move_counters['applied']} applied, {move_counters['held']} held by hysteresis, "
            f"{move_counters['rejected']} rejected, "
            f"{move_counters['clamped']} clamped to one step)", node="analyze_combined")

    # Force "ok" once nothing is left open for the current release - regardless
    # of what the LLM/fallback guessed. A reset counts as an applied SETTLED
    # move so the counters report every level change.
    for vep in updated_veps:
        try:
            if _apply_all_merged_shortcut(vep, release_phase, boundary):
                move_counters["attempted"] += 1
                move_counters["applied"] += 1
        except (ValueError, TypeError, ValidationError) as e:
            log(f"Landed shortcut failed for {vep.name}: {e}", node="analyze_combined", level="WARNING")

    # Every board comment passes the contract, after the level is final.
    _enforce_comment_contract(updated_veps, computed_attention, fact_sheets)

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
    # The rows were built before the LLM ran (their PR fields feed the fact
    # sheets); their verdict columns now take the final levels and comments.
    veps_by_id = {vep.tracking_issue_id: vep for vep in updated_veps}
    for row in vep_summary_table:
        if row["vep_number"] in veps_by_id:
            row.update(row_verdict(veps_by_id[row["vep_number"]]))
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

        # Log the VEP summary table for visibility. It is also stored in
        # state so downstream nodes (send_slack, send_email) reuse it.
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

    log(f"Sheets update needed: {sheets_need_update}", node="analyze_combined")

    return {
        "last_check_times": last_check_times,
        "veps": updated_veps,
        "alerts": all_alerts,  # Pass alerts to alert_summary for notification
        "general_insights": all_insights,
        "sheets_need_update": sheets_need_update,
        "vep_summary_table": vep_summary_table,
    }
