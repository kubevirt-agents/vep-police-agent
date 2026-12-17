"""Deadline context node - computes deadline-related data for VEPs.

Deterministic: the freeze dates come from the indexed sig-release schedule
(the same source the phase clock and the phase-risk checks trust), so the
date math needs no LLM. The context keeps the shape the analysis reads
(days_until_ef/cf, ef/cf_passed, vep_merged, target_release).
"""

from datetime import UTC, date, datetime, time
from typing import Any

from services.indexer import create_indexed_context
from services.utils import log
from state import ReleaseSchedule, VEPState


def _deadline_date(value: Any) -> date | None:
    """Parse an indexed deadline value (an ISO date string)."""
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except (ValueError, TypeError):
        return None


def _schedule_from_index(indexed_context: dict[str, Any]) -> ReleaseSchedule | None:
    """Build the release schedule from the indexed sig-release parse.

    The indexer already read and parsed the same schedule files this used to
    be fetched for, so the state keeps a schedule on fresh cycles too.
    """
    deadlines = indexed_context.get("release_deadlines") or {}
    version = indexed_context.get("current_release")
    ef = _deadline_date(deadlines.get("enhancement_freeze"))
    cf = _deadline_date(deadlines.get("code_freeze"))
    ga = _deadline_date(deadlines.get("ga"))
    if not (version and ef and cf and ga):
        log("Indexed schedule incomplete, leaving the release schedule unset", node="check_deadlines", level="WARNING")
        return None
    return ReleaseSchedule(
        version=version,
        enhancement_freeze=datetime.combine(ef, time.min, tzinfo=UTC),
        code_freeze=datetime.combine(cf, time.min, tzinfo=UTC),
        kubevirt_release=datetime.combine(ga, time.min, tzinfo=UTC),
        freeze_delays=[],
    )


def check_deadlines_node(state: VEPState) -> Any:
    """Compute deadline context for VEPs from the indexed release schedule.

    Stores the raw deadline data in vep.context.deadline via
    vep_updates_by_check (the merge node applies it). NO analysis is done
    here - that's handled by analyze_combined.
    """
    veps = state.get("veps", [])
    log(f"Computing deadline context for {len(veps)} VEP(s)", node="check_deadlines")

    last_check_times = state.get("last_check_times", {})
    last_check_times["check_deadlines"] = datetime.now(UTC)

    if not veps:
        return {
            "last_check_times": last_check_times,
        }

    index_cache_minutes = state.get("index_cache_minutes", 60)
    indexed_context = create_indexed_context(cache_max_age_minutes=index_cache_minutes)
    deadlines = indexed_context.get("release_deadlines") or {}

    today = datetime.now(UTC).date()
    ef = _deadline_date(deadlines.get("enhancement_freeze"))
    cf = _deadline_date(deadlines.get("code_freeze"))

    context_by_id = {}
    for vep in veps:
        context_by_id[vep.tracking_issue_id] = {
            "days_until_ef": (ef - today).days if ef else None,
            "days_until_cf": (cf - today).days if cf else None,
            "ef_passed": bool(ef and today >= ef),
            "cf_passed": bool(cf and today >= cf),
            "vep_merged": any(
                (pr.state or "").lower() == "merged" for pr in vep.enhancement_prs
            ),
            "target_release": vep.target_release,
        }

    # Store in vep_updates_by_check for merge node
    vep_updates_by_check = state.get("vep_updates_by_check", {})
    vep_updates_by_check["check_deadlines"] = {"context_field": "deadline", "updates": context_by_id}

    # The indexed context is the single source of the current release. The
    # schedule is built from the same indexed parse when the state has none.
    release_schedule_out = state.get("release_schedule") or _schedule_from_index(indexed_context)

    log(f"Computed deadline context for {len(context_by_id)} VEP(s)", node="check_deadlines")

    return {
        "last_check_times": last_check_times,
        "current_release": state.get("current_release"),
        "release_schedule": release_schedule_out,
        "vep_updates_by_check": vep_updates_by_check,
    }
