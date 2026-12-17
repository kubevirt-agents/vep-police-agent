"""Unit tests for the WS4 attention contract - replaces merge-probability.

Covers: urgency/color mapping, status comment rendering, the landed-work
shortcut layer in analyze_combined, snapshot recording + level-transition
anomaly detection, and VEPAttention validation. The computed level itself
and the LLM one-level adjustment protocol have their own files
(test_urgency.py, test_analyze_combined_attention.py).
"""

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from nodes.alert_formatting import get_urgency_level, status_comment
from nodes.analyze_combined import _apply_all_merged_shortcut
from nodes.snapshot import _build_vep_record, _diff_snapshots
from services.response_models import AttentionLevel, VEPAttention


def _attention(level, reasons=None, health_summary="summary", days_since_human_activity=1,
               phase="development", suggested_action=None):
    return {
        "attention_level": level,
        "attention_reasons": reasons or [],
        "health_summary": health_summary,
        "compliance_flags": [],
        "suggested_action": suggested_action,
        "staleness": {"days_since_human_activity": days_since_human_activity},
        "phase": phase,
    }


def _vep(analysis=None, **kwargs):
    defaults = {
        "tracking_issue_id": 1,
        "name": "vep-0001",
        "title": "Example VEP",
        "owner": "owner1",
        "owning_sig": "compute",
        "target_release": "v1.10",
        "analysis": analysis,
        "implementation_prs": [],
        "enhancement_prs": [],
        "compliance": SimpleNamespace(tracker_closed=False, prs_linked=True, labels_valid=True),
        "activity": SimpleNamespace(days_since_update=1, review_lag_days=None),
        "context": SimpleNamespace(deadline={}, exceptions={}),
        "current_milestone": SimpleNamespace(promotion_phase="Net New", status="Tracked"),
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


class TestGetUrgencyLevel:
    def test_needs_attention_is_red(self):
        vep = _vep(analysis={"attention": _attention("needs_attention")})
        assert get_urgency_level(vep) == ("RED", "red")

    def test_watch_is_yellow(self):
        vep = _vep(analysis={"attention": _attention("watch")})
        assert get_urgency_level(vep) == ("YELLOW", "orange")

    def test_ok_is_green(self):
        vep = _vep(analysis={"attention": _attention("ok")})
        assert get_urgency_level(vep) == ("GREEN", "green")

    def test_no_analysis_is_unknown(self):
        vep = _vep(analysis=None)
        assert get_urgency_level(vep) == ("UNKNOWN", "gray")

    def test_no_attention_key_is_ok_green(self):
        vep = _vep(analysis={"combined_insights": "something"})
        assert get_urgency_level(vep) == ("OK", "green")


class TestStatusComment:
    def test_stale_vep_has_no_stale_marker(self):
        vep = _vep(analysis={"attention": _attention("needs_attention", days_since_human_activity=10)})
        assert "[STALE]" not in status_comment(vep)

    def test_renders_the_fact_then_the_next_step(self):
        # The reasons stay in the attention object: the comment is the one
        # fact plus the next step, never the summary repeated as a reason.
        vep = _vep(analysis={"attention": _attention(
            "watch",
            reasons=[{"kind": "review", "text": "No review for 20 days."}],
            health_summary="Proposal PR waiting on review.",
            suggested_action="reviewer to review the proposal PR.",
        )})
        assert status_comment(vep) == (
            "Proposal PR waiting on review. Next: reviewer to review the proposal PR."
        )

    def test_code_written_comment_is_marked_auto(self):
        attention = _attention("watch", health_summary="No proposal for the targeted stage yet.",
                               suggested_action="owner to open a proposal for the targeted stage")
        attention["comment_source"] = "auto"
        vep = _vep(analysis={"attention": attention})
        assert status_comment(vep) == (
            "(auto) No proposal for the targeted stage yet. "
            "Next: owner to open a proposal for the targeted stage."
        )

    def test_no_next_step_without_suggested_action(self):
        vep = _vep(analysis={"attention": _attention("ok", health_summary="On track.")})
        assert status_comment(vep) == "On track."

    def test_no_analysis(self):
        vep = _vep(analysis=None)
        assert status_comment(vep) == "No analysis available"

    def test_no_attention(self):
        vep = _vep(analysis={"combined_insights": "something"})
        assert status_comment(vep) == "No attention assessment"


class TestAllMergedShortcut:
    def test_all_merged_and_past_freeze_forces_ok(self):
        # The VEP PR merged this cycle, so past the freeze the force-ok is
        # legitimate; without it (and no exception) the missed-freeze red
        # survives the shortcut.
        vep = _vep(
            analysis={"attention": _attention("needs_attention")},
            enhancement_prs=[SimpleNamespace(state="merged", merged_at=datetime.now(UTC))],
            implementation_prs=[SimpleNamespace(state="merged"), SimpleNamespace(state="closed")],
            compliance=SimpleNamespace(tracker_closed=True),
            context=SimpleNamespace(deadline={"ef_passed": True, "cf_passed": True}, exceptions={}),
        )
        _apply_all_merged_shortcut(vep, "development", None)
        assert vep.analysis["attention"]["attention_level"] == "ok"

    def test_open_pr_does_not_trigger_shortcut(self):
        original = _attention("needs_attention")
        vep = _vep(
            analysis={"attention": original},
            implementation_prs=[SimpleNamespace(state="open")],
        )
        _apply_all_merged_shortcut(vep, "development", None)
        assert vep.analysis["attention"]["attention_level"] == "needs_attention"

    def test_design_phase_is_noop(self):
        vep = _vep(
            analysis={"attention": _attention("needs_attention")},
            implementation_prs=[SimpleNamespace(state="merged")],
        )
        _apply_all_merged_shortcut(vep, "design", None)
        assert vep.analysis["attention"]["attention_level"] == "needs_attention"

    def test_no_impl_prs_is_noop(self):
        vep = _vep(analysis={"attention": _attention("watch")}, implementation_prs=[])
        _apply_all_merged_shortcut(vep, "development", None)
        assert vep.analysis["attention"]["attention_level"] == "watch"


class TestSnapshotRecordAndCompare:
    def test_record_has_attention_level_and_activity(self):
        vep = _vep(analysis={"attention": _attention("watch", days_since_human_activity=12)})
        record = _build_vep_record(vep, {}, {}, None, None, datetime.now(UTC))
        assert record["attention_level"] == "watch"
        assert "is_stale" not in record

    def test_compare_detects_ok_to_needs_attention_regression(self):
        previous = {"veps": [{"vep_number": 7, "attention_level": "ok", "compliance": {}}]}
        current = {"veps": [{"vep_number": 7, "attention_level": "needs_attention", "compliance": {}}]}

        changes, anomalies = _diff_snapshots(previous, current)

        assert any("attention_level ok -> needs_attention" in c for c in changes)
        assert any("attention regressed ok -> needs_attention" in a for a in anomalies)

    def test_compare_does_not_flag_improvement_as_anomaly(self):
        previous = {"veps": [{"vep_number": 7, "attention_level": "needs_attention", "compliance": {}}]}
        current = {"veps": [{"vep_number": 7, "attention_level": "ok", "compliance": {}}]}

        _changes, anomalies = _diff_snapshots(previous, current)

        assert not any("attention regressed" in a for a in anomalies)


class TestVEPAttentionValidation:
    def test_round_trip(self):
        data = {
            "attention_level": "needs_attention",
            "attention_reasons": [{"kind": "temporal", "text": "5 days to freeze."}],
            "health_summary": "Stalled proposal.",
            "compliance_flags": [],
            "suggested_action": "Ping reviewers.",
            "staleness": {"days_since_human_activity": 10},
            "phase": "design",
        }

        model = VEPAttention.model_validate(data)

        assert model.attention_level == AttentionLevel.NEEDS_ATTENTION
        dumped = model.model_dump(mode="json")
        assert dumped["attention_level"] == "needs_attention"
        assert dumped["attention_reasons"][0]["kind"] == "temporal"
        assert dumped["staleness"] == {"days_since_human_activity": 10}

    def test_old_cache_keys_are_ignored(self):
        """State caches written before the is_stale deletion still validate."""
        data = {
            "attention_level": "ok",
            "health_summary": "Fine.",
            "staleness": {"days_since_human_activity": 2, "is_stale": False, "stale_reason": None},
            "phase": "design",
        }

        model = VEPAttention.model_validate(data)

        assert model.staleness.days_since_human_activity == 2

    def test_rejects_bad_level(self):
        data = {
            "attention_level": "definitely_not_a_level",
            "health_summary": "x",
            "phase": "design",
        }
        with pytest.raises(ValidationError):
            VEPAttention.model_validate(data)

    def test_defaults_are_applied(self):
        model = VEPAttention.model_validate({
            "attention_level": "ok",
            "health_summary": "All good.",
            "phase": "stabilization",
        })
        assert model.attention_reasons == []
        assert model.compliance_flags == []
        assert model.suggested_action is None
        assert model.staleness.days_since_human_activity is None
