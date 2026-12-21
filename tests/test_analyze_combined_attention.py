"""Unit tests for analyze_combined's lean per-VEP attention merge.

Gemini rejects the deeply-nested list[VEPInfo] response schema that
analyze_combined used to request (400 INVALID_ARGUMENT), so analyze_combined
now asks the LLM for a lean AnalyzeAttentionResponse (tracking_issue_id +
attention per VEP) and merges it onto the existing in-memory VEP objects.

The attention LEVEL is computed in code before the LLM runs; these tests
cover the one-level adjustment protocol: moves need a reason code, wider
moves are clamped, hysteresis holds a non-repeated move, dropped VEPs keep
the computed verdict, and the LLM payload carries the computed level but
never the prior analysis.
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

from nodes.analyze_combined import analyze_combined_node
from services.response_models import (
    AnalyzeAttentionResponse,
    AttentionLevel,
    VEPAttention,
    VEPAttentionUpdate,
)
from state import PRInfo, VEPActivity, VEPCompliance, VEPInfo, VEPMilestone


def _make_vep(tracking_issue_id: int, name: str, analysis=None) -> VEPInfo:
    return VEPInfo(
        tracking_issue_id=tracking_issue_id,
        name=name,
        title=f"{name} title",
        owner="owner1",
        owning_sig="compute",
        status="Tracked",
        last_updated=datetime.now(UTC),
        created_at=datetime.now(UTC),
        current_milestone=VEPMilestone(
            version="v1.10", status="Tracked", promotion_phase="Net New",
            exception_phase="None", target_stage="Beta", all_code_prs_merged=False,
        ),
        compliance=VEPCompliance(tracker_closed=False, prs_linked=True, labels_valid=True),
        activity=VEPActivity(last_activity=datetime.now(UTC), days_since_update=1),
        tracking_issue=None,
        analysis=analysis or {},
    )


def _prev_attention(computed="watch", move=None):
    """A previous run's attention as restored from the state cache."""
    attention = {
        "attention_level": computed,
        "attention_reasons": [],
        "health_summary": "Previous verdict.",
        "compliance_flags": [],
        "suggested_action": None,
        "staleness": {"days_since_human_activity": None},
        "phase": "development",
        "computed_level": computed,
    }
    if move:
        attention["level_move"] = move
    return {"attention": attention}


def _indexed_context():
    return {
        "release_phase": "development",
        "release_deadlines": {},
        "board_veps": {},
        "phase_detail": {"fraction_through_phase": 0.5},
        "cycle_start_date": None,
    }


def _llm(llm_response):
    """The batch call answers llm_response; any other call (the comment
    rewrite) gets an empty answer of the model it asks for."""
    def invoke(op_name, context, system_prompt, user_prompt, response_model, use_tools=False):
        return llm_response if response_model is AnalyzeAttentionResponse else response_model()
    return invoke


def _run(veps, llm_response):
    with patch("nodes.analyze_combined.create_indexed_context", return_value=_indexed_context()), \
         patch("nodes.analyze_combined.invoke_llm_check", side_effect=_llm(llm_response)):
        return analyze_combined_node({"veps": veps, "last_check_times": {}})


def _echo_computed_levels(op_name, context, system_prompt, user_prompt, response_model, use_tools=False):
    """An LLM answer that repeats each VEP's computed level, so only the
    code-side all-merged shortcut can change the final level."""
    if response_model is not AnalyzeAttentionResponse:
        return response_model()
    levels = {"ok": AttentionLevel.OK, "watch": AttentionLevel.WATCH,
              "needs_attention": AttentionLevel.NEEDS_ATTENTION}
    return AnalyzeAttentionResponse(analyses=[
        VEPAttentionUpdate(
            tracking_issue_id=vep["tracking_issue_id"],
            attention=VEPAttention(
                attention_level=levels[vep["computed_attention"]["level"]],
                health_summary="Echoing the computed verdict.",
                phase="development",
            ),
        )
        for vep in context["veps"]])


def test_llm_attention_merged_onto_correct_vep_by_id():
    # Development phase, no impl PRs, mid-phase: the computed level is watch.
    vep_a = _make_vep(1, "vep-0001")
    vep_b = _make_vep(2, "vep-0002")

    llm_response = AnalyzeAttentionResponse(
        analyses=[
            VEPAttentionUpdate(
                tracking_issue_id=1,
                attention=VEPAttention(
                    attention_level=AttentionLevel.WATCH,
                    health_summary="No implementation PRs yet.",
                    suggested_action="owner to open the implementation PRs",
                    phase="development",
                ),
            ),
            VEPAttentionUpdate(
                tracking_issue_id=2,
                attention=VEPAttention(
                    attention_level=AttentionLevel.WATCH,
                    health_summary="vep-0002 is fine.",
                    phase="development",
                ),
            ),
        ],
        alerts=[],
        general_insights=["all good"],
        sheets_need_update=False,
    )

    result = _run([vep_a, vep_b], llm_response)

    updated = {v.tracking_issue_id: v for v in result["veps"]}
    assert updated[1].analysis["attention"]["attention_level"] == "watch"
    assert updated[1].analysis["attention"]["health_summary"] == "No implementation PRs yet."
    assert updated[2].analysis["attention"]["attention_level"] == "watch"
    assert updated[2].analysis["attention"]["computed_level"] == "watch"


def test_computed_level_stored_before_the_llm_runs():
    vep = _make_vep(3, "vep-0003")
    captured = {}

    def fake_invoke(op_name, batch_context, system_prompt, user_prompt, response_model, use_tools=False):
        captured["vep"] = batch_context["veps"][0]
        return AnalyzeAttentionResponse()

    with patch("nodes.analyze_combined.create_indexed_context", return_value=_indexed_context()), \
         patch("nodes.analyze_combined.invoke_llm_check", side_effect=fake_invoke):
        analyze_combined_node({"veps": [vep], "last_check_times": {}})

    # The payload carries the computed level as a fact and never the prior
    # analysis (previous urgency is change-detection state, not prompt input).
    assert "analysis" not in captured["vep"]
    assert captured["vep"]["computed_attention"]["level"] == "watch"


def test_llm_move_one_level_with_reason_code_applies():
    vep = _make_vep(4, "vep-0004")
    llm_response = AnalyzeAttentionResponse(
        analyses=[VEPAttentionUpdate(
            tracking_issue_id=4,
            attention=VEPAttention(
                attention_level=AttentionLevel.NEEDS_ATTENTION,
                health_summary="Contested.",
                phase="development",
                level_move_reason="CONTESTED",
            ),
        )],
    )

    _run([vep], llm_response)

    attention = vep.analysis["attention"]
    assert attention["attention_level"] == "needs_attention"
    assert attention["computed_level"] == "watch"
    assert attention["level_move"] == {"direction": 1, "reason_code": "CONTESTED", "applied": True}


def test_llm_move_without_reason_code_is_rejected():
    vep = _make_vep(5, "vep-0005")
    llm_response = AnalyzeAttentionResponse(
        analyses=[VEPAttentionUpdate(
            tracking_issue_id=5,
            attention=VEPAttention(
                attention_level=AttentionLevel.NEEDS_ATTENTION,
                health_summary="Escalated without a code.",
                phase="development",
            ),
        )],
    )

    _run([vep], llm_response)

    attention = vep.analysis["attention"]
    assert attention["attention_level"] == "watch"
    assert attention.get("level_move") is None


def test_llm_move_wider_than_one_level_is_clamped():
    vep = _make_vep(6, "vep-0006")
    # Early phase, no impl PRs: the computed level is ok; the LLM jumping
    # straight to needs_attention is two steps wide and gets clamped.
    context = {**_indexed_context(), "phase_detail": {"fraction_through_phase": 0.1}}
    llm_response = AnalyzeAttentionResponse(
        analyses=[VEPAttentionUpdate(
            tracking_issue_id=6,
            attention=VEPAttention(
                attention_level=AttentionLevel.NEEDS_ATTENTION,
                health_summary="Two levels up.",
                phase="development",
                level_move_reason="CONTESTED",
            ),
        )],
    )

    with patch("nodes.analyze_combined.create_indexed_context", return_value=context), \
         patch("nodes.analyze_combined.invoke_llm_check", return_value=llm_response):
        analyze_combined_node({"veps": [vep], "last_check_times": {}})

    assert vep.analysis["attention"]["attention_level"] == "ok"


def test_hysteresis_holds_a_non_repeated_move():
    # Previous run: computed watch, no move attempted. This run the LLM
    # moves -1: the computed level is unchanged, so the move is held.
    vep = _make_vep(7, "vep-0007", analysis=_prev_attention(computed="watch"))
    llm_response = AnalyzeAttentionResponse(
        analyses=[VEPAttentionUpdate(
            tracking_issue_id=7,
            attention=VEPAttention(
                attention_level=AttentionLevel.OK,
                health_summary="Settled.",
                phase="development",
                level_move_reason="SETTLED",
            ),
        )],
    )

    _run([vep], llm_response)

    attention = vep.analysis["attention"]
    assert attention["attention_level"] == "watch"
    assert attention["level_move"] == {"direction": -1, "reason_code": "SETTLED", "applied": False}


def test_hysteresis_applies_a_repeated_move():
    # Previous run attempted the same -1 move (held); repeating it applies.
    vep = _make_vep(8, "vep-0008", analysis=_prev_attention(
        computed="watch", move={"direction": -1, "reason_code": "SETTLED", "applied": False}))
    llm_response = AnalyzeAttentionResponse(
        analyses=[VEPAttentionUpdate(
            tracking_issue_id=8,
            attention=VEPAttention(
                attention_level=AttentionLevel.OK,
                health_summary="Settled.",
                phase="development",
                level_move_reason="SETTLED",
            ),
        )],
    )

    _run([vep], llm_response)

    attention = vep.analysis["attention"]
    assert attention["attention_level"] == "ok"
    assert attention["level_move"]["applied"] is True


def test_hysteresis_ignored_when_computed_level_changed():
    # Fresh facts: the previous computed level differs, a move applies at once.
    vep = _make_vep(9, "vep-0009", analysis=_prev_attention(computed="needs_attention"))
    llm_response = AnalyzeAttentionResponse(
        analyses=[VEPAttentionUpdate(
            tracking_issue_id=9,
            attention=VEPAttention(
                attention_level=AttentionLevel.OK,
                health_summary="Settled.",
                phase="development",
                level_move_reason="SETTLED",
            ),
        )],
    )

    _run([vep], llm_response)

    assert vep.analysis["attention"]["attention_level"] == "ok"


def test_vep_missing_from_llm_response_keeps_computed_attention():
    vep = _make_vep(10, "vep-0010")

    llm_response = AnalyzeAttentionResponse(
        analyses=[],  # LLM produced nothing for this VEP
        alerts=[],
        general_insights=[],
        sheets_need_update=False,
    )

    _run([vep], llm_response)

    # Development phase, no implementation PRs, mid-phase (fraction 0.5):
    # the computed verdict is watch and stays as the fallback.
    attention = vep.analysis["attention"]
    assert attention["attention_level"] == "watch"
    assert attention["computed_level"] == "watch"


def test_alternating_llm_moves_across_cycles_do_not_reach_the_board():
    # Cycle 1: no prior memory, the LLM escalates - the move applies.
    vep = _make_vep(12, "vep-0012")
    escalate = AnalyzeAttentionResponse(analyses=[VEPAttentionUpdate(
        tracking_issue_id=12,
        attention=VEPAttention(attention_level=AttentionLevel.NEEDS_ATTENTION,
                               health_summary="Contested.", phase="development",
                               level_move_reason="CONTESTED"),
    )])
    _run([vep], escalate)
    assert vep.analysis["attention"]["attention_level"] == "needs_attention"

    # fetch_veps threads the cycle-1 level memory onto the rebuilt VEP.
    carried = vep.analysis["attention"]
    vep2 = _make_vep(12, "vep-0012", analysis={"previous_attention": {
        "computed_level": carried["computed_level"],
        "level_move": carried["level_move"],
    }})
    de_escalate = AnalyzeAttentionResponse(analyses=[VEPAttentionUpdate(
        tracking_issue_id=12,
        attention=VEPAttention(attention_level=AttentionLevel.OK,
                               health_summary="Settled.", phase="development",
                               level_move_reason="SETTLED"),
    )])
    _run([vep2], de_escalate)

    # Cycle 2 flips direction on an unchanged computed level: held, the
    # board keeps the computed level.
    attention = vep2.analysis["attention"]
    assert attention["attention_level"] == "watch"
    assert attention["level_move"] == {"direction": -1, "reason_code": "SETTLED", "applied": False}


def test_compute_failure_renders_a_visible_watch(monkeypatch):
    vep = _make_vep(13, "vep-0013")

    def broken_compute(*_args, **_kwargs):
        raise ValueError("boom")

    monkeypatch.setattr("nodes.analyze_combined.compute_urgency", broken_compute)
    _run([vep], AnalyzeAttentionResponse(analyses=[]))

    # A failed computation must not render as a silent green row.
    attention = vep.analysis["attention"]
    assert attention["attention_level"] == "watch"
    assert any("failed" in r["text"].lower() for r in attention["attention_reasons"])


def test_impl_blocked_move_rejected_in_design():
    # Design phase, no proposals: the computed level is watch. Implementation
    # never sets the level before VEP Freeze, so an IMPL_BLOCKED escalation
    # is rejected back to the computed level without hysteresis memory.
    vep = _make_vep(15, "vep-0015")
    llm_response = AnalyzeAttentionResponse(analyses=[VEPAttentionUpdate(
        tracking_issue_id=15,
        attention=VEPAttention(attention_level=AttentionLevel.NEEDS_ATTENTION,
                               health_summary="Implementation blocked.",
                               phase="design",
                               level_move_reason="IMPL_BLOCKED"),
    )])
    context = {**_indexed_context(), "release_phase": "design"}

    with patch("nodes.analyze_combined.create_indexed_context", return_value=context), \
         patch("nodes.analyze_combined.invoke_llm_check", side_effect=_llm(llm_response)):
        analyze_combined_node({"veps": [vep], "last_check_times": {}})

    attention = vep.analysis["attention"]
    assert attention["attention_level"] == "watch"
    assert attention.get("level_move") is None


def test_impl_blocked_move_applies_in_development():
    vep = _make_vep(16, "vep-0016")
    llm_response = AnalyzeAttentionResponse(analyses=[VEPAttentionUpdate(
        tracking_issue_id=16,
        attention=VEPAttention(attention_level=AttentionLevel.NEEDS_ATTENTION,
                               health_summary="Implementation blocked.",
                               phase="development",
                               level_move_reason="IMPL_BLOCKED"),
    )])
    _run([vep], llm_response)

    attention = vep.analysis["attention"]
    assert attention["attention_level"] == "needs_attention"
    assert attention["level_move"] == {"direction": 1, "reason_code": "IMPL_BLOCKED", "applied": True}


def test_all_merged_shortcut_reset_records_a_settled_move():
    # Development phase, impl PRs all merged: the computed level is ok, the
    # LLM escalates one step to watch, then the landed shortcut resets it
    # and records the reset as a SETTLED move.
    impl = PRInfo(number=7401, title="impl", url="https://example.com/7401",
                  state="merged", created_at=datetime.now(UTC), updated_at=datetime.now(UTC),
                  author="author1", merged_at=datetime.now(UTC))
    vep = _make_vep(14, "vep-0014")
    vep.implementation_prs = [impl]

    llm_response = AnalyzeAttentionResponse(analyses=[VEPAttentionUpdate(
        tracking_issue_id=14,
        attention=VEPAttention(attention_level=AttentionLevel.WATCH,
                               health_summary="Contested.", phase="development",
                               level_move_reason="CONTESTED"),
    )])
    _run([vep], llm_response)

    attention = vep.analysis["attention"]
    assert attention["attention_level"] == "ok"
    assert attention["level_move"] == {"direction": -1, "reason_code": "SETTLED", "applied": True}


def test_all_merged_shortcut_keeps_a_missed_vep_freeze_red():
    # VEP Freeze passed with no current-cycle VEP PR merged and no
    # exception: the computed red must survive the landed shortcut even
    # with every impl PR merged. The stub LLM echoes the computed level,
    # so the shortcut is the only path that could erase it.
    impl = PRInfo(number=7402, title="impl", url="https://example.com/7402",
                  state="merged", created_at=datetime.now(UTC), updated_at=datetime.now(UTC),
                  author="author1", merged_at=datetime.now(UTC))
    vep = _make_vep(17, "vep-0017")
    vep.implementation_prs = [impl]
    vep.context.deadline = {"ef_passed": True}

    with patch("nodes.analyze_combined.create_indexed_context", return_value=_indexed_context()), \
         patch("nodes.analyze_combined.invoke_llm_check", side_effect=_echo_computed_levels):
        analyze_combined_node({"veps": [vep], "last_check_times": {}})

    attention = vep.analysis["attention"]
    assert attention["attention_level"] == "needs_attention"
    assert attention.get("level_move") is None


@pytest.mark.parametrize("carve_out", [
    pytest.param({"exceptions": {"exception_issue_number": 7999}},
                 id="freeze exception on record"),
    pytest.param({"scope": "out"}, id="out of scope"),
])
def test_all_merged_shortcut_settles_past_freeze_with_a_carve_out(carve_out):
    # A freeze exception covers the missed design, or the VEP is out of
    # scope and computes ok via the scope cap - the violation does not
    # apply to either - so the shortcut stays legitimate past the freeze
    # and settles an LLM escalation back to ok.
    impl = PRInfo(number=7403, title="impl", url="https://example.com/7403",
                  state="merged", created_at=datetime.now(UTC), updated_at=datetime.now(UTC),
                  author="author1", merged_at=datetime.now(UTC))
    vep = _make_vep(18, "vep-0018")
    vep.implementation_prs = [impl]
    vep.context.deadline = {"ef_passed": True}
    vep.context.exceptions = carve_out.get("exceptions", {})
    if "scope" in carve_out:
        vep.scope = carve_out["scope"]

    llm_response = AnalyzeAttentionResponse(analyses=[VEPAttentionUpdate(
        tracking_issue_id=18,
        attention=VEPAttention(attention_level=AttentionLevel.WATCH,
                               health_summary="Contested.", phase="development",
                               level_move_reason="CONTESTED"),
    )])
    _run([vep], llm_response)

    attention = vep.analysis["attention"]
    assert attention["attention_level"] == "ok"
    assert attention["level_move"] == {"direction": -1, "reason_code": "SETTLED", "applied": True}


def test_prompt_carries_the_level_protocol():
    vep = _make_vep(11, "vep-0011")

    with patch("nodes.analyze_combined.create_indexed_context", return_value=_indexed_context()), \
         patch("nodes.analyze_combined.invoke_llm_check", return_value=AnalyzeAttentionResponse()) as llm:
        analyze_combined_node({"veps": [vep], "last_check_times": {}, "current_release": "v1.11"})

    _node, _context, system_prompt, user_prompt, _model = llm.call_args.args
    prompt = f"{system_prompt}\n{user_prompt}".lower()
    for removed in ("cross-domain reasoning", "close deadline", "escalate priority",
                    "missing sig labels", "not yet tracked", "_deterministic_attention"):
        assert removed not in prompt
    for protocol in ("computed_attention", "level_move_reason", "contested", "stage_gap",
                     "exactly one level", "hysteresis"):
        assert protocol in prompt
    assert "owner to confirm v1.11 or drop it" in prompt
    assert "<current release>" not in prompt


def test_analysis_now_pins_the_computed_clock():
    # Replaying a frozen cache on a later day must compute the same verdict
    # as on the save day: state["analysis_now"] pins every clock the node
    # reads. The never-reviewed proposal was pushed 5 days before the pinned
    # date. Against the pinned clock its reviewer wait is 5 days (ok), while
    # the wall clock, months later, would read ~300 days without maintainer
    # engagement (needs_attention).
    pinned = datetime(2026, 3, 1, tzinfo=UTC)
    pushed = (pinned - timedelta(days=5)).isoformat()
    # Legacy conversation shape (no waiting_on/waiting_days): the reviewer
    # wait derives from last_commit_pushed_at against the clock.
    proposal = PRInfo(number=101, title="proposal", url="https://example.com/101",
                      state="open", created_at=pinned, updated_at=pinned,
                      author="author1", conversation={"last_commit_pushed_at": pushed})
    impl = PRInfo(number=201, title="impl", url="https://example.com/201",
                  state="open", created_at=pinned, updated_at=pinned,
                  author="author1", conversation={"last_commit_pushed_at": pushed})
    vep = _make_vep(19, "vep-0019")
    vep.enhancement_prs = [proposal]
    vep.implementation_prs = [impl]
    captured = {}

    def fake_invoke(op_name, batch_context, system_prompt, user_prompt, response_model, use_tools=False):
        captured["batch_context"] = batch_context
        return AnalyzeAttentionResponse()

    context = {**_indexed_context(), "release_phase": "design"}
    with patch("nodes.analyze_combined.create_indexed_context", return_value=context), \
         patch("nodes.analyze_combined.invoke_llm_check", side_effect=fake_invoke):
        analyze_combined_node({"veps": [vep], "last_check_times": {}, "analysis_now": pinned})

    attention = vep.analysis["attention"]
    assert attention["computed_level"] == "ok"
    assert attention["attention_level"] == "ok"
    assert captured["batch_context"]["today"] == "2026-03-01"
    summary = captured["batch_context"]["veps"][0]["impl_pr_summary"]
    assert [e["days_since_last_commit"] for e in summary] == [5]
