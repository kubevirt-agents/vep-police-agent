"""analyze_combined enforces the board comment contract on every VEP.

Each VEP's payload carries a fact sheet listing exactly the PRs of its board
PR fields. Every LLM comment is validated in code; the failed ones go back
to the LLM in one batched rewrite call with their violations, and a comment
that still fails - or a VEP the LLM wrote nothing for - gets the
code-written "(auto)" comment. The level is never touched by this pass.
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from nodes.analyze_combined import analyze_combined_node
from services.response_models import (
    AnalyzeAttentionResponse,
    AttentionLevel,
    VEPAttention,
    VEPAttentionUpdate,
)
from state import PRInfo, VEPActivity, VEPCompliance, VEPInfo, VEPMilestone

TRACKER = 4242
NOW = datetime.now(UTC)
AUTO = "(auto) Proposal waiting on reviewers for 10 days. Next: reviewer to review #424201."


def _pr(number, state, conversation=None, merged_at=None):
    return PRInfo(number=number, title=f"PR {number}", url=f"https://example.com/{number}",
                  state=state, created_at=NOW - timedelta(days=300),
                  updated_at=NOW - timedelta(days=1), author="author1", merged_at=merged_at,
                  conversation=conversation or {})


def _vep(compliance=None):
    # Design phase: the open proposal waits on reviewers for 10 days (computed
    # level watch). The merged impl PR is long-shipped work the payload still
    # mentions but the board's PR fields do not show.
    vep = VEPInfo(
        tracking_issue_id=TRACKER,
        name="vep-4242",
        title="Synthetic VEP",
        owner="owner1",
        owning_sig="compute",
        status="open",
        last_updated=NOW,
        created_at=NOW - timedelta(days=400),
        current_milestone=VEPMilestone(
            version="v1.11", status="unset", promotion_phase="unknown",
            exception_phase="None", target_stage="unknown", all_code_prs_merged=False),
        compliance=VEPCompliance(tracker_closed=False, prs_linked=True, labels_valid=True),
        activity=VEPActivity(last_activity=NOW, days_since_update=1),
        tracking_issue=None,
        enhancement_prs=[_pr(424201, "open", conversation={
            "waiting_on": "reviewers", "waiting_reason": "awaiting review", "waiting_days": 10})],
        implementation_prs=[_pr(424302, "merged", merged_at=NOW - timedelta(days=200))],
    )
    if compliance is not None:
        vep.context.compliance = compliance
    return vep


def _indexed_context():
    return {
        "release_phase": "design",
        "release_deadlines": {},
        "board_veps": {},
        "phase_detail": {"fraction_through_phase": 0.3},
        "cycle_start_date": None,
        "issues_index": [],
        "prs_index": [],
        "enhancements_prs": [{"number": 424201, "vep_issue_number": TRACKER, "state": "open",
                              "merged_at": None}],
    }


def _attention(summary, action):
    return AnalyzeAttentionResponse(analyses=[VEPAttentionUpdate(
        tracking_issue_id=TRACKER,
        attention=VEPAttention(attention_level=AttentionLevel.WATCH, health_summary=summary,
                               suggested_action=action, phase="design"),
    )])


def _run(vep, batch_response, rewrites=()):
    """Run the node; the rewrite call answers `rewrites` as its comments."""
    calls = []

    def invoke(op_name, context, system_prompt, user_prompt, response_model, use_tools=False):
        calls.append({"context": context, "system": system_prompt, "user": user_prompt})
        if response_model is AnalyzeAttentionResponse:
            return batch_response
        return response_model.model_validate({"comments": list(rewrites)})

    with patch("nodes.analyze_combined.create_indexed_context", return_value=_indexed_context()), \
         patch("nodes.analyze_combined.invoke_llm_check", side_effect=invoke):
        result = analyze_combined_node({"veps": [vep], "last_check_times": {},
                                        "current_release": "v1.11"})
    return result, calls


def _board_comment(result):
    return result["vep_summary_table"][0]["status_comment"]


def test_payload_fact_sheet_lists_exactly_the_board_prs():
    result, calls = _run(_vep(), AnalyzeAttentionResponse())

    sheet = calls[0]["context"]["veps"][0]["fact_sheet"]
    assert [pr["number"] for pr in sheet["proposal_prs"]] == [424201]
    assert sheet["proposal_prs"][0]["turn"] == "reviewer"
    assert sheet["impl_prs"] == []
    assert result["vep_summary_table"][0]["proposal_prs"][0]["number"] == 424201


def test_valid_comment_is_kept_without_a_rewrite():
    result, calls = _run(_vep(), _attention(
        "Proposal #424201 has waited 10 days for a first review.", "reviewer to review #424201"))

    assert len(calls) == 1
    assert _board_comment(result) == (
        "Proposal #424201 has waited 10 days for a first review. Next: reviewer to review #424201.")


def test_invalid_comment_is_rewritten_once_with_its_violations():
    vep = _vep()
    result, calls = _run(
        vep,
        _attention("Implementation #424302 shipped and the proposal waits.",
                   "reviewer to review the proposal"),
        rewrites=[{"tracking_issue_id": TRACKER,
                   "health_summary": "Proposal #424201 has waited 10 days for a first review.",
                   "suggested_action": "reviewer to review #424201"}],
    )

    assert len(calls) == 2
    rewrite = calls[1]
    assert [item["tracking_issue_id"] for item in rewrite["context"]["comments"]] == [TRACKER]
    assert "#424302" in " ".join(rewrite["context"]["comments"][0]["violations"])
    assert _board_comment(result) == (
        "Proposal #424201 has waited 10 days for a first review. Next: reviewer to review #424201.")
    assert vep.analysis["attention"]["attention_level"] == "watch"


def test_comment_failing_the_rewrite_falls_back_to_auto():
    vep = _vep()
    result, calls = _run(
        vep,
        _attention("Implementation #424302 shipped.", "reviewer to review the proposal"),
        rewrites=[{"tracking_issue_id": TRACKER,
                   "health_summary": "@jdoe has not reviewed #424201.",
                   "suggested_action": "reviewer to review #424201"}],
    )

    assert len(calls) == 2
    assert _board_comment(result) == AUTO
    assert vep.analysis["attention"]["attention_level"] == "watch"


def test_vep_without_an_llm_comment_gets_the_auto_comment():
    result, calls = _run(_vep(), AnalyzeAttentionResponse())

    assert len(calls) == 1
    assert _board_comment(result) == AUTO


def test_payload_compliance_carries_no_pr_lists():
    compliance = {
        "pr_state": "open", "pr_number": 424201, "pr_url": "https://example.com/424201",
        "reviewers": ["jdoe"], "implementation_prs": [{"number": 424302, "state": "merged"}],
        "docs_pr": None, "sig_labels": ["sig/compute"], "has_test_plan": True,
    }
    _result, calls = _run(_vep(compliance=compliance), AnalyzeAttentionResponse())

    payload_compliance = calls[0]["context"]["veps"][0]["context"]["compliance"]
    assert payload_compliance == {"sig_labels": ["sig/compute"], "has_test_plan": True}


def test_prompt_states_the_comment_contract():
    _result, calls = _run(_vep(), AnalyzeAttentionResponse())

    prompt = f"{calls[0]['system']}\n{calls[0]['user']}"
    for rule in ("fact_sheet", "at most 280 characters", '"VEP N"', "board_status",
                 "author, reviewer, approver, owner, release team", "(auto)"):
        assert rule in prompt
    assert "Null only when nobody needs to act" not in prompt
