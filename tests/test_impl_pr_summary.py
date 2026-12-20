"""Tests for the design-phase impl_pr_summary data.

Implementation never affects the level before VEP Freeze, but the cycle's
targeted stage is inferred from impl PR titles, so the compact summary keeps
them visible during the design phase even though full implementation_prs are
stripped from the LLM context. These tests pin:
- blocking-label classification,
- the compact summary shape (labels, staleness, bot-only activity flag),
- current-release filtering (previous-release-only VEPs get an empty summary),
- the design-phase context swap (implementation_prs popped, impl_pr_summary
  added) and that other phases keep implementation_prs untouched.
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from nodes.analyze_combined import (
    _days_since,
    _impl_pr_summary,
    _is_bot_only_activity,
    analyze_combined_node,
)
from services.release_membership import ReleaseBoundary
from services.response_models import AnalyzeAttentionResponse
from state import PRInfo, VEPActivity, VEPCompliance, VEPInfo, VEPMilestone

CUTOFF = datetime(2026, 10, 21, tzinfo=UTC)
# Code-Freeze-only boundary (no branch point): the pre-branch-cut fallback.
BOUNDARY = ReleaseBoundary(version=None, cutoff=CUTOFF)
NOW = datetime(2026, 11, 22, tzinfo=UTC)


def _make_pr(number: int, state: str = "open", labels: list[str] | None = None,
             merged_at: datetime | None = None, conversation: dict | None = None,
             is_draft: bool = False) -> PRInfo:
    return PRInfo(
        number=number,
        title=f"PR #{number}",
        url=f"https://github.com/kubevirt/kubevirt/pull/{number}",
        state=state,
        created_at=datetime(2026, 8, 1, tzinfo=UTC),
        updated_at=datetime(2026, 11, 20, tzinfo=UTC),
        author="author1",
        merged_at=merged_at,
        labels=labels or [],
        conversation=conversation or {},
        is_draft=is_draft,
    )


def _make_vep(impl_prs: list[PRInfo]) -> VEPInfo:
    return VEPInfo(
        tracking_issue_id=10,
        name="vep-0010",
        title="VEP 10 title",
        owner="owner1",
        owning_sig="compute",
        status="Tracked",
        last_updated=datetime.now(UTC),
        created_at=datetime(2025, 1, 1, tzinfo=UTC),
        current_milestone=VEPMilestone(
            version="v1.11", status="Tracked", promotion_phase="Net New",
            exception_phase="None", target_stage="Alpha", all_code_prs_merged=False,
        ),
        compliance=VEPCompliance(tracker_closed=False, prs_linked=True, labels_valid=True),
        activity=VEPActivity(last_activity=datetime.now(UTC), days_since_update=1),
        tracking_issue=None,
        implementation_prs=impl_prs,
        analysis={},
    )


def test_blocking_labels_cover_dco_and_lifecycle():
    """The summary must mark failing DCO and lifecycle labels as blockers,
    not only holds, rebase and rotten."""
    dco = _make_pr(101, labels=["dco-signoff: no", "sig/compute"])
    stale = _make_pr(102, labels=["lifecycle/stale"])
    healthy = _make_pr(103, labels=["lgtm", "approved", "size/L"])
    draft = _make_pr(104, is_draft=True)

    summary = _impl_pr_summary(_make_vep([dco, stale, healthy, draft]), BOUNDARY, NOW)

    by_number = {e["number"]: e["blocking_labels"] for e in summary}
    assert by_number[101] == ["dco-signoff: no"]
    assert by_number[102] == ["lifecycle/stale"]
    assert by_number[103] == []
    draft_entry = next(e for e in summary if e["number"] == 104)
    assert draft_entry["is_draft"] is True


def test_is_bot_only_activity():
    assert _is_bot_only_activity({"last_comment_author": "kubevirt-commenter-bot"})
    assert _is_bot_only_activity({"last_comment_author": "some-app[bot]"})
    assert _is_bot_only_activity({"last_comment_author": "kubevirt-prow"})
    assert not _is_bot_only_activity({"last_comment_author": "0xFelix"})
    assert not _is_bot_only_activity({})


def test_days_since():
    assert _days_since((NOW - timedelta(days=40)).isoformat(), NOW) == 40
    assert _days_since((NOW - timedelta(days=40)).replace(tzinfo=None).isoformat(), NOW) == 40
    assert _days_since(None, NOW) is None
    assert _days_since("not-a-date", NOW) is None
    assert _days_since((NOW + timedelta(days=5)).isoformat(), NOW) == 0


def test_impl_pr_summary_carries_blockers_and_staleness():
    # _impl_pr_summary measures commit age against the clock it is given.
    conversation = {
        "last_commit_pushed_at": (NOW - timedelta(days=88)).isoformat(),
        "days_since_last_human_activity": 4,
        "last_comment_author": "kubevirt-commenter-bot",
        "approved_count": 0,
        "changes_requested_unaddressed": False,
        "waiting_on": "author",
        "waiting_reason": "blocked by dco-signoff: no",
        "waiting_days": 88,
    }
    held = _make_pr(19638, labels=["do-not-merge/hold", "dco-signoff: no", "sig/compute"],
                    conversation=conversation)
    vep = _make_vep([held])

    summary = _impl_pr_summary(vep, BOUNDARY, NOW)

    assert len(summary) == 1
    entry = summary[0]
    assert entry["number"] == 19638
    assert entry["state"] == "open"
    assert entry["blocking_labels"] == ["do-not-merge/hold", "dco-signoff: no"]
    assert entry["days_since_last_commit"] == 88
    assert entry["days_since_last_human_activity"] == 4
    assert entry["recent_activity_bot_only"] is True
    assert entry["approved_count"] == 0
    assert entry["waiting_on"] == "author"
    assert entry["waiting_reason"] == "blocked by dco-signoff: no"
    assert entry["waiting_days"] == 88
    assert entry["is_draft"] is False


def test_impl_pr_summary_filters_to_current_release():
    # Open PR (current) + merged-before-cutoff PR (previous) + abandoned PR.
    current_open = _make_pr(101, state="open", labels=["needs-rebase"])
    previous_merged = _make_pr(102, state="merged",
                               merged_at=datetime(2026, 9, 1, tzinfo=UTC))
    abandoned = _make_pr(103, state="closed")
    vep = _make_vep([current_open, previous_merged, abandoned])

    summary = _impl_pr_summary(vep, BOUNDARY, NOW)

    assert [e["number"] for e in summary] == [101]
    assert summary[0]["blocking_labels"] == ["needs-rebase"]

    # All impl PRs predate the cycle -> no current-release impl work at all.
    vep_all_previous = _make_vep([
        _make_pr(102, state="merged", merged_at=datetime(2026, 9, 1, tzinfo=UTC)),
    ])
    assert _impl_pr_summary(vep_all_previous, BOUNDARY, NOW) == []


def _indexed_context(release_phase: str) -> dict:
    return {
        "release_phase": release_phase,
        "release_deadlines": {},
        "board_veps": {},
        "phase_detail": {"fraction_through_phase": 0.4},
        "cycle_start_date": "2026-10-21",
    }


def _run_analyze(vep: VEPInfo, release_phase: str, context: dict | None = None) -> dict:
    """Run analyze_combined_node with a stubbed LLM; return the batch context."""
    captured = {}

    def fake_invoke(op_name, batch_context, system_prompt, user_prompt, response_model, use_tools=False):
        captured["batch_context"] = batch_context
        captured["user_prompt"] = user_prompt
        captured["system_prompt"] = system_prompt
        return AnalyzeAttentionResponse(
            analyses=[], alerts=[], general_insights=[], sheets_need_update=False,
        )

    with patch("nodes.analyze_combined.create_indexed_context",
               return_value=context or _indexed_context(release_phase)), \
         patch("nodes.analyze_combined.invoke_llm_check", side_effect=fake_invoke):
        analyze_combined_node({"veps": [vep], "last_check_times": {}})
    return captured


def test_design_phase_swaps_impl_prs_for_summary():
    held = _make_pr(19638, labels=["do-not-merge/hold"], conversation={
        "last_commit_pushed_at": (NOW - timedelta(days=88)).isoformat(),
        "days_since_last_human_activity": 4,
        "last_comment_author": "kubevirt-commenter-bot",
        "approved_count": 0,
        "changes_requested_unaddressed": False,
        "waiting_on": "reviewers",
        "waiting_reason": "awaiting review",
        "waiting_days": 88,
    })
    vep = _make_vep([held])
    vep.board_fields = {"impl_prs": [{"number": 999}], "fields": {}}

    captured = _run_analyze(vep, "design")
    vep_data = captured["batch_context"]["veps"][0]

    assert "implementation_prs" not in vep_data
    assert "impl_prs" not in vep_data["board_fields"]
    summary = vep_data["impl_pr_summary"]
    assert [e["number"] for e in summary] == [19638]
    assert summary[0]["blocking_labels"] == ["do-not-merge/hold"]
    assert summary[0]["recent_activity_bot_only"] is True
    assert summary[0]["waiting_on"] == "reviewers"
    assert summary[0]["waiting_days"] == 88
    # The prompt must teach stage inference from the summary, never an
    # implementation-blocked level move during design.
    assert "BLOCKED IMPL" not in captured["user_prompt"]
    assert "STAGE GAP" in captured["user_prompt"]


def test_prompt_describes_waiting_state_and_drops_is_stale():
    """The system prompt must teach the model the code-computed turn fields
    and must no longer ask for an is_stale output (deleted with _STALE_DAYS)."""
    vep = _make_vep([_make_pr(19638, labels=["needs-rebase"])])

    captured = _run_analyze(vep, "design")
    system_prompt = captured["system_prompt"]

    for field in ("waiting_on", "waiting_days", "waiting_reason",
                  "days_since_author_activity", "blocking_labels", "is_draft"):
        assert field in system_prompt
    # The impl_pr_summary field list must match what the summary carries.
    for field in ("recent_activity_bot_only", "approved_count",
                  "changes_requested_unaddressed", "days_since_last_commit"):
        assert field in system_prompt
    assert "is_stale" not in system_prompt
    assert "whose turn" in system_prompt


def test_non_design_phase_keeps_full_impl_prs():
    pr = _make_pr(19638, labels=["do-not-merge/hold"])
    vep = _make_vep([pr])

    captured = _run_analyze(vep, "development")
    vep_data = captured["batch_context"]["veps"][0]

    assert "implementation_prs" in vep_data
    assert vep_data["implementation_prs"][0]["labels"] == ["do-not-merge/hold"]
    assert "impl_pr_summary" not in vep_data


def test_design_phase_summary_follows_release_branch():
    # release-1.10 branched at the merge of #19294 and #19637 was backported
    # before v1.10.0 GA, so both shipped in v1.10. #19478 has only a closed
    # backport and is current work.
    context = {
        **_indexed_context("design"),
        "current_release": "v1.11",
        "previous_release": {
            "version": "v1.10", "branch": "release-1.10", "ga": "2026-11-18",
            "branch_point": "2026-10-29T02:50:44Z", "branch_point_pr": 19294,
        },
        "prs_index": [
            {"number": 19690, "base_ref": "release-1.10", "state": "merged",
             "merged_at": "2026-10-30T18:07:50Z", "title": "[release-1.10] PR 19637",
             "body_preview": "This is an automated cherry-pick of #19637"},
            {"number": 20024, "base_ref": "release-1.10", "state": "closed",
             "merged_at": None, "title": "[release-1.10] PR 19478",
             "body_preview": "This is an automated cherry-pick of #19478"},
        ],
    }
    vep = _make_vep([
        _make_pr(19294, state="merged", merged_at=datetime(2026, 10, 29, 2, 50, 45, tzinfo=UTC)),
        _make_pr(19637, state="merged", merged_at=datetime(2026, 10, 30, 5, 58, 42, tzinfo=UTC)),
        _make_pr(19478, state="merged", merged_at=datetime(2026, 10, 30, 21, 19, 47, tzinfo=UTC)),
    ])

    vep_data = _run_analyze(vep, "design", context)["batch_context"]["veps"][0]

    assert [e["number"] for e in vep_data["impl_pr_summary"]] == [19478]
    previous_work = " ".join(vep_data["previous_release_work"])
    assert "kubevirt#19294" in previous_work
    assert "kubevirt#19637" in previous_work
    assert "kubevirt#19478" not in previous_work
    assert "v1.10" in previous_work


def test_previous_release_work_in_every_phase():
    # From VEP Freeze on the model sees full implementation_prs and no
    # branch point, so the previous-release facts must be there to apply
    # the membership rule - not only during the design phase.
    context = {
        **_indexed_context("development"),
        "current_release": "v1.11",
        "previous_release": {
            "version": "v1.10", "branch": "release-1.10", "ga": "2026-11-18",
            "branch_point": "2026-10-29T02:50:44Z", "branch_point_pr": 19294,
        },
        "prs_index": [
            {"number": 19690, "base_ref": "release-1.10", "state": "merged",
             "merged_at": "2026-10-30T18:07:50Z", "title": "[release-1.10] PR 19637",
             "body_preview": "This is an automated cherry-pick of #19637"},
        ],
    }
    vep = _make_vep([
        _make_pr(19294, state="merged", merged_at=datetime(2026, 10, 29, 2, 50, 45, tzinfo=UTC)),
        _make_pr(19478, state="merged", merged_at=datetime(2026, 10, 30, 21, 19, 47, tzinfo=UTC)),
    ])

    vep_data = _run_analyze(vep, "development", context)["batch_context"]["veps"][0]

    assert "implementation_prs" in vep_data
    previous_work = " ".join(vep_data["previous_release_work"])
    assert "kubevirt#19294" in previous_work
    assert "kubevirt#19478" not in previous_work
    assert "v1.10" in previous_work
