"""Code-Freeze merge policy: the window, merge routes and label times.

kubevirt's code freeze is selective and bounded: during the window from
Code Freeze to the schedule's Code Thaw (when merging rules return to
normal) only impl PRs on a merge route may merge - approved-vep, a
critical bugfix (kind/bug or kind/flake with priority/critical-urgent) or
a granted freeze exception. The incident behind this policy: VEP 227's
implementation PR was lgtm and approved the day before the v1.10 Code
Freeze, then spent four days in routine rebase churn awaiting merge (the
label even flipped off and back on around the merge), while the agent
reported the VEP as incomplete work lacking an exception. These tests pin
the policy computed in code: the window from the schedule (phase math,
not LLM date guessing), the route from the PR labels, and the label's
application time from the PR's labeled-event timeline. Fixtures are the
real PR conversations and the real v1.10/v1.11 schedule dates, fetched
read-only 2026-12-01. Clocks are injected (the end-to-end test freezes
the module clock) so nothing depends on today.
"""

from datetime import UTC, datetime
from unittest.mock import patch

import pytest

import nodes.analyze_combined as analyze_module
import nodes.check_exceptions as check_exceptions_module
import nodes.fetch_veps as fetch_veps_module
from services.indexer import derive_pr_conversation_signals
from services.response_models import AnalyzeAttentionResponse, FetchResponse
from state import (
    PRInfo,
    VEPActivity,
    VEPCompliance,
    VEPInfo,
    VEPMilestone,
    VEPPostFreeze,
)

# The incident window: 2026-10-23 08:00 UTC, two days after the v1.10 Code
# Freeze and five days before its Code Thaw, the PR still open and
# approved-vep on since its 09-15 re-application (the label was removed
# again at 08:06 that morning and prow re-applied it just before the
# 10-25 merge).
NOW = datetime(2026, 10, 23, 8, 0, 0, tzinfo=UTC)

# Real v1.10 schedule dates (kubevirt/sig-release, releases/v1.10): Code
# Freeze 2026-10-21, Code Thaw 2026-10-28 ("merging rules back to normal"),
# GA 2026-11-18.
V1_10_DEADLINES = {"enhancement_freeze": "2026-09-02", "code_freeze": "2026-10-21",
                   "code_thaw": "2026-10-28", "ga": "2026-11-18"}
# The v1.10 schedule without its thaw row: the window's end is unknown.
V1_10_NO_THAW_DEADLINES = {"enhancement_freeze": "2026-09-02",
                           "code_freeze": "2026-10-21", "ga": "2026-11-18"}
# Real v1.11 schedule dates.
V1_11_DEADLINES = {"enhancement_freeze": "2027-01-06", "code_freeze": "2027-02-24",
                   "code_thaw": "2027-03-03", "ga": "2027-03-24"}

# Labels on kubevirt#17135 at the incident moment.
LABELS_17135_INCIDENT = ["approved-vep", "lgtm", "approved", "needs-rebase",
                         "dco-signoff: yes", "release-note", "sig/compute", "size/XL"]
# The same PR during the label-removed window (2026-10-23 08:06 onward):
# lgtm and approved are on, approved-vep is not - and the PR really could
# not merge until prow re-applied the label on 10-25.
LABELS_17135_UNLABELED = ["lgtm", "approved", "needs-rebase",
                          "dco-signoff: yes", "release-note", "sig/compute", "size/XL"]
# Labels on kubevirt#19590, a real freeze-window bugfix: opened 2026-10-22
# and merged 2026-10-23 (inside the v1.10 freeze) on the critical-bugfix
# route, with no approved-vep.
LABELS_19590 = ["kind/bug", "size/S", "priority/critical-urgent", "release-note",
                "lgtm", "approved", "dco-signoff: yes", "sig/buildsystem"]


def _labeled(label, actor, created_at):
    return {"__typename": "LabeledEvent", "label": {"name": label},
            "actor": {"login": actor}, "createdAt": created_at}


# Real labeled-event timeline of kubevirt/kubevirt#17135 (the VEP 227
# implementation PR), trimmed to the events around the freeze decision:
# approved-vep applied 2026-05-05, removed 2026-07-30 and re-applied
# 2026-09-15 (a removed-and-re-added label counts from the re-addition),
# lgtm and approved landed the day before the freeze, and rebase churn
# dropped and re-added lgtm across it.
TIMELINE_17135 = [
    _labeled("approved-vep", "kubevirt-bot", "2026-05-05T12:50:19Z"),
    _labeled("needs-rebase", "kubevirt-prow[bot]", "2026-08-05T12:54:24Z"),
    _labeled("approved-vep", "kubevirt-bot", "2026-09-15T15:25:07Z"),
    _labeled("release-note", "kubevirt-prow[bot]", "2026-09-15T17:00:11Z"),
    _labeled("needs-rebase", "kubevirt-prow[bot]", "2026-09-17T04:22:34Z"),
    _labeled("lgtm", "kubevirt-prow[bot]", "2026-10-20T12:05:07Z"),
    _labeled("approved", "kubevirt-prow[bot]", "2026-10-20T12:49:59Z"),
    _labeled("lgtm", "kubevirt-prow[bot]", "2026-10-20T13:38:48Z"),
    _labeled("needs-rebase", "kubevirt-prow[bot]", "2026-10-21T07:17:26Z"),
    _labeled("lgtm", "kubevirt-prow[bot]", "2026-10-21T09:48:51Z"),
    _labeled("needs-rebase", "kubevirt-prow[bot]", "2026-10-22T04:37:44Z"),
    _labeled("lgtm", "kubevirt-prow[bot]", "2026-10-22T08:26:45Z"),
    _labeled("needs-rebase", "kubevirt-prow[bot]", "2026-10-22T19:37:52Z"),
]


def _conversation_payload(labels, timeline):
    return {
        "isDraft": False,
        "author": {"login": "lyarwood"},
        "labels": {"nodes": [{"name": label} for label in labels]},
        "reviews": {"nodes": []},
        "comments": {"nodes": []},
        "commits": {"totalCount": 96, "nodes": []},
        "timelineItems": {"nodes": timeline},
    }


def _policy(in_code_freeze, eligible, blocked):
    return VEPPostFreeze(in_code_freeze=in_code_freeze,
                         merge_eligible_impl_prs=eligible,
                         merge_blocked_impl_prs=blocked)


def _pr(number, title, created_at, state="open", labels=None, conversation=None):
    return PRInfo(
        number=number,
        title=title,
        url=f"https://github.com/kubevirt/kubevirt/pull/{number}",
        state=state,
        created_at=created_at,
        updated_at=NOW,
        author="lyarwood",
        merged_at=datetime(2026, 10, 25, 12, 8, 41, tzinfo=UTC) if state == "merged" else None,
        labels=list(labels if labels is not None else LABELS_17135_INCIDENT),
        conversation=conversation or {},
    )


def _pr_17135(**kwargs):
    return _pr(17135, "VEP 227: Enable UEFI Secure Boot for ARM64 guests",
               datetime(2026, 3, 12, 17, 15, 52, tzinfo=UTC), **kwargs)


def _pr_19590(**kwargs):
    kwargs.setdefault("labels", LABELS_19590)
    return _pr(19590, "Build KubeVirt with go 1.26.10",
               datetime(2026, 10, 22, 12, 1, 38, tzinfo=UTC), **kwargs)


def _vep(tracking_issue_id=227, impl_prs=()):
    return VEPInfo(
        tracking_issue_id=tracking_issue_id,
        name=f"vep-{tracking_issue_id:04d}",
        title=f"VEP {tracking_issue_id}",
        owner="lyarwood",
        owning_sig="compute",
        status="open",
        last_updated=NOW,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        current_milestone=VEPMilestone(
            version="v1.10", status="Tracked", promotion_phase="Net New",
            exception_phase="None", target_stage="Beta", all_code_prs_merged=False,
        ),
        compliance=VEPCompliance(tracker_closed=False, prs_linked=True, labels_valid=True),
        activity=VEPActivity(last_activity=NOW, days_since_update=2),
        tracking_issue=None,
        implementation_prs=list(impl_prs),
    )


def _indexed_context(release_phase="stabilization", deadlines=None):
    return {
        "release_phase": release_phase,
        "release_deadlines": deadlines if deadlines is not None else V1_10_DEADLINES,
        "board_veps": {},
        "phase_detail": {"fraction_through_phase": 0.5},
        "cycle_start_date": None,
    }


# --- Label application time from the timeline -------------------------------

def test_approved_vep_label_time_comes_from_the_latest_timeline_event():
    signals = derive_pr_conversation_signals(
        _conversation_payload(LABELS_17135_INCIDENT, TIMELINE_17135), NOW)

    # The 05-05 application was followed by removal and a 09-15 re-addition -
    # the re-addition is when the current label started.
    assert signals["approved_vep_labeled_at"] == "2026-09-15T15:25:07+00:00"


def test_approved_vep_label_time_does_not_survive_removal_without_readd():
    """During the real 10-23 label-removed window the timeline still carries
    the 09-15 application event - the time must not present the label as
    on when the current labels say it is off."""
    signals = derive_pr_conversation_signals(
        _conversation_payload(LABELS_17135_UNLABELED, TIMELINE_17135), NOW)

    assert signals["approved_vep_labeled_at"] is None


# --- The freeze window from the schedule --------------------------------------

@pytest.mark.parametrize("deadlines,now,expected", [
    # Before the freeze every PR is mergeable.
    (V1_10_DEADLINES, datetime(2026, 10, 20, tzinfo=UTC), False),
    # Inside the window [Code Freeze, Code Thaw).
    (V1_10_DEADLINES, datetime(2026, 10, 23, 8, 0, tzinfo=UTC), True),
    # The thaw day itself: merging rules are back to normal.
    (V1_10_DEADLINES, datetime(2026, 10, 28, tzinfo=UTC), False),
    # After the thaw, before GA: normal merging, no exception needed.
    (V1_10_DEADLINES, datetime(2026, 11, 5, tzinfo=UTC), False),
    # A schedule without a thaw row leaves the window's end unknown - the
    # policy stays out of effect rather than extending the freeze.
    (V1_10_NO_THAW_DEADLINES, datetime(2026, 10, 23, tzinfo=UTC), False),
    # No schedule dates at all.
    ({}, datetime(2026, 10, 23, tzinfo=UTC), False),
    # The next cycle's freeze has not started.
    (V1_11_DEADLINES, datetime(2026, 12, 1, tzinfo=UTC), False),
])
def test_freeze_window_is_bounded_by_the_schedule(deadlines, now, expected):
    vep = _vep(impl_prs=[_pr_17135(labels=LABELS_17135_UNLABELED)])

    fetch_veps_module._apply_post_freeze_policy(vep, deadlines, now)

    assert vep.post_freeze.in_code_freeze is expected
    if expected:
        assert vep.post_freeze.merge_blocked_impl_prs == [17135]
        assert vep.post_freeze.merge_eligible_impl_prs == []
    else:
        assert vep.post_freeze.merge_blocked_impl_prs == []
        assert vep.post_freeze.merge_eligible_impl_prs == []


# --- Merge routes computed in code --------------------------------------------

def test_in_freeze_approved_vep_pr_is_merge_eligible_227():
    """The incident fixture: open two days into the freeze with approved-vep
    on - awaiting merge, not incomplete and not lacking an exception."""
    vep = _vep(impl_prs=[_pr_17135()])

    fetch_veps_module._apply_post_freeze_policy(vep, V1_10_DEADLINES, NOW)

    assert vep.post_freeze == _policy(True, [17135], [])


def test_in_freeze_pr_without_a_merge_route_stays_blocked_even_with_lgtm():
    """lgtm plus approved does not make a PR mergeable during the freeze -
    the label decides (the real PR could not merge until prow re-applied
    it)."""
    vep = _vep(impl_prs=[_pr_17135(labels=LABELS_17135_UNLABELED)])

    fetch_veps_module._apply_post_freeze_policy(
        vep, V1_10_DEADLINES, NOW.replace(hour=9))

    assert vep.post_freeze == _policy(True, [], [17135])


@pytest.mark.parametrize("labels", [
    # The real freeze-window bugfix rode kind/bug with the critical-urgent
    # priority.
    LABELS_19590,
    # The schedule's rule accepts kind/flake on the same priority.
    ["kind/flake", "priority/critical-urgent", "sig/compute"],
])
def test_in_freeze_critical_bugfix_is_merge_eligible(labels):
    vep = _vep(impl_prs=[_pr_19590(labels=labels)])

    fetch_veps_module._apply_post_freeze_policy(vep, V1_10_DEADLINES, NOW)

    assert vep.post_freeze == _policy(True, [19590], [])


def test_in_freeze_bugfix_without_critical_priority_stays_blocked():
    """kind/bug alone is not a merge route - the schedule requires the
    critical-urgent priority with it."""
    labels = [l for l in LABELS_19590 if l != "priority/critical-urgent"]
    vep = _vep(impl_prs=[_pr_19590(labels=labels)])

    fetch_veps_module._apply_post_freeze_policy(vep, V1_10_DEADLINES, NOW)

    assert vep.post_freeze == _policy(True, [], [19590])


def test_merged_impl_prs_do_not_classify():
    """A merged PR is done, not freeze-blocked - only open PRs classify."""
    vep = _vep(impl_prs=[_pr_17135(state="merged", labels=LABELS_17135_UNLABELED)])

    fetch_veps_module._apply_post_freeze_policy(vep, V1_10_DEADLINES, NOW)

    assert vep.post_freeze == _policy(True, [], [])


# --- Wiring into the pipeline -------------------------------------------------

def _kv_pr(number, vep_issue_number, labels, state="open", merged=False):
    url = f"https://github.com/kubevirt/kubevirt/pull/{number}"
    return {
        "number": number, "vep_issue_number": vep_issue_number, "state": state,
        "merged": merged, "base_ref": "main", "title": f"Impl PR #{number}",
        "url": url, "html_url": url, "created_at": "2026-03-12T17:15:52Z",
        "updated_at": "2026-10-23T08:00:00Z", "author": "lyarwood",
        "labels": list(labels),
    }


def test_fetch_veps_computes_post_freeze_end_to_end(monkeypatch):
    class FrozenDatetime(datetime):
        """The incident clock: the node's now() lands inside the v1.10
        freeze window, which the real today is long past."""

        @classmethod
        def now(cls, tz=None):
            return NOW if tz else NOW.replace(tzinfo=None)

    monkeypatch.setattr(fetch_veps_module, "datetime", FrozenDatetime)
    board_veps = {227: {
        "item_id": "PVTI_227", "title": "VEP 227: Enable UEFI Secure Boot for ARM64 guests",
        "url": "https://github.com/kubevirt/enhancements/issues/227",
        "state": "OPEN", "body": "", "fields": {"Status": "Tracked"},
        "labels": ["sig/compute"], "impl_prs": [],
    }}
    context = {
        "current_release": "v1.10",
        "board_veps": board_veps,
        "issues_index": [],
        "vep_files_index": [],
        "enhancements_prs": [],
        "prs_index": [_kv_pr(17135, 227, LABELS_17135_INCIDENT)],
        "vep_to_pr_mappings": {},
        "release_deadlines": dict(V1_10_DEADLINES),
    }
    monkeypatch.setattr(fetch_veps_module, "create_indexed_context",
                        lambda cache_max_age_minutes=60: context)

    veps = fetch_veps_module.fetch_veps_node({})["veps"]

    assert veps[0].post_freeze.in_code_freeze is True
    assert veps[0].post_freeze.merge_eligible_impl_prs == [17135]
    assert veps[0].post_freeze.merge_blocked_impl_prs == []


def test_llm_payload_carries_post_freeze_fact():
    vep = _vep(impl_prs=[_pr_17135(
        conversation={"approved_vep_labeled_at": "2026-09-15T15:25:07+00:00"})])
    vep.post_freeze = _policy(True, [17135], [])

    payload = analyze_module._vep_llm_payload(vep, "stabilization", None)

    assert payload["post_freeze"]["in_code_freeze"] is True
    assert payload["post_freeze"]["merge_eligible_impl_prs"] == [17135]
    assert payload["implementation_prs"][0]["conversation"]["approved_vep_labeled_at"] \
        == "2026-09-15T15:25:07+00:00"


def test_prompt_states_the_freeze_policy():
    vep = _vep(impl_prs=[_pr_17135()])

    with patch("nodes.analyze_combined.create_indexed_context",
               return_value=_indexed_context()), \
         patch("nodes.analyze_combined.invoke_llm_check",
               return_value=AnalyzeAttentionResponse()) as llm:
        analyze_module.analyze_combined_node(
            {"veps": [vep], "last_check_times": {}, "current_release": "v1.10"})

    _node, _context, system_prompt, user_prompt, _model = llm.call_args.args
    prompt = f"{system_prompt}\n{user_prompt}"
    assert "approved-vep" in prompt
    assert "in_code_freeze" in prompt
    assert "priority/critical-urgent" in prompt
    # The old blanket rule misread approved-vep PRs as violations.
    assert "post-freeze work + no exception = BLOCKER" not in prompt
    assert "Flag post-freeze commits without approved exception" not in prompt


def test_check_exceptions_no_longer_guesses_post_cf_activity():
    with patch("nodes.check_exceptions.invoke_llm_fetch",
               return_value=FetchResponse(context_updates=[])) as fetch:
        check_exceptions_module.check_exceptions_node(
            {"veps": [_vep()], "last_check_times": {}})

    _op, _ctx, system_prompt, user_prompt, _model = fetch.call_args.args
    prompt = f"{system_prompt}\n{user_prompt}"
    # The freeze window and post-CF activity are code-computed facts now
    # (the fetch LLM cannot see commits and only guessed).
    assert "has_post_cf_commits" not in prompt
    assert "post_freeze_pr_numbers" not in prompt


def test_governance_model_states_the_freeze_policy():
    from pathlib import Path

    doc = (Path(__file__).resolve().parent.parent / "docs" / "governance-model.md").read_text()
    assert "approved-vep" in doc
    assert "awaiting merge" in doc
    assert "Code Thaw" in doc
