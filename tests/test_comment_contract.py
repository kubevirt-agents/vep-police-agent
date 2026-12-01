"""The board comment contract (services.comment_contract).

A board comment is "<fact>. Next: <role> to <action>.", written only from the
VEP's fact sheet. These tests pin each validator rule, that the fact sheet
lists exactly the PRs of the board's PR fields with their turn state, and
that the code-written "(auto)" comment always passes the validator.
"""

from datetime import UTC, datetime, timedelta

import pytest

from services.comment_contract import (
    auto_comment,
    build_fact_sheet,
    person_logins,
    render_comment,
    validate_comment,
)
from state import (
    PRInfo,
    RelatedVEP,
    VEPActivity,
    VEPComment,
    VEPCompliance,
    VEPInfo,
    VEPMilestone,
    VEPPing,
)

NOW = datetime(2026, 12, 1, tzinfo=UTC)

SHEET = {
    "tracker": 4242,
    "board_status": "Proposed for consideration",
    "scope": "declared",
    "target_stage": "Beta",
    "related_veps": [4141],
    "proposal_prs": [{"number": 424201, "state": "open", "turn": "reviewer",
                      "turn_reason": "awaiting review", "waiting_days": 30}],
    "impl_prs": [{"number": 424301, "state": "merged", "merged_on": "2026-11-20"}],
    "pending_ask_days": None,
}
VALID = "Beta proposal #424201 has waited 30 days for a first review. Next: reviewer to review #424201."


def _pr(number, state="open", conversation=None, merged_at=None, author="author1", **kwargs):
    return PRInfo(number=number, title=f"PR {number}", url=f"https://example.com/{number}",
                  state=state, created_at=NOW - timedelta(days=60),
                  updated_at=NOW - timedelta(days=1), author=author, merged_at=merged_at,
                  conversation=conversation or {}, **kwargs)


def _vep(enhancement_prs=(), implementation_prs=(), status="unset", **kwargs):
    defaults = {
        "tracking_issue_id": 4242,
        "name": "vep-4242",
        "title": "Synthetic VEP",
        "owner": "owner1",
        "owning_sig": "compute",
        "status": "open",
        "last_updated": NOW,
        "created_at": NOW - timedelta(days=400),
        "current_milestone": VEPMilestone(
            version="v1.11", status=status, promotion_phase="unknown",
            exception_phase="None", target_stage="unknown", all_code_prs_merged=False),
        "compliance": VEPCompliance(tracker_closed=False, prs_linked=True, labels_valid=True),
        "activity": VEPActivity(last_activity=NOW, days_since_update=1),
        "tracking_issue": None,
        "enhancement_prs": list(enhancement_prs),
        "implementation_prs": list(implementation_prs),
    }
    defaults.update(kwargs)
    return VEPInfo(**defaults)


def _row(proposal_numbers=(), impl_numbers=()):
    """A summary-table row: the board's Proposal PRs and Impl PRs fields."""
    return {
        "proposal_prs": [{"number": n, "url": f"https://example.com/{n}"} for n in proposal_numbers],
        "impl_prs": [{"number": n, "url": f"https://example.com/{n}"} for n in impl_numbers],
    }


@pytest.mark.parametrize("comment, rule", [
    ("Implementation #424999 merged. Next: author to land the rest.", "cites #424999"),
    ("Implementation https://github.com/kubevirt/kubevirt/pull/424999 merged. Next: author to land it.",
     "cites #424999"),
    ("Implementation PR 424999 shipped. Next: author to land it.", "cites #424999"),
    ("Related https://github.com/kubevirt/enhancements/issues/424999 landed earlier. Next: owner to confirm the plan.",
     "cites #424999"),
    ("Blocked on VEP 4150, whose proposal is stalled. Next: owner to confirm the plan.",
     "names VEP 4150"),
    ("The attention_level is high. Next: reviewer to review #424201.", "code identifiers"),
    ("Tracked for this release. Next: reviewer to review #424201.", '"Tracked"'),
    ("Not tracked yet. Next: reviewer to review #424201.", '"Tracked"'),
    ("@someone owes a review. Next: reviewer to review #424201.", "names a person"),
    ("JDoe owes a review. Next: reviewer to review #424201.", "names a person"),
    ("Proposal " + "waiting " * 32 + "on review. Next: reviewer to review #424201.", "characters"),
    ("Proposal #424201 is waiting on review.", '"Next: <role> to <action>."'),
    ("Proposal #424201 is waiting. Next: reviewers to review it.", '"Next: <role> to <action>."'),
    ("Proposal #424201 is waiting. Next: ping the reviewers.", '"Next: <role> to <action>."'),
    ("Next: reviewer to review #424201.", '"Next: <role> to <action>."'),
    ("Waiting. Next: owner to decide. Next: reviewer to review #424201.",
     '"Next: <role> to <action>."'),
], ids=["cited-hash", "cited-url", "cited-bare-pr", "cited-issues-url", "unrelated-vep",
        "snake-case", "tracked",
        "tracked-lowercase", "handle", "login", "too-long", "no-next", "plural-role", "no-role",
        "no-fact", "two-next"])
def test_validator_flags_each_rule(comment, rule):
    errors = validate_comment(comment, SHEET, {"jdoe"})

    assert len(errors) == 1, errors
    assert rule in errors[0]


@pytest.mark.parametrize("comment, status", [
    (VALID, "Proposed for consideration"),
    ("Tracking issue #4242 has no open ask. Next: owner to confirm the plan for this release.",
     "unset"),
    ("Blocked on VEP 4141, whose proposal is stalled. Next: owner to confirm the plan by 2027-01-06.",
     "unset"),
    ("VEP 4242 is waiting on its proposal. Next: reviewer to review #424201.",
     "unset"),
    ("Tracked with implementation #424301 merged. Next: author to land the remaining work.",
     "Tracked"),
], ids=["sheet-pr", "own-tracker", "other-vep-by-name", "own-tracker-by-name", "tracked-status"])
def test_validator_accepts_contract_comments(comment, status):
    assert validate_comment(comment, {**SHEET, "board_status": status}, {"jdoe"}) == []


def test_fact_sheet_lists_exactly_the_board_pr_fields():
    # The VEP data also carries a pre-cycle merged proposal and a previous-
    # release impl PR; the board fields show neither. A board PR the VEP data
    # lacks (widened by the summary table) carries the row's own metadata:
    # state always, merged_on when merged, never an invented turn.
    vep = _vep(
        enhancement_prs=[
            _pr(424200, state="merged", merged_at=NOW - timedelta(days=300)),
            _pr(424201, conversation={"waiting_on": "reviewers", "waiting_reason": "awaiting review",
                                      "waiting_days": 30}),
        ],
        implementation_prs=[
            _pr(424300, state="merged", merged_at=NOW - timedelta(days=200)),
            _pr(424301, state="merged", merged_at=datetime(2026, 11, 20, tzinfo=UTC)),
        ],
        related_veps=[RelatedVEP(tracking_issue_id=4141, title="Stalled parent design"),
                      RelatedVEP(tracking_issue_id=4142, title="Sibling VEP")],
        status="Tracked",
    )

    row = _row([424201], [424301])
    row["proposal_prs"].append({"number": 424202, "url": "https://example.com/424202",
                                "state": "open"})
    row["impl_prs"].append({"number": 424399, "url": "https://example.com/424399",
                            "state": "merged", "merged_on": "2026-11-28"})
    sheet = build_fact_sheet(vep, row, NOW)

    assert sheet["tracker"] == 4242
    assert sheet["related_veps"] == [4141, 4142]
    assert sheet["board_status"] == "Tracked"
    assert [pr["number"] for pr in sheet["proposal_prs"]] == [424201, 424202]
    assert sheet["proposal_prs"][1] == {"number": 424202, "state": "open"}
    assert [pr["number"] for pr in sheet["impl_prs"]] == [424301, 424399]
    assert sheet["impl_prs"][0] == {"number": 424301, "state": "merged", "merged_on": "2026-11-20"}
    assert sheet["impl_prs"][1] == {"number": 424399, "state": "merged", "merged_on": "2026-11-28"}


@pytest.mark.parametrize("conversation, pr_kwargs, turn, reason, waiting_days", [
    ({"waiting_on": "reviewers", "waiting_reason": "re-review after push", "waiting_days": 9},
     {}, "reviewer", "re-review after push", 9),
    ({"waiting_on": "approver", "waiting_reason": "lgtm without approve", "waiting_days": 4},
     {}, "approver", "lgtm without approve", 4),
    ({"waiting_on": "author", "waiting_reason": "unaddressed change request", "waiting_days": 12},
     {}, "author", "unaddressed change request", 12),
    ({"waiting_on": None, "waiting_reason": "approved", "has_lgtm": True, "has_approved": True},
     {}, None, "approved", None),
    # Older conversation shape (no computed turn), as in caches and the frozen fixtures.
    ({"changes_requested_unaddressed": True}, {}, "author", "unaddressed change request", None),
    ({}, {"is_draft": True}, "author", "draft", None),
    ({"approved_count": 1}, {}, "approver", "only the final approval missing", None),
    ({"approved_count": 0, "last_commit_pushed_at": (NOW - timedelta(days=15)).isoformat()},
     {}, "reviewer", "awaiting review", 15),
], ids=["re-review", "approver", "author-cr", "approved", "old-cr", "old-draft",
        "old-one-approval", "old-awaiting"])
def test_fact_sheet_open_pr_turn(conversation, pr_kwargs, turn, reason, waiting_days):
    vep = _vep(enhancement_prs=[_pr(424201, conversation=conversation, **pr_kwargs)])

    facts = build_fact_sheet(vep, _row([424201]), NOW)["proposal_prs"][0]

    assert (facts["turn"], facts["turn_reason"], facts["waiting_days"]) == (turn, reason, waiting_days)


def _computed(summary, action=None, level="watch"):
    return {"attention_level": level, "health_summary": summary, "suggested_action": action,
            "attention_reasons": [{"kind": "review", "text": summary}], "computed_level": level}


@pytest.mark.parametrize("open_pr, action", [
    ({"turn": "reviewer", "turn_reason": "awaiting review"}, "reviewer to review #424201"),
    ({"turn": "reviewer", "turn_reason": "re-review after push"}, "reviewer to re-review #424201"),
    ({"turn": "approver", "turn_reason": "lgtm without approve"}, "approver to approve #424201"),
    ({"turn": "author", "turn_reason": "draft"}, "author to mark #424201 ready for review"),
    ({"turn": "author", "turn_reason": "own hold"}, "author to lift the hold on #424201"),
    ({"turn": "author", "turn_reason": "blocked by needs-rebase"},
     "author to clear the blockers on #424201"),
    ({"turn": "author", "turn_reason": "unaddressed change request"},
     "author to address the review feedback on #424201"),
    ({"turn": None, "turn_reason": "approved"}, "author to get #424201 merged"),
], ids=["review", "re-review", "approve", "draft", "hold", "blockers", "feedback", "approved"])
def test_auto_comment_takes_the_next_step_from_whose_turn(open_pr, action):
    sheet = {**SHEET, "proposal_prs": [{"number": 424201, "state": "open", **open_pr}]}
    computed = _computed("Proposal under review with recent activity.")

    fact, next_step = auto_comment(computed, computed, sheet)

    assert (fact, next_step) == ("Proposal under review with recent activity", action)
    assert validate_comment(render_comment(fact, next_step, auto=True), sheet, set()) == []


@pytest.mark.parametrize("impl_prs, proposal_prs, action", [
    ([{"number": 424301, "state": "merged"}], [],
     "owner to confirm the remaining work for this release"),
    ([], [{"number": 424201, "state": "merged"}], "author to start the implementation"),
    ([], [], "owner to confirm the plan for this release"),
], ids=["impl-landed", "design-merged", "nothing-on-board"])
def test_auto_comment_next_step_without_an_open_pr(impl_prs, proposal_prs, action):
    sheet = {**SHEET, "proposal_prs": proposal_prs, "impl_prs": impl_prs}
    computed = _computed("Design merged for the targeted stage.", level="ok")

    assert auto_comment(computed, computed, sheet)[1] == action


def test_auto_comment_keeps_the_computed_next_step():
    computed = _computed("No proposal for the targeted stage yet.",
                         "owner to open a proposal for the targeted stage")

    comment = render_comment(*auto_comment(computed, computed, SHEET), auto=True)

    assert comment == ("(auto) No proposal for the targeted stage yet. "
                       "Next: owner to open a proposal for the targeted stage.")
    assert validate_comment(comment, SHEET, set()) == []


def test_auto_comment_explains_an_applied_llm_move():
    computed = _computed("Proposal waiting on reviewers for 9 days.")
    final = {**computed, "attention_level": "needs_attention",
             "level_move": {"direction": 1, "reason_code": "CONTESTED", "applied": True}}

    fact, _action = auto_comment(computed, final, SHEET)

    assert fact == "Proposal waiting on reviewers for 9 days, raised a level as the direction is contested"


def test_person_logins_cover_the_vep_data_and_the_maintainers():
    conversation = {
        "reviews": [{"author": "Reviewer1", "state": "APPROVED"}],
        "recent_comments": [{"author": "commenter1", "body": "ping"}],
        "last_comment_author": "commenter2",
        "unaddressed_by": ["reviewer2"],
    }
    vep = _vep(
        enhancement_prs=[_pr(424201, conversation=conversation, author="prauthor")],
        board_fields={"assignees": ["assignee1"], "author": "trackerauthor"},
        owner_statements=[VEPComment(author="speaker1", created_at=NOW, body="plan")],
        pending_ping=VEPPing(asked_by="asker1", asked_at=NOW, days_unanswered=3,
                             mentions=["mentioned1"]),
        owner="unknown",
    )

    logins = person_logins(vep)

    assert {"reviewer1", "commenter1", "commenter2", "reviewer2", "prauthor", "assignee1",
            "trackerauthor", "speaker1", "asker1", "mentioned1"} <= logins
    assert "iholder101" in logins  # a known maintainer (release team / enhancements approver)
    assert "unknown" not in logins
