"""Unit tests for the deterministic attention-level computation.

The level must be a pure function of the measured facts (scope, silence,
turn state, phase position) - every band comes from the accepted rubric
(plan item 6 + Addendum 2026-11-30). VEP and PR numbers here are synthetic
and must stay out of the eval set.
"""

import json
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import pytest

from services.indexer import (
    _enh_pr_summary_from_graphql,
    derive_pr_conversation_signals,
)
from services.urgency import VEPFacts, compute_urgency
from state import PRInfo

NOW = datetime(2026, 12, 1, tzinfo=UTC)


def _ago(days: int) -> datetime:
    return NOW - timedelta(days=days)


def _pr(number, state="open", merged_at=None, conversation=None,
        created_days_ago=30, labels=None, author="author1"):
    return SimpleNamespace(
        number=number, state=state, merged_at=merged_at,
        conversation=conversation or {}, created_at=_ago(created_days_ago),
        labels=labels or [], author=author)


def _stmt(days_ago: int, author="owner1"):
    return SimpleNamespace(created_at=_ago(days_ago), author=author, body="stmt")


def _vep(scope="committed", enhancement_prs=None, implementation_prs=None,
         owner_silent=False, pending_ping=None, owner_statements=None,
         deadline=None, exceptions=None, post_freeze=None, activity_days=1):
    return SimpleNamespace(
        scope=scope,
        enhancement_prs=enhancement_prs or [],
        implementation_prs=implementation_prs or [],
        owner_silent=owner_silent,
        pending_ping=pending_ping,
        owner_statements=owner_statements or [],
        context=SimpleNamespace(deadline=deadline or {}, exceptions=exceptions or {}),
        exceptions=exceptions or {},
        post_freeze=post_freeze,
        activity=SimpleNamespace(days_since_update=activity_days))


def _facts(fraction=0.5, days_to_next_freeze=36, days_to_cf=85,
           cycle_start=date(2026, 10, 21)):
    return {
        "fraction_through_phase": fraction,
        "days_to_next_freeze": days_to_next_freeze,
        "days_to_code_freeze": days_to_cf,
        "cycle_start_date": cycle_start,
    }


def _level(vep, phase="design", facts=None, **fact_overrides):
    overrides = {k: v for k, v in fact_overrides.items()}
    if "fraction" in overrides:
        overrides["fraction_through_phase"] = overrides.pop("fraction")
    if "days_to_cf" in overrides:
        overrides["days_to_code_freeze"] = overrides.pop("days_to_cf")
    merged_facts = {**(facts or _facts()), **overrides}
    return compute_urgency(vep, phase, merged_facts, boundary=None, now=NOW)


def test_returns_serializable_attention_shape():
    attention = _level(_vep(scope="out"))
    assert attention["attention_level"] == "ok"
    json.dumps(attention)  # serializable for the state cache
    assert set(attention) == {
        "attention_level", "attention_reasons", "health_summary", "compliance_flags",
        "suggested_action", "staleness", "phase"}


class TestScopeCaps:
    def test_out_of_scope_is_ok_with_cleanup_step(self):
        attention = _level(_vep(scope="out"))
        assert attention["attention_level"] == "ok"
        assert attention["suggested_action"] == "release team to remove it from this release's board"

    def test_undeclared_caps_needs_attention_at_watch(self):
        # Something open (an open proposal stuck on the reviewers) so the
        # phase band computes needs_attention - the scope cap demotes it.
        pr = _pr(7026, conversation={
            "approved_count": 0,
            "reviews": [{"author": "rev1", "state": "COMMENTED", "submitted_at": _ago(40).isoformat()}],
            "last_comment_author": "rev1", "last_comment_date": _ago(40).isoformat(),
            "last_commit_pushed_at": _ago(40).isoformat(),
        })
        vep = _vep(scope="undeclared", enhancement_prs=[pr])
        attention = _level(vep)
        assert attention["attention_level"] == "watch"
        assert any("capped at watch" in r["text"] for r in attention["attention_reasons"])

    def test_undeclared_with_open_pr_is_watch(self):
        vep = _vep(scope="undeclared", enhancement_prs=[_pr(7001)])
        assert _level(vep)["attention_level"] == "watch"

    def test_undeclared_with_pending_ping_is_watch(self):
        ping = SimpleNamespace(days_unanswered=3)
        vep = _vep(scope="undeclared", pending_ping=ping)
        assert _level(vep)["attention_level"] == "watch"

    def test_undeclared_with_only_open_impl_is_ok_in_design(self):
        # Implementation PRs are not a commitment signal before VEP Freeze,
        # so they do not keep an unconfirmed target open during design.
        impl = _pr(7213, state="open")
        vep = _vep(scope="undeclared", implementation_prs=[impl])
        attention = _level(vep)
        assert attention["attention_level"] == "ok"
        assert "no open proposal or pending ask" in attention["attention_reasons"][0]["text"]
        # Outside design the impl PR still counts as something open.
        assert _level(vep, phase="development")["attention_level"] == "watch"


class TestOwnerSilence:
    def test_silent_owner_is_watch_outside_the_red_window(self):
        vep = _vep(owner_silent=True, pending_ping=SimpleNamespace(days_unanswered=30))
        attention = _level(vep)
        assert attention["attention_level"] == "watch"
        assert attention["suggested_action"] == "owner to confirm the current release or drop it"

    def test_silent_owner_needs_attention_inside_three_weeks_of_a_freeze(self):
        vep = _vep(owner_silent=True, pending_ping=SimpleNamespace(days_unanswered=10))
        attention = _level(vep, days_to_next_freeze=10)
        assert attention["attention_level"] == "needs_attention"

    def test_fresh_pr_activity_overrides_the_silence_flag(self):
        # The pending ask is old, but the owner is demonstrably working the PR.
        pr = _pr(7002, conversation={"days_since_last_human_activity": 3})
        vep = _vep(owner_silent=True, pending_ping=SimpleNamespace(days_unanswered=200),
                   enhancement_prs=[pr])
        vep.owner_silent_band = "needs_attention"  # the fetch side is phase/merge blind
        # Falls through to the proposal band: reviewer wait with discussion.
        assert _level(vep)["attention_level"] == "watch"
        # The band still refreshes even though the fresh work overrides the
        # silence for the level.
        assert vep.owner_silent_band == "watch"

    def test_stale_pr_activity_does_not_override_the_silence_flag(self):
        pr = _pr(7003, conversation={"days_since_last_human_activity": 40})
        vep = _vep(owner_silent=True, pending_ping=SimpleNamespace(days_unanswered=200),
                   enhancement_prs=[pr])
        attention = _level(vep)
        assert attention["attention_level"] == "watch"
        assert any("unanswered" in r["text"].lower() for r in attention["attention_reasons"])

    @pytest.mark.parametrize("merged_design,expected", [
        (True, "watch"),
        (False, "needs_attention"),
    ])
    def test_silent_owner_near_freeze_caps_at_watch_for_a_merged_design(
            self, merged_design, expected):
        # A merged current-cycle design already met VEP Freeze - the freeze
        # the silence band escalates for - so the ask stays at watch.
        proposals = [_pr(7033, state="merged", merged_at=_ago(10))] if merged_design else []
        vep = _vep(owner_silent=True, pending_ping=SimpleNamespace(days_unanswered=30),
                   enhancement_prs=proposals)
        vep.owner_silent_band = "needs_attention"  # the fetch side is phase/merge blind
        attention = _level(vep, days_to_next_freeze=10)
        assert attention["attention_level"] == expected
        assert attention["suggested_action"] == "owner to answer the pending ask"
        assert vep.owner_silent_band == expected

    def test_silent_owner_band_cap_is_design_only(self):
        # Outside design a merged design does not cap the band: near a
        # freeze it escalates to needs_attention, while the level comes
        # from the implementation bands.
        proposals = [_pr(7034, state="merged", merged_at=_ago(10))]
        vep = _vep(owner_silent=True, pending_ping=SimpleNamespace(days_unanswered=30),
                   enhancement_prs=proposals)
        vep.owner_silent_band = "watch"
        _level(vep, phase="development", days_to_next_freeze=10)
        assert vep.owner_silent_band == "needs_attention"


class TestDesignOpenProposals:
    def test_authors_turn_is_watch(self):
        pr = _pr(7004, conversation={"changes_requested_unaddressed": True})
        vep = _vep(enhancement_prs=[pr])
        attention = _level(vep)
        assert attention["attention_level"] == "watch"
        assert attention["suggested_action"] == "author to address the blockers on the proposal PR"

    def test_author_turn_does_not_mask_a_stuck_reviewer_side_pr(self):
        draft = _pr(7022, conversation={"waiting_on": "author", "waiting_days": 5,
                                        "waiting_reason": "draft"})
        stuck = _pr(7023, conversation={
            "waiting_on": "reviewers", "waiting_days": 90, "waiting_reason": "awaiting review",
            "approved_count": 0,
            "reviews": [{"author": "rev1", "state": "COMMENTED", "submitted_at": _ago(90).isoformat()}],
            "last_comment_author": "rev1", "last_comment_date": _ago(90).isoformat(),
        })
        attention = _level(_vep(enhancement_prs=[draft, stuck]))
        assert attention["attention_level"] == "needs_attention"
        assert "90" in attention["health_summary"]

    def test_waiting_on_author_new_shape_is_watch(self):
        pr = _pr(7005, conversation={"waiting_on": "author", "waiting_days": 12,
                                     "waiting_reason": "draft"})
        assert _level(_vep(enhancement_prs=[pr]))["attention_level"] == "watch"

    def test_fully_approved_and_fresh_is_ok(self):
        pr = _pr(7006, conversation={
            "approved_count": 2,
            "reviews": [{"author": "rev1", "state": "APPROVED", "submitted_at": _ago(3).isoformat()}],
            "last_comment_author": "rev1", "last_comment_date": _ago(3).isoformat(),
        })
        assert _level(_vep(enhancement_prs=[pr]))["attention_level"] == "ok"

    def test_fully_approved_but_stalled_is_watch(self):
        pr = _pr(7007, conversation={
            "approved_count": 3,
            "reviews": [{"author": "rev1", "state": "APPROVED", "submitted_at": _ago(60).isoformat()}],
            "last_comment_author": "rev1", "last_comment_date": _ago(40).isoformat(),
        })
        attention = _level(_vep(enhancement_prs=[pr]))
        assert attention["attention_level"] == "watch"

    def test_approved_but_never_engaged_is_watch(self):
        pr = _pr(7008, conversation={"approved_count": 2})
        attention = _level(_vep(enhancement_prs=[pr]))
        assert attention["attention_level"] == "watch"

    def test_one_approval_with_open_impl_is_ok(self):
        pr = _pr(7009, conversation={"approved_count": 1})
        impl = _pr(7211, state="open")
        attention = _level(_vep(enhancement_prs=[pr], implementation_prs=[impl]))
        assert attention["attention_level"] == "ok"
        assert attention["suggested_action"] == "approver to review the proposal"

    def test_one_approval_alone_is_routine_progress(self):
        pr = _pr(7024, conversation={"approved_count": 1})
        attention = _level(_vep(enhancement_prs=[pr]))
        assert attention["attention_level"] == "ok"

    def test_green_proposal_band_with_blocked_impl_is_ok(self):
        pr = _pr(7025, conversation={
            "approved_count": 0,
            "last_comment_author": "rev1", "last_comment_date": _ago(1).isoformat(),
            "last_commit_pushed_at": _ago(2).isoformat(),
        })
        impl = _pr(7212, labels=["do-not-merge/hold"])
        attention = _level(_vep(enhancement_prs=[pr], implementation_prs=[impl]))
        assert attention["attention_level"] == "ok"

    def test_reviewer_wait_without_engagement_escalates_after_four_weeks(self):
        pr = _pr(7010, conversation={
            "approved_count": 0,
            "reviews": [{"author": "rev1", "state": "COMMENTED", "submitted_at": _ago(30).isoformat()}],
            "last_comment_author": "rev1", "last_comment_date": _ago(30).isoformat(),
            "last_commit_pushed_at": _ago(30).isoformat(),
        })
        attention = _level(_vep(enhancement_prs=[pr]))
        assert attention["attention_level"] == "needs_attention"

    def test_reviewer_wait_three_weeks_without_engagement_is_watch(self):
        # The Addendum-5 threshold is four weeks (two near a freeze); three
        # weeks of maintainer silence outside that window stays watch.
        pr = _pr(7027, conversation={
            "approved_count": 0,
            "reviews": [{"author": "rev1", "state": "COMMENTED", "submitted_at": _ago(24).isoformat()}],
            "last_comment_author": "rev1", "last_comment_date": _ago(24).isoformat(),
            "last_commit_pushed_at": _ago(24).isoformat(),
        })
        attention = _level(_vep(enhancement_prs=[pr]))
        assert attention["attention_level"] == "watch"

    def test_active_discussion_caps_a_long_wait_at_watch(self):
        pr = _pr(7011, conversation={
            "approved_count": 0,
            "last_comment_author": "rev1", "last_comment_date": _ago(5).isoformat(),
            "last_commit_pushed_at": _ago(40).isoformat(),
        })
        assert _level(_vep(enhancement_prs=[pr]))["attention_level"] == "watch"

    def test_bot_comment_is_not_engagement(self):
        pr = _pr(7012, conversation={
            "approved_count": 0,
            "last_comment_author": "kubevirt-commenter-bot", "last_comment_date": _ago(2).isoformat(),
            "last_commit_pushed_at": _ago(34).isoformat(),
        })
        assert _level(_vep(enhancement_prs=[pr]))["attention_level"] == "needs_attention"

    def test_authors_own_comment_is_not_maintainer_engagement(self):
        # The real path: a proposal PR mapped from a GraphQL listing node,
        # its conversation grounded from the PR conversation query, PRInfo
        # built the way fetch_veps builds it. The author's own recent
        # comment must not reset the maintainer-response clock.
        node = {
            "number": 7032,
            "title": "VEP-10: propose something",
            "state": "OPEN",
            "body": "",
            "url": "https://github.com/kubevirt/enhancements/pull/7032",
            "isDraft": False,
            "merged": False,
            "mergedAt": None,
            "createdAt": _ago(60).isoformat(),
            "updatedAt": _ago(2).isoformat(),
            "author": {"login": "author1"},
            "labels": {"nodes": []},
            "files": {"nodes": []},
        }
        pr_data = _enh_pr_summary_from_graphql(node)
        payload = {
            "author": {"login": "author1"},
            "isDraft": False,
            "labels": {"nodes": []},
            "reviews": {"nodes": []},
            "comments": {"nodes": [
                {"author": {"login": "rev1"}, "createdAt": _ago(30).isoformat(),
                 "body": "Looks mostly good, one more thing"},
                {"author": {"login": "author1"}, "createdAt": _ago(2).isoformat(),
                 "body": "Addressed the remaining comment"},
            ]},
            "commits": {"totalCount": 2, "nodes": []},
        }
        pr = PRInfo(
            number=pr_data["number"],
            title=pr_data["title"],
            url=pr_data["url"],
            state=pr_data["state"],
            created_at=_ago(60),
            updated_at=_ago(2),
            author=pr_data.get("author") or "unknown",
            conversation=derive_pr_conversation_signals(payload, NOW),
        )
        facts = VEPFacts(_vep(enhancement_prs=[pr]), "design", _facts(), boundary=None, now=NOW)
        assert facts.open_proposals[0].engagement_days == 30

    def test_never_reviewed_young_proposal_is_ok(self):
        pr = _pr(7013, created_days_ago=5, conversation={
            "approved_count": 0,
            "last_commit_pushed_at": _ago(5).isoformat(),
        })
        assert _level(_vep(enhancement_prs=[pr]))["attention_level"] == "ok"

    def test_near_freeze_shortens_the_no_response_window(self):
        pr = _pr(7014, conversation={
            "approved_count": 0,
            "reviews": [{"author": "rev1", "state": "COMMENTED", "submitted_at": _ago(16).isoformat()}],
            "last_comment_author": "rev1", "last_comment_date": _ago(16).isoformat(),
            "last_commit_pushed_at": _ago(20).isoformat(),
        })
        vep = _vep(enhancement_prs=[pr])
        assert _level(vep, days_to_next_freeze=10)["attention_level"] == "needs_attention"
        assert _level(vep, days_to_next_freeze=36)["attention_level"] == "watch"

    def test_near_freeze_two_week_silence_boundary(self):
        def engagement(days):
            return _pr(7028, conversation={
                "approved_count": 0,
                "reviews": [{"author": "rev1", "state": "COMMENTED", "submitted_at": _ago(days).isoformat()}],
                "last_comment_author": "rev1", "last_comment_date": _ago(days).isoformat(),
                "last_commit_pushed_at": _ago(days).isoformat(),
            })

        vep_13 = _vep(enhancement_prs=[engagement(13)])
        vep_15 = _vep(enhancement_prs=[engagement(15)])
        assert _level(vep_13, days_to_next_freeze=10)["attention_level"] == "watch"
        assert _level(vep_15, days_to_next_freeze=10)["attention_level"] == "needs_attention"

    def test_new_shape_turn_state_used_when_present(self):
        # waiting_on reviewers for 40 days, but a maintainer commented 3 days
        # ago: the discussion cap applies.
        pr = _pr(7015, conversation={
            "waiting_on": "reviewers", "waiting_days": 40, "waiting_reason": "awaiting review",
            "approved_count": 0,
            "last_comment_author": "rev1", "last_comment_date": _ago(3).isoformat(),
        })
        assert _level(_vep(enhancement_prs=[pr]))["attention_level"] == "watch"

    def test_re_review_wait_counts_despite_stale_approvals(self):
        # Two approving reviews, but the turn state says a push awaits
        # re-review: the approvals predate the push and are not current,
        # so the no-response band applies (Addendum 5).
        pr = _pr(7029, conversation={
            "waiting_on": "reviewers", "waiting_days": 45,
            "waiting_reason": "re-review after push",
            "approved_count": 2,
            "reviews": [{"author": "rev1", "state": "APPROVED", "submitted_at": _ago(50).isoformat()}],
            "last_comment_author": "rev1", "last_comment_date": _ago(45).isoformat(),
        })
        attention = _level(_vep(enhancement_prs=[pr]))
        assert attention["attention_level"] == "needs_attention"

    def test_old_change_request_does_not_age_a_fresh_re_review_wait(self):
        # The author answered a 40-day-old change request with a push two
        # days ago: the reviewers have had the PR for two days, not 40.
        pr = _pr(7035, conversation={
            "waiting_on": "reviewers", "waiting_days": 2,
            "waiting_reason": "re-review after push",
            "approved_count": 0,
            "reviews": [{"author": "rev1", "state": "CHANGES_REQUESTED", "submitted_at": _ago(40).isoformat()}],
            "last_comment_author": "rev1", "last_comment_date": _ago(40).isoformat(),
            "last_commit_pushed_at": _ago(2).isoformat(),
        })
        assert _level(_vep(enhancement_prs=[pr]))["attention_level"] == "ok"

    def test_fresh_discussion_on_one_pr_does_not_mask_an_unreviewed_one(self):
        engaged = _pr(7030, conversation={
            "approved_count": 0,
            "last_comment_author": "rev1", "last_comment_date": _ago(3).isoformat(),
            "last_commit_pushed_at": _ago(3).isoformat(),
        })
        unreviewed = _pr(7031, conversation={
            "approved_count": 0,
            "last_commit_pushed_at": _ago(40).isoformat(),
        })
        attention = _level(_vep(enhancement_prs=[engaged, unreviewed]))
        assert attention["attention_level"] == "needs_attention"
        assert "40" in attention["health_summary"]

    def test_approver_wait_new_shape_no_response_escalates(self):
        pr = _pr(7016, conversation={
            "waiting_on": "approver", "waiting_days": 74, "waiting_reason": "lgtm without approve",
            "approved_count": 0,
            "reviews": [{"author": "rev1", "state": "APPROVED", "submitted_at": _ago(80).isoformat()}],
            "last_comment_author": "rev1", "last_comment_date": _ago(74).isoformat(),
        })
        assert _level(_vep(enhancement_prs=[pr]))["attention_level"] == "needs_attention"


class TestDesignNoProposal:
    def test_proposal_merged_this_cycle_is_ok(self):
        pr = _pr(7017, state="merged", merged_at=_ago(10))
        assert _level(_vep(enhancement_prs=[pr]))["attention_level"] == "ok"

    def test_proposal_merged_this_cycle_with_impl_blocked_is_ok(self):
        pr = _pr(7018, state="merged", merged_at=_ago(10))
        impl = _pr(7202, labels=["lifecycle/rotten"])
        vep = _vep(enhancement_prs=[pr], implementation_prs=[impl])
        assert _level(vep)["attention_level"] == "ok"

    def test_no_current_proposal_inactive_owner_past_half_phase_is_red(self):
        pr = _pr(7019, state="merged", merged_at=_ago(120))  # previous cycle
        vep = _vep(enhancement_prs=[pr], owner_statements=[_stmt(60)])
        attention = _level(vep, fraction=0.6)
        assert attention["attention_level"] == "needs_attention"

    def test_no_current_proposal_active_owner_is_watch(self):
        pr = _pr(7020, state="merged", merged_at=_ago(120))
        vep = _vep(enhancement_prs=[pr], owner_statements=[_stmt(6)])
        assert _level(vep)["attention_level"] == "watch"

    def test_no_current_proposal_with_fresh_impl_progress_is_watch(self):
        impl = _pr(7203, state="merged", merged_at=_ago(4))
        vep = _vep(implementation_prs=[impl], owner_statements=[_stmt(6)])
        assert _level(vep)["attention_level"] == "watch"

    def test_no_prs_at_all_inactive_owner_is_red(self):
        vep = _vep(owner_statements=[_stmt(90)])
        assert _level(vep, fraction=0.6)["attention_level"] == "needs_attention"


class TestDevelopmentPhase:
    def test_no_impl_prs_late_in_phase_is_red(self):
        assert _level(_vep(), phase="development", fraction=0.7)["attention_level"] == "needs_attention"

    def test_no_impl_prs_mid_phase_is_watch(self):
        assert _level(_vep(), phase="development", fraction=0.3)["attention_level"] == "watch"

    def test_no_impl_prs_early_in_phase_is_ok(self):
        assert _level(_vep(), phase="development", fraction=0.1)["attention_level"] == "ok"

    def test_all_impl_merged_is_ok(self):
        impl = _pr(7204, state="merged", merged_at=_ago(10))
        assert _level(_vep(implementation_prs=[impl]), phase="development")["attention_level"] == "ok"

    def test_author_blocked_close_to_code_freeze_is_red(self):
        impl = _pr(7205, conversation={"waiting_on": "author", "waiting_days": 20,
                                       "waiting_reason": "blocked by dco-signoff: no"})
        vep = _vep(implementation_prs=[impl])
        attention = _level(vep, phase="development", days_to_cf=20)
        assert attention["attention_level"] == "needs_attention"

    def test_author_blocked_far_from_code_freeze_is_watch(self):
        impl = _pr(7206, conversation={"waiting_on": "author", "waiting_days": 20,
                                       "waiting_reason": "blocked by dco-signoff: no"})
        vep = _vep(implementation_prs=[impl])
        assert _level(vep, phase="development", days_to_cf=60)["attention_level"] == "watch"

    def test_impl_waiting_on_reviewers_no_response_is_red(self):
        impl = _pr(7207, conversation={
            "waiting_on": "reviewers", "waiting_days": 30, "waiting_reason": "awaiting review",
            "approved_count": 0,
            "reviews": [{"author": "rev1", "state": "COMMENTED", "submitted_at": _ago(30).isoformat()}],
            "last_comment_author": "rev1", "last_comment_date": _ago(30).isoformat(),
        })
        vep = _vep(implementation_prs=[impl])
        assert _level(vep, phase="development")["attention_level"] == "needs_attention"

    def test_impl_on_unmerged_design_after_ef_is_red(self):
        impl = _pr(7208, conversation={"waiting_on": "reviewers", "waiting_days": 3,
                                       "waiting_reason": "awaiting review"})
        vep = _vep(implementation_prs=[impl], deadline={"ef_passed": True})
        assert _level(vep, phase="development")["attention_level"] == "needs_attention"

    @pytest.mark.parametrize("exception,merged_design,expected", [
        (False, False, "needs_attention"),
        (True, False, "ok"),
        (False, True, "ok"),
    ])
    def test_missed_vep_freeze_after_ef_early_in_phase(self, exception, merged_design, expected):
        # Past VEP Freeze a VEP with no current-cycle merge and no exception
        # is a violation however the implementation stands, so the red fires
        # even early in the phase; an exception or a merged design keeps the
        # normal early-phase band.
        proposals = [_pr(7214, state="merged", merged_at=_ago(10))] if merged_design else []
        vep = _vep(enhancement_prs=proposals, deadline={"ef_passed": True},
                   exceptions={"exception_issue_number": 7999} if exception else {})
        attention = _level(vep, phase="development", fraction=0.1)
        assert attention["attention_level"] == expected


class TestFreezeWindow:
    def _post_freeze(self, blocked, eligible):
        return SimpleNamespace(in_code_freeze=True,
                               merge_blocked_impl_prs=blocked,
                               merge_eligible_impl_prs=eligible)

    def test_blocked_without_exception_is_red(self):
        vep = _vep(post_freeze=self._post_freeze([7301], []))
        attention = _level(vep, phase="stabilization")
        assert attention["attention_level"] == "needs_attention"

    def test_merge_routed_is_watch(self):
        vep = _vep(post_freeze=self._post_freeze([], [7302]))
        assert _level(vep, phase="stabilization")["attention_level"] == "watch"

    def test_blocked_with_exception_is_watch(self):
        vep = _vep(post_freeze=self._post_freeze([7303], []),
                   exceptions={"exception_issue_number": 7999})
        assert _level(vep, phase="stabilization")["attention_level"] == "watch"

    @pytest.mark.parametrize("exception,expected", [
        (False, "needs_attention"),
        (True, "watch"),
    ])
    def test_missed_vep_freeze_outranks_the_freeze_window_bands(self, exception, expected):
        # VEP Freeze passed with no current-cycle VEP PR merged: the
        # violation is implementation-blind, so even a merge-routed impl PR
        # cannot cap it at watch - only a freeze exception can.
        vep = _vep(deadline={"ef_passed": True},
                   exceptions={"exception_issue_number": 7999} if exception else {},
                   post_freeze=self._post_freeze([], [7304]))
        attention = _level(vep, phase="stabilization")
        assert attention["attention_level"] == expected


class TestDeterministicNextStepForm:
    """Every deterministic suggested_action renders verbatim as the board
    comment's Next line, so each must read "<role> to <action>"."""

    @pytest.mark.parametrize("vep,phase,facts", [
        (_vep(scope="out"), "design", _facts()),
        (_vep(owner_silent=True), "design", _facts()),
        (_vep(enhancement_prs=[_pr(7021, conversation={"changes_requested_unaddressed": True})]),
         "design", _facts()),
        (_vep(owner_statements=[_stmt(60)]), "design", {**_facts(), "fraction_through_phase": 0.6}),
        (_vep(implementation_prs=[_pr(7210, conversation={"waiting_on": "author", "waiting_days": 20})]),
         "development", _facts()),
    ])
    def test_actions_are_role_form(self, vep, phase, facts):
        action = compute_urgency(vep, phase, facts, boundary=None, now=NOW)["suggested_action"]
        assert action is None or action.split(" to ")[0] in (
            "author", "reviewer", "approver", "owner", "release team")
