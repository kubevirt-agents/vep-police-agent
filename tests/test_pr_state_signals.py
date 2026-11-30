"""PR state as facts: whose turn, blockers, waiting days.

Fixtures are reshaped from real kubevirt PR conversations
(fetched read-only 2026-12-01). Each case pins one bug the review-state
derivation must fix: a standing change request hidden behind COMMENTED
reviews, a push after a change request, a draft, an author-placed hold
issued as an inline review comment, a hold plus failing DCO, an
approver wait (lgtm without approve), slash-only comments counting as
activity, a stale change request outranking both merge labels, and a
rebase restarting the reviewers' clock (the turn counts from the first
push after the latest maintainer engagement instead). Date arithmetic
uses real datetimes, no hardcoded day counts, per repo test convention.
"""

from datetime import UTC, datetime, timedelta

from services.indexer import derive_pr_conversation_signals
from state import PRInfo

NOW = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)


def _iso(dt: datetime) -> str:
    return dt.isoformat().replace("+00:00", "Z")


def _at(iso: str) -> datetime:
    return datetime.fromisoformat(iso.replace("Z", "+00:00"))


def _days_since(iso: str) -> int:
    return (NOW - _at(iso)).days


def _review(author: str, state: str, submitted_at: str, body: str = "") -> dict:
    return {
        "author": {"login": author},
        "state": state,
        "submittedAt": submitted_at,
        "body": body,
    }


def _comment(author: str, created_at: str, body: str) -> dict:
    return {"author": {"login": author}, "createdAt": created_at, "body": body}


def _labeled(label: str, actor: str, created_at: str) -> dict:
    return {
        "__typename": "LabeledEvent",
        "label": {"name": label},
        "actor": {"login": actor},
        "createdAt": created_at,
    }


def _push_event(at: str, force: bool = True, committed_at: str | None = None) -> dict:
    if force:
        return {"__typename": "HeadRefForcePushedEvent", "createdAt": at}
    return {"__typename": "PullRequestCommit",
            "commit": {"committedDate": committed_at or at, "pushedDate": at}}


def _payload(
    reviews: list[dict] | None = None,
    comments: list[dict] | None = None,
    labels: list[str] | None = None,
    is_draft: bool = False,
    author: str = "author1",
    pushed_at: str | None = None,
    commit_count: int = 1,
    timeline: list[dict] | None = None,
    created_at: str | None = None,
    ready_for_review_at: str | None = None,
    pushes: list[dict] | None = None,
) -> dict:
    payload = {
        "isDraft": is_draft,
        "author": {"login": author},
        "labels": {"nodes": [{"name": l} for l in labels or []]},
        "reviews": {"nodes": reviews or []},
        "comments": {"nodes": comments or []},
        "commits": {
            "totalCount": commit_count,
            "nodes": [{"commit": {"committedDate": pushed_at, "pushedDate": pushed_at}}] if pushed_at else [],
        },
        "timelineItems": {"nodes": timeline or []},
    }
    if created_at:
        payload["createdAt"] = created_at
    if ready_for_review_at:
        payload["readyForReview"] = {"nodes": [{"createdAt": ready_for_review_at}]}
    if pushes:
        payload["pushes"] = {"nodes": pushes}
    return payload


# Real conversation of kubevirt/enhancements#404 (VEP 403 proposal): a
# standing CHANGES_REQUESTED from 2026-08-03 that latestReviews hid behind
# the same reviewer's later COMMENTED reviews, with a 2026-11-20 push after
# the change request (waiting on that reviewer's re-review).
PAYLOAD_404 = _payload(
    author="kmatsuo3225",
    labels=["size/L", "sig/compute", "dco-signoff: yes"],
    pushed_at="2026-11-20T11:57:12Z",
    commit_count=30,
    reviews=[
        _review("0xFelix", "COMMENTED", "2026-08-03T13:17:03Z"),
        _review("EdDev", "CHANGES_REQUESTED", "2026-08-03T17:18:58Z"),
        _review("kmatsuo3225", "COMMENTED", "2026-08-21T06:46:11Z"),
        _review("kmatsuo3225", "COMMENTED", "2026-08-28T11:38:01Z"),
        _review("EdDev", "COMMENTED", "2026-10-15T13:35:21Z"),
        _review("kmatsuo3225", "COMMENTED", "2026-10-30T07:56:30Z"),
        _review("iholder101", "COMMENTED", "2026-11-19T11:00:05Z"),
        _review("kmatsuo3225", "COMMENTED", "2026-11-20T12:01:18Z"),
    ],
    comments=[
        _comment("0xFelix", "2026-08-27T11:33:14Z",
                 "WDYT about making this an additional command in virtctl, that runs the inject nmi?"),
        _comment("kmatsuo3225", "2026-08-28T11:50:16Z", "> WDYT about making this an additional command"),
        _comment("0xFelix", "2026-08-31T14:12:43Z",
                 "I'm proposing to make this a virtctl only command. Why does it not suffice?"),
        _comment("kmatsuo3225", "2026-09-30T22:08:41Z",
                 "> I'm proposing to make this a virtctl only command."),
    ],
    timeline=[
        _labeled("dco-signoff: no", "kubevirt-prow[bot]", "2026-07-21T02:43:06Z"),
        _labeled("sig/compute", "kubevirt-prow[bot]", "2026-07-21T02:43:07Z"),
        _labeled("dco-signoff: yes", "kubevirt-prow[bot]", "2026-07-31T05:36:37Z"),
    ],
)


# Real conversation of kubevirt/enhancements#114 (VEP 16 proposal): a change
# request from 2026-08-31, a push after it, lgtm plus approved labels, and a
# hold placed by a maintainer (not the author) alongside his /approve.
PAYLOAD_114 = _payload(
    author="Barakmor1",
    labels=["do-not-merge/hold", "lgtm", "sig/compute", "approved", "size/S", "dco-signoff: yes"],
    pushed_at="2026-11-05T07:48:42Z",
    commit_count=25,
    reviews=[
        _review("iholder101", "COMMENTED", "2025-11-19T13:29:04Z"),
        _review("Barakmor1", "COMMENTED", "2026-06-28T13:18:40Z"),
        _review("Barakmor1", "COMMENTED", "2026-06-28T13:20:53Z"),
        _review("EdDev", "CHANGES_REQUESTED", "2026-08-31T15:33:58Z"),
        _review("Barakmor1", "COMMENTED", "2026-09-29T06:27:20Z"),
        _review("Barakmor1", "COMMENTED", "2026-11-05T06:21:04Z"),
    ],
    comments=[
        _comment("Barakmor1", "2026-02-17T14:15:54Z", "/remove-lifecycle stale"),
        _comment("vladikr", "2026-06-26T11:04:25Z", "/remove-lifecycle stale"),
        _comment("vladikr", "2026-06-26T11:04:43Z", "@Barakmor1 how/when can we go forward with this?"),
        _comment("Barakmor1", "2026-06-28T13:21:34Z", "> @Barakmor1 how/when can we go forward with this?"),
        _comment("EdDev", "2026-08-03T17:22:40Z",
                 "@Barakmor1 , this change is missing proper description and links to a tracking issue."),
        _comment("Barakmor1", "2026-11-05T09:05:05Z",
                 "Hi @vladikr , I updated the GA requirements for ImageVolume and set v1.11 as the target."),
        _comment("dasionov", "2026-11-24T11:25:08Z", "/lgtm"),
        _comment("vladikr", "2026-11-30T21:39:46Z",
                 "Hey @Barakmor1 ! LGTM on the content. From my side GA target of v1.11 makes sense."),
        _comment("vladikr", "2026-11-30T21:50:45Z",
                 "/approve\n/hold\n\nFeel free to unhold once we have a doc criteria and a post ga issue."),
        _comment("kubevirt-prow[bot]", "2026-11-30T21:50:52Z", "[APPROVALNOTIFIER] This PR is **APPROVED**"),
    ],
    timeline=[
        _labeled("lifecycle/stale", "kubevirt-bot", "2026-02-17T14:13:02Z"),
        _labeled("needs-rebase", "kubevirt-prow[bot]", "2026-08-07T15:54:35Z"),
        _labeled("lgtm", "kubevirt-prow[bot]", "2026-11-24T11:25:15Z"),
        _labeled("do-not-merge/hold", "kubevirt-prow[bot]", "2026-11-30T21:50:48Z"),
        _labeled("approved", "kubevirt-prow[bot]", "2026-11-30T21:50:52Z"),
    ],
)


# Real conversation of kubevirt/enhancements#472 (VEP 471 proposal): a draft
# with the work-in-progress label, no reviews, last push a month old.
PAYLOAD_472 = _payload(
    author="lyarwood",
    is_draft=True,
    labels=["size/L", "dco-signoff: yes", "do-not-merge/work-in-progress"],
    pushed_at="2026-11-03T14:31:51Z",
    commit_count=9,
    reviews=[],
    comments=[],
    timeline=[
        _labeled("do-not-merge/work-in-progress", "kubevirt-prow[bot]", "2026-09-18T14:50:25Z"),
        _labeled("dco-signoff: yes", "kubevirt-prow[bot]", "2026-09-18T15:13:51Z"),
    ],
)


# Real conversation of kubevirt/enhancements#494 (VEP 492 proposal): the
# author placed the hold with a /hold inside an inline review comment (3s
# before the bot applied the label), and the thread carries bare /cc
# commands that must not count as human activity.
PAYLOAD_494 = _payload(
    author="jean-edouard",
    labels=["do-not-merge/hold", "size/L", "sig/compute", "dco-signoff: yes"],
    pushed_at="2026-11-19T16:47:04Z",
    commit_count=20,
    reviews=[
        _review("alancaldelas", "COMMENTED", "2026-10-19T21:05:51Z"),
        _review("jean-edouard", "COMMENTED", "2026-10-19T21:15:50Z"),
        _review("alancaldelas", "COMMENTED", "2026-10-19T21:37:24Z"),
        _review("vladikr", "COMMENTED", "2026-10-19T23:21:48Z"),
        _review("jean-edouard", "COMMENTED", "2026-11-02T16:06:36Z"),
        _review("xpivarc", "COMMENTED", "2026-11-25T19:38:30Z"),
    ],
    comments=[
        _comment("fanzhangio", "2026-10-19T15:11:22Z", "/cc @fanzhangio  @alancaldelas"),
        _comment("alancaldelas", "2026-10-19T20:54:30Z",
                 "Thanks for writing this up! Getting rid of on-disk discovery seems like the right call."),
        _comment("vladikr", "2026-10-19T22:56:28Z", "/cc @xpivarc fyi"),
        _comment("xpivarc", "2026-10-20T19:14:06Z",
                 "/cc I would like to review this but will have capacity only first week of Dec"),
        _comment("jean-edouard", "2026-11-02T16:40:07Z",
                 "@alancaldelas thanks so much for the new review. I think you're right on the discovery part."),
        _comment("jean-edouard", "2026-11-09T18:41:11Z", "> @alancaldelas thanks so much for the new review."),
    ],
    timeline=[
        _labeled("sig/compute", "kubevirt-prow[bot]", "2026-10-09T13:19:54Z"),
        _labeled("do-not-merge/hold", "kubevirt-prow[bot]", "2026-10-19T21:15:53Z"),
    ],
)


# Real conversation of kubevirt/enhancements#432 (VEP 300 proposal): a
# maintainer's hold plus a failing DCO on the latest push, with the approved
# label already present (the author-side DCO blocker must win the turn).
PAYLOAD_432 = _payload(
    author="johnahull",
    labels=["do-not-merge/hold", "size/XXL", "dco-signoff: no", "sig/compute", "approved"],
    pushed_at="2026-11-19T15:31:12Z",
    commit_count=40,
    reviews=[
        _review("alaypatel07", "COMMENTED", "2026-08-25T15:54:06Z"),
        _review("johnahull", "COMMENTED", "2026-08-25T19:29:56Z"),
        _review("EdDev", "APPROVED", "2026-09-09T10:42:53Z"),
        _review("vladikr", "COMMENTED", "2026-09-09T12:52:18Z"),
        _review("johnahull", "COMMENTED", "2026-09-09T18:27:37Z"),
        _review("iholder101", "COMMENTED", "2026-11-19T11:42:40Z"),
        _review("johnahull", "COMMENTED", "2026-11-19T15:31:26Z"),
    ],
    comments=[
        _comment("johnahull", "2026-08-27T17:02:22Z",
                 "Update for reviewers: two commits landed since the review ping."),
        _comment("vladikr", "2026-09-09T15:36:32Z",
                 "I'll approve this in principle.\nthere are some changes requested; let's address them"
                 " before it goes in.\n/approve\n/hold"),
        _comment("kubevirt-bot", "2026-10-26T14:49:52Z",
                 "There has been no activity on this PR for 45 days."),
        _comment("johnahull", "2026-10-26T18:32:09Z", "/remove-lifecycle stale"),
        _comment("vladikr", "2026-11-27T17:04:32Z",
                 "> Thanks for your pull request. Before we can look at it, you'll need to sign off."),
    ],
    timeline=[
        _labeled("dco-signoff: no", "kubevirt-prow[bot]", "2026-08-21T19:30:16Z"),
        _labeled("dco-signoff: yes", "kubevirt-prow[bot]", "2026-08-21T19:33:18Z"),
        _labeled("lgtm", "kubevirt-prow[bot]", "2026-09-09T10:42:57Z"),
        _labeled("do-not-merge/hold", "kubevirt-prow[bot]", "2026-09-09T15:36:35Z"),
        _labeled("approved", "kubevirt-prow[bot]", "2026-09-09T15:36:40Z"),
        _labeled("dco-signoff: no", "kubevirt-prow[bot]", "2026-11-19T15:31:21Z"),
    ],
)


# Real conversation of kubevirt/enhancements#431: lgtm without approve. The
# reviewer's CHANGES_REQUESTED was corrected to APPROVED 19 seconds later,
# so no change request stands and only the approve is missing.
PAYLOAD_431 = _payload(
    author="EdDev",
    labels=["lgtm", "size/L", "dco-signoff: yes"],
    pushed_at="2026-11-23T07:02:52Z",
    commit_count=60,
    reviews=[
        _review("EdDev", "COMMENTED", "2026-11-23T07:05:47Z"),
        _review("dankenigsberg", "CHANGES_REQUESTED", "2026-11-23T07:41:45Z"),
        _review("dankenigsberg", "APPROVED", "2026-11-23T07:42:04Z"),
        _review("0xFelix", "COMMENTED", "2026-11-27T13:35:15Z"),
        _review("EdDev", "COMMENTED", "2026-11-30T10:21:20Z"),
        _review("0xFelix", "COMMENTED", "2026-11-30T13:43:43Z"),
    ],
    comments=[
        _comment("EdDev", "2026-11-11T14:41:06Z", "[change](https://github.com/kubevirt/enhancements/compare/9f"),
        _comment("EdDev", "2026-11-19T12:39:59Z", "[change](https://github.com/kubevirt/enhancements/compare/4f"),
        _comment("EdDev", "2026-11-23T07:07:38Z", "[change](https://github.com/kubevirt/enhancements/compare/75"),
    ],
    timeline=[
        _labeled("lgtm", "kubevirt-prow[bot]", "2026-11-23T07:42:07Z"),
    ],
)


# Real conversations of four open proposal PRs carrying lifecycle/stale. The
# stale label is the bot's consequence of silence - on all four the turn
# belongs to the approver or the reviewers, not the author, so the label
# must stay a blocking/dormancy fact without flipping the turn.
PAYLOAD_486 = _payload(
    author="Aseeef",
    labels=["lgtm", "lifecycle/stale", "sig/compute", "size/XS", "dco-signoff: yes"],
    pushed_at="2026-10-01T17:18:35Z",
    reviews=[
        _review("dasionov", "APPROVED", "2026-11-24T10:37:14Z"),
    ],
    timeline=[
        _labeled("lifecycle/stale", "kubevirt-prow[bot]", "2026-11-15T18:01:57Z"),
        _labeled("lgtm", "kubevirt-prow[bot]", "2026-11-24T10:37:20Z"),
    ],
)


PAYLOAD_441 = _payload(
    author="EdDev",
    labels=["lgtm", "size/L", "lifecycle/stale", "needs-approver-review", "dco-signoff: yes"],
    pushed_at="2026-08-26T09:26:21Z",
    reviews=[
        _review("akalenyu", "APPROVED", "2026-08-26T11:15:52Z"),
        _review("lyarwood", "COMMENTED", "2026-08-26T13:19:18Z"),
        _review("dhiller", "APPROVED", "2026-10-15T10:07:52Z"),
    ],
    timeline=[
        _labeled("lgtm", "kubevirt-prow[bot]", "2026-08-26T11:15:56Z"),
        _labeled("lifecycle/stale", "kubevirt-prow[bot]", "2026-11-29T10:11:37Z"),
    ],
)


PAYLOAD_341 = _payload(
    author="lyarwood",
    labels=["lgtm", "size/L", "lifecycle/stale", "needs-approver-review", "dco-signoff: yes"],
    pushed_at="2026-09-01T12:05:53Z",
    reviews=[
        _review("EdDev", "CHANGES_REQUESTED", "2026-08-02T15:10:21Z"),
        _review("lyarwood", "COMMENTED", "2026-08-10T17:52:39Z"),
        _review("EdDev", "COMMENTED", "2026-09-01T10:33:08Z"),
        _review("lyarwood", "COMMENTED", "2026-09-01T12:07:06Z"),
        _review("EdDev", "APPROVED", "2026-09-01T12:52:48Z"),
    ],
    timeline=[
        _labeled("lgtm", "kubevirt-prow[bot]", "2026-09-01T12:52:51Z"),
        _labeled("lifecycle/stale", "kubevirt-prow[bot]", "2026-11-30T08:11:39Z"),
    ],
)


PAYLOAD_412 = _payload(
    author="dbhatnagar-px",
    labels=["sig/network", "size/XL", "sig/scale", "lifecycle/stale",
            "sig/compute", "sig/storage", "dco-signoff: yes"],
    pushed_at="2026-07-31T17:02:44Z",
    reviews=[],
    timeline=[
        _labeled("lifecycle/stale", "kubevirt-prow[bot]", "2026-11-30T06:11:37Z"),
    ],
)


# Real conversation of kubevirt/enhancements#478: the approve label with no
# lgtm (Prow needs both to merge). The approve arrived after the last push.
PAYLOAD_478 = _payload(
    author="EdDev",
    labels=["approved", "size/XS", "dco-signoff: yes"],
    pushed_at="2026-09-22T20:43:09Z",
    reviews=[],
    timeline=[
        _labeled("approved", "kubevirt-prow[bot]", "2026-11-22T15:34:26Z"),
    ],
)


# Real conversation of kubevirt/kubevirt#19961: a maintainer's /hold command
# (with prose) on someone else's PR - an external hold, so the turn stays
# with the approver the lgtm label is waiting on.
PAYLOAD_19961 = _payload(
    author="dsanatar",
    labels=["release-note", "size/XS", "do-not-merge/hold", "lgtm", "dco-signoff: yes"],
    pushed_at="2026-11-18T15:48:51Z",
    reviews=[
        _review("awels", "APPROVED", "2026-11-20T17:57:47Z"),
    ],
    comments=[
        _comment("iholder101", "2026-11-29T07:42:10Z",
                 "/hold\n\nAre the beta graduation criteria in VEP 342 met?\n"
                 "We have a lot of time until v1.11 code freeze."),
    ],
    timeline=[
        _labeled("lgtm", "kubevirt-prow[bot]", "2026-11-20T17:57:52Z"),
        _labeled("do-not-merge/hold", "kubevirt-prow[bot]", "2026-11-29T07:42:12Z"),
    ],
)


# Real conversation of kubevirt/kubevirt#19892: the lifecycle bot applied
# do-not-merge/hold as a policy hold, seconds after the author's unrelated
# /test command. An unrelated slash command near the label event must not
# credit the hold to the author.
PAYLOAD_19892 = _payload(
    author="akalenyu",
    labels=["size/M", "area/launcher", "release-note", "do-not-merge/hold",
            "dco-signoff: yes", "sig/compute"],
    pushed_at="2026-11-12T20:46:05Z",
    reviews=[],
    comments=[
        _comment("akalenyu", "2026-11-29T10:56:14Z", "/test all"),
        _comment("kubevirt-commenter-bot", "2026-11-29T10:56:17Z",
                 "/hold\n\nDear @akalenyu, this pull request exceeds the size threshold."),
    ],
    timeline=[
        _labeled("do-not-merge/hold", "kubevirt-prow[bot]", "2026-11-29T10:56:19Z"),
    ],
)


# Real conversation of kubevirt/kubevirt#19256: open since late September, a
# draft until the ready-for-review event on 2026-11-17, and no human other
# than the author has ever reviewed or commented (the state's reviewers are
# bots). The last commit is a post-ready push - the awaiting-review turn must
# count from the ready-for-review time, not from that push.
PAYLOAD_19256 = _payload(
    author="Aseeef",
    labels=["area/launcher", "dco-signoff: yes", "release-note", "sig/compute", "size/L"],
    pushed_at="2026-11-24T22:11:51Z",
    commit_count=4,
    created_at="2026-09-29T15:39:19Z",
    ready_for_review_at="2026-11-17T21:58:23Z",
)


# Real conversation of kubevirt/enhancements#390 (VEP 389 proposal): three
# humans engaged with comment-style reviews (no verdict review was ever
# submitted), the last engagement is lyarwood's 2026-08-26 review, and the
# author force-pushed his answer ("PTAL") on 2026-09-01, then rebased on
# 2026-11-12. The reviewers' turn started at the PTAL push - the rebase
# re-asks nothing - so the wait is ~90 days, not the 18 since the rebase.
PAYLOAD_390 = _payload(
    author="fossedihelm",
    labels=["dco-signoff: yes", "sig/compute", "size/XL"],
    pushed_at="2026-11-12T12:54:10Z",
    commit_count=1,
    created_at="2026-07-14T13:31:12Z",
    reviews=[
        _review("iholder101", "COMMENTED", "2026-07-15T11:08:02Z",
                "Thanks @fossedihelm!"),
        _review("lyarwood", "COMMENTED", "2026-07-23T14:06:11Z",
                "Thanks @fossedihelm, this is a well-structured VEP and the incremental "
                "adoption plan is clear."),
        _review("alaypatel07", "COMMENTED", "2026-08-19T14:41:15Z",
                 "This is amazing to see, thanks for the VEP, added some comments inline, PTAL"),
        _review("lyarwood", "COMMENTED", "2026-08-26T16:04:33Z"),
    ],
    comments=[
        _comment("fossedihelm", "2026-07-16T09:52:40Z",
                 "Thank you @iholder101 comments addressed."),
        _comment("fossedihelm", "2026-09-01T13:49:20Z",
                 "@alaypatel07 @lyarwood Thanks for the review. Addressed your comments. PTAL"),
        _comment("fossedihelm", "2026-09-01T14:00:54Z",
                 "I will not have the bandwidth to do all the things listed in the alpha "
                 "graduation. Deferring this to 1.11"),
    ],
    pushes=[
        _push_event("2026-07-16T09:52:20Z"),
        _push_event("2026-07-24T08:07:49Z"),
        _push_event("2026-09-01T13:48:44Z"),
        _push_event("2026-11-12T12:54:10Z", force=False),
        _push_event("2026-11-12T12:54:20Z"),
    ],
)


class TestStandingChangeRequest:
    def test_standing_cr_survives_later_commented_reviews(self):
        """The #404 bug: the reviewer's later COMMENTED reviews must not hide
        his standing CHANGES_REQUESTED."""
        signals = derive_pr_conversation_signals(PAYLOAD_404, NOW)

        assert signals["changes_requested_count"] == 1
        assert [r["author"] for r in signals["reviews"]] == ["EdDev"]
        assert signals["reviews"][0]["state"] == "CHANGES_REQUESTED"
        # A push landed after the change request: it is addressed (the author
        # reacted) but still stands until that reviewer approves or it is
        # dismissed - so the re-review is what everyone is waiting on.
        assert signals["changes_requested_unaddressed"] is False
        assert signals["unaddressed_by"] == []

    def test_dismissed_change_request_does_not_stand(self):
        payload = _payload(
            reviews=[
                _review("alice", "CHANGES_REQUESTED", _iso(NOW - timedelta(days=5))),
                _review("alice", "DISMISSED", _iso(NOW - timedelta(days=3))),
            ],
            pushed_at=_iso(NOW - timedelta(days=10)),
        )

        signals = derive_pr_conversation_signals(payload, NOW)

        assert signals["changes_requested_count"] == 0
        assert signals["changes_requested_unaddressed"] is False
        assert signals["waiting_on"] == "reviewers"

    def test_later_approval_by_same_reviewer_clears_the_request(self):
        payload = _payload(
            reviews=[
                _review("alice", "CHANGES_REQUESTED", _iso(NOW - timedelta(days=5))),
                _review("alice", "APPROVED", _iso(NOW - timedelta(days=1))),
            ],
        )

        signals = derive_pr_conversation_signals(payload, NOW)

        assert signals["changes_requested_count"] == 0
        assert signals["approved_count"] == 1

    def test_unaddressed_change_request_is_authors_turn(self):
        cr_at = _iso(NOW - timedelta(days=9))
        payload = _payload(
            reviews=[_review("alice", "CHANGES_REQUESTED", cr_at)],
            pushed_at=_iso(NOW - timedelta(days=10)),
        )

        signals = derive_pr_conversation_signals(payload, NOW)

        assert signals["changes_requested_unaddressed"] is True
        assert signals["unaddressed_by"] == ["alice"]
        assert signals["waiting_on"] == "author"
        assert signals["waiting_reason"] == "unaddressed change request"
        assert signals["waiting_days"] == 9


class TestWhoseTurn:
    def test_push_after_change_request_waits_on_re_review(self):
        signals = derive_pr_conversation_signals(PAYLOAD_404, NOW)

        assert signals["waiting_on"] == "reviewers"
        assert signals["waiting_reason"] == "re-review after push"
        assert signals["waiting_days"] == _days_since("2026-11-20T11:57:12Z")

    def test_lgtm_and_approved_outrank_a_standing_change_request(self):
        """The #114 shape: a change request followed by a push, but both merge
        labels present. Prow merges on labels, so the stale undismissed
        request no longer represents owed re-review; the maintainer's hold
        stays a blocking fact either way."""
        signals = derive_pr_conversation_signals(PAYLOAD_114, NOW)

        assert signals["waiting_on"] is None
        assert signals["waiting_reason"] == "approved"
        assert signals["waiting_days"] is None
        assert signals["has_lgtm"] is True
        assert signals["has_approved"] is True
        assert "do-not-merge/hold" in signals["blocking_labels"]

    def test_draft_is_authors_turn(self):
        signals = derive_pr_conversation_signals(PAYLOAD_472, NOW)

        assert signals["is_draft"] is True
        assert signals["waiting_on"] == "author"
        assert signals["waiting_reason"] == "draft"
        assert signals["waiting_days"] == _days_since("2026-11-03T14:31:51Z")
        assert signals["blocking_labels"] == ["do-not-merge/work-in-progress"]

    def test_own_hold_is_authors_turn(self):
        """The #494 shape: the author's /hold command sits in an inline review
        comment, so attribution correlates the bot's label event with the
        closest preceding human review."""
        signals = derive_pr_conversation_signals(PAYLOAD_494, NOW)

        assert signals["waiting_on"] == "author"
        assert signals["waiting_reason"] == "own hold"
        assert signals["waiting_days"] == _days_since("2026-10-19T21:15:53Z")

    def test_external_hold_with_failing_dco_is_authors_turn(self):
        """The #432 shape: a maintainer's hold is not the author's turn, but
        the failing DCO on the latest push is."""
        signals = derive_pr_conversation_signals(PAYLOAD_432, NOW)

        assert sorted(signals["blocking_labels"]) == ["dco-signoff: no", "do-not-merge/hold"]
        assert signals["waiting_on"] == "author"
        assert signals["waiting_reason"] == "blocked by dco-signoff: no"
        assert signals["waiting_days"] == _days_since("2026-11-19T15:31:21Z")
        assert signals["has_approved"] is True

    def test_lgtm_without_approve_is_approvers_turn(self):
        signals = derive_pr_conversation_signals(PAYLOAD_431, NOW)

        assert signals["waiting_on"] == "approver"
        assert signals["waiting_reason"] == "lgtm without approve"
        assert signals["waiting_days"] == _days_since("2026-11-23T07:42:07Z")
        assert signals["has_lgtm"] is True
        assert signals["has_approved"] is False
        assert signals["changes_requested_count"] == 0

    def test_approved_pr_with_nothing_pending_has_no_turn(self):
        payload = _payload(
            labels=["approved", "lgtm", "sig/compute"],
            reviews=[_review("alice", "APPROVED", _iso(NOW - timedelta(days=2)))],
            pushed_at=_iso(NOW - timedelta(days=3)),
        )

        signals = derive_pr_conversation_signals(payload, NOW)

        assert signals["waiting_on"] is None
        assert signals["waiting_reason"] == "approved"
        assert signals["waiting_days"] is None

    def test_fresh_pr_without_reviews_waits_on_reviewers(self):
        payload = _payload(pushed_at=_iso(NOW - timedelta(days=4)))

        signals = derive_pr_conversation_signals(payload, NOW)

        assert signals["waiting_on"] == "reviewers"
        assert signals["waiting_reason"] == "awaiting review"
        assert signals["waiting_days"] == 4

    def test_approved_without_lgtm_is_the_reviewers_turn(self):
        """The #478 shape: Prow needs both labels to merge, and a push
        usually dropped the lgtm while the approve persisted."""
        signals = derive_pr_conversation_signals(PAYLOAD_478, NOW)

        assert signals["waiting_on"] == "reviewers"
        assert signals["waiting_reason"] == "lgtm missing"
        assert signals["has_approved"] is True
        assert signals["has_lgtm"] is False
        # The wait began at the later of the approve and the last push.
        assert signals["waiting_days"] == _days_since("2026-11-22T15:34:26Z")

    def test_pending_only_reviewer_is_not_counted(self):
        payload = _payload(
            reviews=[
                _review("alice", "PENDING", _iso(NOW - timedelta(days=2))),
                _review("bob", "APPROVED", _iso(NOW - timedelta(days=1))),
            ],
        )

        signals = derive_pr_conversation_signals(payload, NOW)

        assert signals["review_count"] == 1
        assert signals["reviews"] == [{"author": "bob", "state": "APPROVED",
                                       "submitted_at": _iso(NOW - timedelta(days=1))}]


class TestReviewerTurnStart:
    """When the reviewers' turn starts, for the awaiting-review and
    re-review-after-push waits.

    The author answers a maintainer's engagement (review or comment, bots
    and slash-only commands excluded) with a push, and that first push
    starts the reviewers' turn; a rebase does not restart the clock unless
    a maintainer engaged after the answering push (then the next push
    starts it). A PR no maintainer ever engaged with counts from
    ready-for-review. When the author has not pushed since the engagement,
    the last commit keeps starting the turn."""

    def test_turn_start_follows_the_engagement_rule(self):
        cr_at = _iso(NOW - timedelta(days=40))
        fix_push_at = _iso(NOW - timedelta(days=30))
        rebase_at = _iso(NOW - timedelta(days=2))
        comment_at = _iso(NOW - timedelta(days=5))
        old_commit_at = _iso(NOW - timedelta(days=12))
        stacked_commit_at = _iso(NOW - timedelta(days=8))
        answer_push_at = _iso(NOW - timedelta(days=3))
        cases = [
            ("engaged, PTAL push, later rebase (#390)",
             PAYLOAD_390, "reviewers", "awaiting review",
             _days_since("2026-09-01T13:48:44Z")),
            ("engaged via a change request, one push after it",
             _payload(
                 reviews=[_review("reviewer1", "CHANGES_REQUESTED", cr_at)],
                 pushed_at=rebase_at,
                 pushes=[_push_event(rebase_at, force=False)],
             ),
             "reviewers", "re-review after push", _days_since(rebase_at)),
            ("engaged via a change request, fix push then rebase",
             _payload(
                 reviews=[_review("reviewer1", "CHANGES_REQUESTED", cr_at)],
                 pushed_at=rebase_at,
                 pushes=[_push_event(fix_push_at), _push_event(rebase_at, force=False)],
             ),
             "reviewers", "re-review after push", _days_since(fix_push_at)),
            ("engaged by a comment, no push since",
             _payload(
                 comments=[_comment("maintainer1", comment_at, "What about X?")],
                 pushed_at=old_commit_at,
                 pushes=[_push_event(old_commit_at)],
             ),
             "reviewers", "awaiting review", _days_since(old_commit_at)),
            ("answer commit committed before the engagement, pushed after",
             _payload(
                 comments=[_comment("maintainer1", comment_at, "What about X?")],
                 pushed_at=rebase_at,
                 pushes=[
                     _push_event(answer_push_at, force=False,
                                 committed_at=stacked_commit_at),
                     _push_event(rebase_at),
                 ],
             ),
             "reviewers", "awaiting review", _days_since(answer_push_at)),
            ("never engaged, ready-for-review event (#19256)",
             PAYLOAD_19256, "reviewers", "awaiting review",
             _days_since("2026-11-17T21:58:23Z")),
        ]
        for label, payload, waiting_on, waiting_reason, waiting_days in cases:
            signals = derive_pr_conversation_signals(payload, NOW)
            assert signals["waiting_on"] == waiting_on, label
            assert signals["waiting_reason"] == waiting_reason, label
            assert signals["waiting_days"] == waiting_days, label

    def test_never_engaged_without_ready_event_starts_at_creation(self):
        """The same conversation without the draft period: a PR opened ready
        has no ReadyForReviewEvent, so the creation time starts the turn."""
        payload = _payload(
            author="Aseeef",
            labels=["sig/compute", "size/L"],
            pushed_at="2026-11-24T22:11:51Z",
            created_at="2026-09-29T15:39:19Z",
        )

        signals = derive_pr_conversation_signals(payload, NOW)

        assert signals["waiting_reason"] == "awaiting review"
        assert signals["waiting_days"] == _days_since("2026-09-29T15:39:19Z")

    def test_payload_without_timeline_facts_keeps_last_commit(self):
        """Conversations cached before the createdAt/readyForReview/pushes
        query fields must stay loadable: with no timeline facts the last
        commit still starts the turn."""
        payload = _payload(
            author="Aseeef",
            labels=["sig/compute", "size/L"],
            pushed_at="2026-11-24T22:11:51Z",
        )

        signals = derive_pr_conversation_signals(payload, NOW)

        assert signals["waiting_reason"] == "awaiting review"
        assert signals["waiting_days"] == _days_since("2026-11-24T22:11:51Z")


class TestLifecycleIsNotAuthorsTurn:
    """The stale label is the bot's consequence of silence. On the real
    stale-labeled proposal PRs the turn belongs to the approver or the
    reviewers, so lifecycle/* stays a blocking/dormancy fact but never flips
    the turn to the author."""

    def test_stale_with_lgtm_waits_on_the_approver(self):
        signals = derive_pr_conversation_signals(PAYLOAD_486, NOW)

        assert signals["blocking_labels"] == ["lifecycle/stale"]
        assert signals["waiting_on"] == "approver"
        assert signals["waiting_reason"] == "lgtm without approve"
        assert signals["waiting_days"] == _days_since("2026-11-24T10:37:20Z")

    def test_stale_with_needs_approver_review_waits_on_the_approver(self):
        signals = derive_pr_conversation_signals(PAYLOAD_441, NOW)

        assert signals["blocking_labels"] == ["lifecycle/stale"]
        assert signals["waiting_on"] == "approver"
        assert signals["waiting_days"] == _days_since("2026-08-26T11:15:56Z")

    def test_stale_after_a_resolved_change_request_waits_on_the_approver(self):
        signals = derive_pr_conversation_signals(PAYLOAD_341, NOW)

        assert signals["changes_requested_count"] == 0
        assert signals["blocking_labels"] == ["lifecycle/stale"]
        assert signals["waiting_on"] == "approver"
        assert signals["waiting_days"] == _days_since("2026-09-01T12:52:51Z")

    def test_stale_with_no_reviews_waits_on_the_reviewers(self):
        signals = derive_pr_conversation_signals(PAYLOAD_412, NOW)

        assert signals["blocking_labels"] == ["lifecycle/stale"]
        assert signals["waiting_on"] == "reviewers"
        assert signals["waiting_reason"] == "awaiting review"
        assert signals["waiting_days"] == _days_since("2026-07-31T17:02:44Z")


class TestHoldCommandAttribution:
    def test_hold_command_with_prose_by_someone_else_is_external(self):
        """The #19961 shape: the /hold command sits in a comment with prose,
        placed by a maintainer - not the author's turn."""
        signals = derive_pr_conversation_signals(PAYLOAD_19961, NOW)

        assert signals["blocking_labels"] == ["do-not-merge/hold"]
        assert signals["waiting_on"] == "approver"
        assert signals["waiting_reason"] == "lgtm without approve"
        assert signals["waiting_days"] == _days_since("2026-11-20T17:57:52Z")

    def test_bare_hold_command_by_the_author_is_own_hold(self):
        """The same command form as #19961, but a bare single-line /hold
        issued by the author: slash-only comments must still attribute."""
        payload = _payload(
            author="dsanatar",
            labels=["do-not-merge/hold", "lgtm", "dco-signoff: yes"],
            pushed_at="2026-11-18T15:48:51Z",
            reviews=[_review("awels", "APPROVED", "2026-11-20T17:57:47Z")],
            comments=[
                _comment("dsanatar", "2026-11-29T07:42:10Z", "/hold"),
            ],
            timeline=[
                _labeled("lgtm", "kubevirt-prow[bot]", "2026-11-20T17:57:52Z"),
                _labeled("do-not-merge/hold", "kubevirt-prow[bot]", "2026-11-29T07:42:12Z"),
            ],
        )

        signals = derive_pr_conversation_signals(payload, NOW)

        assert signals["waiting_on"] == "author"
        assert signals["waiting_reason"] == "own hold"
        assert signals["waiting_days"] == _days_since("2026-11-29T07:42:12Z")
        # The bare command is not discussion.
        assert signals["recent_comments"] == []

    def test_unrelated_slash_command_near_a_policy_hold_is_not_credited(self):
        """The #19892 shape: the lifecycle bot's policy hold lands seconds
        after the author's /test - the unrelated command must not make it an
        own hold."""
        signals = derive_pr_conversation_signals(PAYLOAD_19892, NOW)

        assert signals["blocking_labels"] == ["do-not-merge/hold"]
        assert signals["waiting_on"] == "reviewers"
        assert signals["waiting_reason"] == "awaiting review"
        assert signals["waiting_days"] == _days_since("2026-11-12T20:46:05Z")

    def test_hold_clear_command_does_not_place_a_hold(self):
        payload = _payload(
            author="author1",
            labels=["do-not-merge/hold", "sig/compute"],
            pushed_at=_iso(NOW - timedelta(days=3)),
            comments=[
                _comment("author1", _iso(NOW - timedelta(days=2)), "/hold clear"),
            ],
            timeline=[
                _labeled("do-not-merge/hold", "kubevirt-prow[bot]", _iso(NOW - timedelta(days=1))),
            ],
        )

        signals = derive_pr_conversation_signals(payload, NOW)

        assert signals["waiting_on"] == "reviewers"
        assert signals["waiting_reason"] == "awaiting review"


class TestHumanActivity:
    def test_slash_only_comments_are_not_human_activity(self):
        """The #494 shape: bare /cc commands must not reset dormancy."""
        signals = derive_pr_conversation_signals(PAYLOAD_494, NOW)

        # The freshest human event is the 2026-11-25 review, not any comment
        # after it - the /cc commands from October never counted.
        assert signals["days_since_last_human_activity"] == _days_since("2026-11-25T19:38:30Z")
        recent = signals["recent_comments"]
        assert [c["author"] for c in recent] == ["alancaldelas", "jean-edouard", "jean-edouard"]
        assert all("/cc" not in c["body"] for c in recent)

    def test_slash_command_with_prose_is_discussion(self):
        """The #114 shape: '/approve /hold' plus a sentence is a human comment."""
        signals = derive_pr_conversation_signals(PAYLOAD_114, NOW)

        bodies = [c["body"] for c in signals["recent_comments"]]
        assert any("Feel free to unhold" in b for b in bodies)
        assert all(b != "/lgtm" for b in bodies)
        assert signals["days_since_last_human_activity"] == _days_since("2026-11-30T21:50:45Z")

    def test_slash_only_review_body_is_not_human_activity(self):
        payload = _payload(
            reviews=[
                _review("alice", "COMMENTED", _iso(NOW - timedelta(days=30)), body="/lgtm"),
                _review("bob", "APPROVED", _iso(NOW - timedelta(days=29))),
            ],
            comments=[_comment("carol", _iso(NOW - timedelta(days=3)), "Looking at this again today.")],
        )

        signals = derive_pr_conversation_signals(payload, NOW)

        assert signals["days_since_last_human_activity"] == 3

    def test_author_activity_measures_the_authors_own_actions(self):
        signals = derive_pr_conversation_signals(PAYLOAD_404, NOW)

        # Author pushed 2026-11-20 and commented the same day.
        assert signals["days_since_author_activity"] == _days_since("2026-11-20T12:01:18Z")
        assert signals["commit_count"] == 30

    def test_suffixless_app_login_is_not_human_activity(self):
        """GraphQL reports the code-review app's login without the [bot] suffix
        the generic bot check relies on; its auto-generated comments must not
        count as discussion."""
        payload = _payload(
            comments=[
                _comment("human1", _iso(NOW - timedelta(days=10)), "I looked at this again."),
                _comment("coderabbitai", _iso(NOW - timedelta(days=1)),
                         "<!-- coderabbit-ai-generated:v1 --> Summary of the changes"),
            ],
        )

        signals = derive_pr_conversation_signals(payload, NOW)

        assert signals["days_since_last_human_activity"] == 10
        assert [c["author"] for c in signals["recent_comments"]] == ["human1"]


class TestBlockingLabels:
    def _blocking(self, label: str) -> bool:
        signals = derive_pr_conversation_signals(
            _payload(labels=[label], pushed_at=_iso(NOW - timedelta(days=6))), NOW)
        return label in signals["blocking_labels"]

    def test_blockers_cover_holds_dco_rebase_and_lifecycle(self):
        assert self._blocking("do-not-merge/hold")
        assert self._blocking("do-not-merge/work-in-progress")
        assert self._blocking("needs-rebase")
        assert self._blocking("dco-signoff: no")
        assert self._blocking("lifecycle/rotten")
        assert self._blocking("lifecycle/stale")
        assert not self._blocking("lgtm")
        assert not self._blocking("approved")
        assert not self._blocking("sig/compute")
        assert not self._blocking("size/L")

    def test_work_in_progress_label_alone_is_authors_turn(self):
        payload = _payload(
            labels=["do-not-merge/work-in-progress", "sig/compute"],
            pushed_at=_iso(NOW - timedelta(days=6)),
        )

        signals = derive_pr_conversation_signals(payload, NOW)

        assert signals["waiting_on"] == "author"
        assert signals["waiting_reason"] == "work in progress"


class TestBackwardCompatibleShapes:
    def test_empty_payload_yields_safe_defaults(self):
        signals = derive_pr_conversation_signals({}, NOW)

        assert signals["waiting_on"] is None
        assert signals["waiting_days"] is None
        assert signals["waiting_reason"] is None
        assert signals["is_draft"] is False
        assert signals["labels"] == []
        assert signals["blocking_labels"] == []
        assert signals["has_lgtm"] is False
        assert signals["has_approved"] is False
        assert signals["commit_count"] is None
        assert signals["recent_comments"] == []
        assert signals["days_since_author_activity"] is None

    def test_none_payload_yields_safe_defaults(self):
        signals = derive_pr_conversation_signals(None, NOW)

        assert signals["waiting_on"] is None
        assert signals["reviews"] == []

    def test_missing_nested_nodes_do_not_raise(self):
        payload = {
            "reviews": {},
            "commits": None,
            "comments": {"nodes": None},
            "timelineItems": {"nodes": [{"__typename": "IssueComment"}]},
            "labels": None,
            "author": None,
        }

        signals = derive_pr_conversation_signals(payload, NOW)

        assert signals["reviews"] == []
        assert signals["labels"] == []
        assert signals["last_commit_pushed_at"] is None


class TestActivityAggregation:
    """check_activity must surface the PR conversation's human comments (with
    bodies, slash-only excluded) as the VEP's recent_comments."""

    def _vep(self, conversation: dict):
        from state import VEPActivity, VEPCompliance, VEPInfo, VEPMilestone

        pr = PRInfo(
            number=4242,
            title="PR 4242",
            url="https://github.com/kubevirt/enhancements/pull/4242",
            state="open",
            created_at=NOW - timedelta(days=40),
            updated_at=NOW - timedelta(days=2),
            author="author1",
            conversation=conversation,
        )
        return VEPInfo(
            tracking_issue_id=10,
            name="vep-0010",
            title="VEP 10 title",
            owner="owner1",
            owning_sig="compute",
            status="Tracked",
            last_updated=NOW,
            created_at=NOW - timedelta(days=400),
            current_milestone=VEPMilestone(
                version="v1.11", status="Tracked", promotion_phase="Net New",
                exception_phase="None", target_stage="Alpha", all_code_prs_merged=False,
            ),
            compliance=VEPCompliance(tracker_closed=False, prs_linked=True, labels_valid=True),
            activity=VEPActivity(last_activity=NOW, days_since_update=2),
            tracking_issue=None,
            enhancement_prs=[pr],
            implementation_prs=[],
            analysis={},
        )

    def test_recent_comments_carry_bodies_and_skip_slash_only(self):
        from nodes.check_activity import _aggregate_vep_activity

        conversation = derive_pr_conversation_signals(PAYLOAD_494, NOW)
        activity = _aggregate_vep_activity(self._vep(conversation), NOW)

        assert [c["pr_number"] for c in activity["recent_comments"]] == [4242] * 3
        bodies = " ".join(c["body"] for c in activity["recent_comments"])
        assert "Getting rid of on-disk discovery" in bodies
        assert "/cc" not in bodies
        assert all(c["author"] for c in activity["recent_comments"])

    def test_recent_comments_cap_per_pr(self):
        from nodes.check_activity import _aggregate_vep_activity

        # Six human comments on one PR: the derivation keeps the newest five.
        comments = [
            _comment(f"someone{n}", _iso(NOW - timedelta(days=40 - n)), f"Comment number {n}")
            for n in range(6)
        ]
        conversation = derive_pr_conversation_signals(_payload(comments=comments), NOW)
        activity = _aggregate_vep_activity(self._vep(conversation), NOW)

        assert len(activity["recent_comments"]) == 5
        assert activity["recent_comments"][-1]["body"] == "Comment number 5"

    def test_recent_comments_cap_per_vep(self):
        from nodes.check_activity import _aggregate_vep_activity
        from state import VEPActivity, VEPCompliance, VEPInfo, VEPMilestone

        def _pr(number, base_days):
            comments = [
                _comment(f"someone{number}-{n}", _iso(NOW - timedelta(days=base_days - n)),
                         f"PR {number} comment {n}")
                for n in range(5)
            ]
            return PRInfo(
                number=number,
                title=f"PR #{number}",
                url=f"https://github.com/kubevirt/enhancements/pull/{number}",
                state="open",
                created_at=NOW - timedelta(days=40),
                updated_at=NOW - timedelta(days=2),
                author="author1",
                conversation=derive_pr_conversation_signals(
                    _payload(comments=comments), NOW),
            )

        vep = VEPInfo(
            tracking_issue_id=10,
            name="vep-0010",
            title="VEP 10 title",
            owner="owner1",
            owning_sig="compute",
            status="Tracked",
            last_updated=NOW,
            created_at=NOW - timedelta(days=400),
            current_milestone=VEPMilestone(
                version="v1.11", status="Tracked", promotion_phase="Net New",
                exception_phase="None", target_stage="Alpha", all_code_prs_merged=False,
            ),
            compliance=VEPCompliance(tracker_closed=False, prs_linked=True, labels_valid=True),
            activity=VEPActivity(last_activity=NOW, days_since_update=2),
            tracking_issue=None,
            enhancement_prs=[_pr(4242, 30), _pr(4243, 25)],
            implementation_prs=[],
            analysis={},
        )

        activity = _aggregate_vep_activity(vep, NOW)

        # Ten comments across two PRs: the VEP-level view keeps the newest eight.
        assert len(activity["recent_comments"]) == 8
        assert activity["recent_comments"][0]["body"] == "PR 4242 comment 2"
        assert activity["recent_comments"][-1]["body"] == "PR 4243 comment 4"


class TestProposalPrStateOnVepInfo:
    """Proposal PRs must carry labels and the draft flag so the design-phase
    analysis can see blockers on them (the historical gap: drafts and holds on
    proposal PRs were invisible)."""

    def test_enhancement_prs_carry_labels_and_draft(self, monkeypatch):
        import nodes.fetch_veps as fetch_veps_module

        conversation = derive_pr_conversation_signals(PAYLOAD_472, NOW)
        context = {
            "current_release": "v1.11",
            "board_veps": {10: {
                "title": "VEP 10: Foo", "state": "open", "body": "", "impl_prs": [],
                "fields": {"Status": "Tracked"}, "assignees": [], "labels": [],
            }},
            "issues_index": [{
                "number": 10, "title": "VEP 10: Foo", "state": "open", "body": "",
                "labels": [], "assignee": None, "author": {"login": "someone"},
                "created_at": _iso(NOW - timedelta(days=90)),
                "updated_at": _iso(NOW - timedelta(days=2)),
            }],
            "vep_files_index": [],
            "enhancements_prs": [{
                "number": 4242, "title": "VEP 10: Foo", "state": "open", "merged": False,
                "merged_at": None, "body": "VEP 10 proposal", "url": "",
                "html_url": "https://github.com/kubevirt/enhancements/pull/4242",
                "created_at": _iso(NOW - timedelta(days=40)),
                "updated_at": _iso(NOW - timedelta(days=2)),
                "vep_issue_number": 10, "review_count": None,
                "labels": ["do-not-merge/work-in-progress", "sig/compute"],
                "is_draft": True,
                "conversation": conversation,
            }],
            "prs_index": [],
            "vep_to_pr_mappings": {},
        }
        monkeypatch.setattr(
            fetch_veps_module, "create_indexed_context",
            lambda cache_max_age_minutes=60: context,
        )

        veps = fetch_veps_module.fetch_veps_node({})["veps"]

        proposal = veps[0].enhancement_prs[0]
        assert proposal.is_draft is True
        assert proposal.labels == ["do-not-merge/work-in-progress", "sig/compute"]
        assert proposal.conversation["waiting_on"] == "author"

    def test_impl_prs_carry_draft_flag(self, monkeypatch):
        import nodes.fetch_veps as fetch_veps_module

        context = {
            "current_release": "v1.11",
            "board_veps": {10: {
                "title": "VEP 10: Foo", "state": "open", "body": "",
                "impl_prs": [{"number": 4243,
                              "url": "https://github.com/kubevirt/kubevirt/pull/4243"}],
                "fields": {"Status": "Tracked"}, "assignees": [], "labels": [],
            }},
            "issues_index": [{
                "number": 10, "title": "VEP 10: Foo", "state": "open", "body": "",
                "labels": [], "assignee": None, "author": {"login": "someone"},
                "created_at": _iso(NOW - timedelta(days=90)),
                "updated_at": _iso(NOW - timedelta(days=2)),
            }],
            "vep_files_index": [],
            "enhancements_prs": [],
            "prs_index": [{
                "number": 4243, "vep_issue_number": 10, "state": "open", "merged": False,
                "base_ref": "main", "title": "Impl PR", "url": "",
                "html_url": "https://github.com/kubevirt/kubevirt/pull/4243",
                "created_at": _iso(NOW - timedelta(days=30)),
                "updated_at": _iso(NOW - timedelta(days=1)),
                "author": "someone", "labels": [], "is_draft": True,
                "conversation": {},
            }],
            "vep_to_pr_mappings": {},
        }
        monkeypatch.setattr(
            fetch_veps_module, "create_indexed_context",
            lambda cache_max_age_minutes=60: context,
        )

        veps = fetch_veps_module.fetch_veps_node({})["veps"]

        impl = veps[0].implementation_prs[0]
        assert impl.is_draft is True


class TestOwnerSilentFromStandingChangeRequest:
    """A standing change request on an open PR of the VEP is also a pending
    ask to the owner: silent once no push has answered it for the same
    threshold tracker pings use (14 days far from a freeze)."""

    def test_standing_change_request_marks_owner_silent(self, monkeypatch):
        import nodes.fetch_veps as fetch_veps_module

        class _FrozenClock(datetime):
            @classmethod
            def now(cls, tz=None):
                return NOW

        monkeypatch.setattr(fetch_veps_module, "datetime", _FrozenClock)

        def _owner_silent_for(conversation):
            context = {
                "current_release": "v1.11",
                "board_veps": {10: {
                    "title": "VEP 10: Foo", "state": "open", "body": "", "impl_prs": [],
                    "fields": {"Status": "Tracked"}, "assignees": [], "labels": [],
                }},
                "issues_index": [{
                    "number": 10, "title": "VEP 10: Foo", "state": "open", "body": "",
                    "labels": [], "assignee": None, "author": {"login": "someone"},
                    "created_at": _iso(NOW - timedelta(days=90)),
                    "updated_at": _iso(NOW - timedelta(days=2)),
                }],
                "vep_files_index": [],
                "enhancements_prs": [{
                    "number": 4242, "title": "VEP 10: Foo", "state": "open", "merged": False,
                    "merged_at": None, "body": "VEP 10 proposal", "url": "",
                    "html_url": "https://github.com/kubevirt/enhancements/pull/4242",
                    "created_at": _iso(NOW - timedelta(days=40)),
                    "updated_at": _iso(NOW - timedelta(days=2)),
                    "vep_issue_number": 10, "review_count": None,
                    "labels": [], "is_draft": False,
                    "conversation": conversation,
                }],
                "prs_index": [],
                "vep_to_pr_mappings": {},
                # Enhancement freeze 36 days out, so the 14-day threshold applies.
                "release_deadlines": {"enhancement_freeze": "2027-01-06",
                                      "code_freeze": "2027-02-24"},
            }
            monkeypatch.setattr(
                fetch_veps_module, "create_indexed_context",
                lambda cache_max_age_minutes=60: context,
            )
            veps = fetch_veps_module.fetch_veps_node({})["veps"]
            return veps[0].owner_silent

        standing_cr = derive_pr_conversation_signals(_payload(
            reviews=[_review("reviewer1", "CHANGES_REQUESTED",
                             _iso(NOW - timedelta(days=20)))],
            pushed_at=_iso(NOW - timedelta(days=30)),
        ), NOW)
        assert _owner_silent_for(standing_cr) is True

        answered_by_push = derive_pr_conversation_signals(_payload(
            reviews=[_review("reviewer1", "CHANGES_REQUESTED",
                             _iso(NOW - timedelta(days=20)))],
            pushed_at=_iso(NOW - timedelta(days=5)),
        ), NOW)
        assert _owner_silent_for(answered_by_push) is False

        fresh_cr = derive_pr_conversation_signals(_payload(
            reviews=[_review("reviewer1", "CHANGES_REQUESTED",
                             _iso(NOW - timedelta(days=3)))],
            pushed_at=_iso(NOW - timedelta(days=30)),
        ), NOW)
        assert _owner_silent_for(fresh_cr) is False

    def test_standing_change_request_bands_owner_silence(self, monkeypatch):
        import nodes.fetch_veps as fetch_veps_module

        class _FrozenClock(datetime):
            @classmethod
            def now(cls, tz=None):
                return NOW

        monkeypatch.setattr(fetch_veps_module, "datetime", _FrozenClock)

        def _band_for(conversation, release_deadlines):
            context = {
                "current_release": "v1.11",
                "board_veps": {10: {
                    "title": "VEP 10: Foo", "state": "open", "body": "", "impl_prs": [],
                    "fields": {"Status": "Tracked"}, "assignees": [], "labels": [],
                }},
                "issues_index": [{
                    "number": 10, "title": "VEP 10: Foo", "state": "open", "body": "",
                    "labels": [], "assignee": None, "author": {"login": "someone"},
                    "created_at": _iso(NOW - timedelta(days=90)),
                    "updated_at": _iso(NOW - timedelta(days=2)),
                }],
                "vep_files_index": [],
                "enhancements_prs": [{
                    "number": 4242, "title": "VEP 10: Foo", "state": "open", "merged": False,
                    "merged_at": None, "body": "VEP 10 proposal", "url": "",
                    "html_url": "https://github.com/kubevirt/enhancements/pull/4242",
                    "created_at": _iso(NOW - timedelta(days=40)),
                    "updated_at": _iso(NOW - timedelta(days=2)),
                    "vep_issue_number": 10, "review_count": None,
                    "labels": [], "is_draft": False,
                    "conversation": conversation,
                }],
                "prs_index": [],
                "vep_to_pr_mappings": {},
                "release_deadlines": release_deadlines,
            }
            monkeypatch.setattr(
                fetch_veps_module, "create_indexed_context",
                lambda cache_max_age_minutes=60: context,
            )
            veps = fetch_veps_module.fetch_veps_node({})["veps"]
            return veps[0].owner_silent_band

        standing_cr = derive_pr_conversation_signals(_payload(
            reviews=[_review("reviewer1", "CHANGES_REQUESTED",
                             _iso(NOW - timedelta(days=20)))],
            pushed_at=_iso(NOW - timedelta(days=30)),
        ), NOW)
        # Far from a freeze (36 days out): the band caps at watch.
        far = {"enhancement_freeze": "2027-01-06", "code_freeze": "2027-02-24"}
        assert _band_for(standing_cr, far) == "watch"
        # Inside the three weeks before a freeze: needs_attention.
        near = {"enhancement_freeze": "2026-12-20", "code_freeze": "2027-02-24"}
        assert _band_for(standing_cr, near) == "needs_attention"
