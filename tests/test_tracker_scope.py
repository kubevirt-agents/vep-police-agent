"""Tracker-scope signals: comments, code-computed scope, ping detection.

The v1.11 board audit found the agent blind to owner intent stated in tracker
comments (never fetched), so every board item was treated as committed work
and unanswered release-team pings went unnoticed. These tests pin the
code-computed scope model (owner statement beats board Status beats tracker
body) and the wording-independent pending-ask detection, on fixtures taken
from the real comments and bodies of the audited trackers (issue numbers are
cited in test data only).
"""

from datetime import UTC, datetime

import pytest

import nodes.analyze_combined as analyze_module
import nodes.fetch_veps as fetch_veps_module
import services.graphql_client as graphql_module
from services.release_membership import ReleaseBoundary

TS = "2026-01-01T00:00:00+00:00"
# The 2026-11-29 board snapshot date: the audit's reference point.
NOW = datetime(2026, 11, 29, 0, 0, tzinfo=UTC)
V1_11 = "v1.11"

# Real tracker comments (kubevirt/enhancements, fetched read-only).
# Tracker 10: release-team graduation question unanswered since 11-24.
COMMENTS_10 = [
    {"author": "iholder101", "created_at": "2026-08-31T09:03:45Z",
     "body": "Hey @alaypatel07!\n\nGentle reminder, this VEP doesn't have a dedicated "
             "\"VEP Reviewer\" in the Github Enhancement Tracking Board for v1.10."},
    {"author": "alaypatel07", "created_at": "2026-08-31T15:27:42Z",
     "body": "@iholder101 thank you for the reminder, this VEP does not have any plans "
             "in v1.10. From DRA features perspective, we would like to focus on CPU DRA, "
             "managed claims and multus network source. We will come back to vep-10 in "
             "next release."},
    {"author": "nirdothan", "created_at": "2026-11-24T19:50:21Z",
     "body": "Hey @alaypatel07, it seems that this proposal has been in Beta since v1.9, "
             "with multiple \"child\" proposals relying on its core API.\n"
             "Is there any reason why we shouldn't target graduation in v1.11?"},
]

# Tracker 192: the 11-19 ping is answered with a decline for v1.11.
COMMENTS_192 = [
    {"author": "iholder101", "created_at": "2026-11-19T11:28:21Z",
     "body": "Hey @awels! Any plans for v1.11?"},
    {"author": "awels", "created_at": "2026-11-19T13:21:36Z",
     "body": "The only remaining plans I have besides bug fixes is to create some kind of "
             "CRD that provided authentication and authorization for doing the migration. "
             "I will make a separate VEP for that I think. So nothing else for this one "
             "besides moving it through beta/ga stages at some point. But leaving it alpha "
             "for the next release."},
]

# Tracker 222: answered with a decline; the reply mixes prose with a slash command.
COMMENTS_222 = [
    {"author": "iholder101", "created_at": "2026-11-19T11:31:49Z",
     "body": "Hey @0xFelix ! Any plans for v1.11?"},
    {"author": "0xFelix", "created_at": "2026-11-25T12:41:04Z",
     "body": "No immediate work planned for v1.11, it stays beta.\n\n/remove-lifecycle stale"},
]

# Tracker 312: answered with a decline, after an earlier scope question.
COMMENTS_312 = [
    {"author": "fossedihelm", "created_at": "2026-10-26T09:43:20Z",
     "body": "@alromeros Is this for 1.10 or 1.11? Description says 1.11"},
    {"author": "alromeros", "created_at": "2026-10-26T09:45:35Z",
     "body": "My bad, definitely 1.10. "},
    {"author": "fossedihelm", "created_at": "2026-10-26T09:47:06Z",
     "body": "All good! Is everything done for 1.10 cycle? Thanks"},
    {"author": "iholder101", "created_at": "2026-11-19T11:43:13Z",
     "body": "@alromeros any plans for v1.11?"},
    {"author": "alromeros", "created_at": "2026-11-19T14:03:33Z",
     "body": "No plans for v1.11 right now, we'll update this issue if that changes."},
]

# Tracker 362: reviewer exchange, then the 11-19 ping left unanswered.
COMMENTS_362 = [
    {"author": "EdDev", "created_at": "2026-09-03T13:10:55Z",
     "body": "@keinsword , please update the description with the relevant information, "
             "especially the link to the VEP document."},
    {"author": "keinsword", "created_at": "2026-09-03T13:21:07Z",
     "body": "Hi @EdDev,\nDone!"},
    {"author": "iholder101", "created_at": "2026-11-19T11:49:47Z",
     "body": "Hey @keinsword!\n\nCan you provide a brief status update on this one?\n"
             "Any plans for v1.11?"},
]

# Tracker 321: answered with a stage commitment for v1.11.
COMMENTS_321 = [
    {"author": "iholder101", "created_at": "2026-11-19T11:44:29Z",
     "body": "Hey @noamasu!\n\n1. Can you please update the issue tracker?\n"
             "2. Any plans for v1.11?"},
    {"author": "noamasu", "created_at": "2026-11-24T13:09:59Z",
     "body": "hey @iholder101, thanks for the reminder.\n\n1. updated the tracker\n"
             "2. yes, the plan for v1.11 is Beta. the scope is still being worked out."},
]

# Tracker 183: the assignee defers to a teammate whose comment commits GA. The
# commitment comment quotes the ping - the quoted mention must not read as a
# fresh ask by the teammate.
COMMENTS_183 = [
    {"author": "iholder101", "created_at": "2026-11-19T11:27:07Z",
     "body": "Hey @oshoval!\n\nAny plans for v1.11?"},
    {"author": "oshoval", "created_at": "2026-11-19T11:34:34Z",
     "body": "Hi @iholder101 \nplease ask @nirdothan "},
    {"author": "nirdothan", "created_at": "2026-11-19T12:04:24Z",
     "body": "> Hey [@oshoval](https://github.com/oshoval)!\n> \n> Any plans for v1.11?\n\n"
             "Absolutely: This feature will be GA in 1.11. We will publish an update once "
             "we decide if we want to introduce changes or just graduate."},
    {"author": "iholder101", "created_at": "2026-11-19T15:35:53Z",
     "body": "You probably mean \"targeted for GA in v1.11\" :)\n\nThanks for the information."},
]

# Tracker 31: the owner re-targets GA to v1.11, then replies to a review
# ask with a permissions complaint - not a decline.
COMMENTS_31 = [
    {"author": "vladikr", "created_at": "2026-08-20T11:53:45Z",
     "body": "@mhenriks can you please update the status of the issue? "
             "should we expect any work here in 1.10?"},
    {"author": "akalenyu", "created_at": "2026-08-23T11:43:55Z",
     "body": "None afaik, @dsanatar unless I am missing something"},
    {"author": "dsanatar", "created_at": "2026-08-24T13:25:48Z",
     "body": "nothing from my side"},
    {"author": "xpivarc", "created_at": "2026-09-02T12:53:12Z",
     "body": "Removing from 1.10 based on comments above"},
    {"author": "jean-edouard", "created_at": "2026-10-27T14:43:07Z",
     "body": "Looking at the discussion above, I think there was a misunderstanding.\n"
             "The way I read it, @akalenyu and @dsanatar meant that no more work was "
             "needed for the code to be eligible for GA."},
    {"author": "dsanatar", "created_at": "2026-11-10T16:53:51Z",
     "body": "Hi all, I've updated the VEP to re-target GA graduation of this feature "
             "for KubeVirt 1.11. Apologies again for the confusion I caused during the "
             "previous release cycle."},
    {"author": "vladikr", "created_at": "2026-11-19T15:51:39Z",
     "body": "> Hi all, I've updated the VEP to re-target GA graduation of this feature "
             "for KubeVirt 1.11. Apologies again for the confusion I caused during the "
             "previous release cycle.\n\n"
             "@dsanatar can you please update the tracker and add all the relevant PRs "
             "and links here?"},
    {"author": "dsanatar", "created_at": "2026-11-19T16:07:47Z",
     "body": "hi @vladikr it seems I do not have permissions to update this tracker issue "
             "since @mhenriks was the original author. here are the relevant links "
             "though\n\n- VEP PR: https://github.com/kubevirt/enhancements/pull/520\n"
             "- KubeVirt PR: https://github.com/kubevirt/kubevirt/pull/19599"},
    {"author": "vladikr", "created_at": "2026-11-19T16:10:11Z",
     "body": "Ah, I see @dsanatar ... Perhaps you could craft the update text and "
             "I'll update "},
    {"author": "dsanatar", "created_at": "2026-11-19T16:22:13Z",
     "body": "@vladikr if I understand correctly, the timeline section should be updated "
             "as such:\n\n**Timeline**:\n\n* Alpha release target (x.y): v1.6.0\n"
             "* Beta release target (x.y): v1.9.0\n* Stable release target (x.y): "
             "v1.11.0\n\n* [x] Alpha"},
]

# Tracker 69: a mentioned non-assignee answers the ask within the hour.
COMMENTS_69 = [
    {"author": "vladikr", "created_at": "2026-08-20T11:25:29Z",
     "body": "@rthallisey @Sreeja1725 Hey, are you planning to come back to fininsh "
             "this work? :)"},
    {"author": "rthallisey", "created_at": "2026-08-20T12:34:51Z",
     "body": "@vladikr yes, we plan on taking this to GA.  We're unsure about the "
             "commitment to 1.10 at the moment. "},
    {"author": "kubevirt-bot", "created_at": "2026-11-18T12:39:13Z",
     "body": "Issues go stale after 90d of inactivity.\n/lifecycle stale"},
    {"author": "rthallisey", "created_at": "2026-11-18T13:40:40Z",
     "body": "/remove-lifecycle stale"},
]

# Tracker 160: the reply quotes the ask; the owner's own words defer GA to
# the current release.
COMMENTS_160 = [
    {"author": "vladikr", "created_at": "2026-08-20T11:45:12Z",
     "body": "@orenc1 are you planing to gratuate this one in 1.10? if yes, then we'll "
             "need a VEP update please"},
    {"author": "orenc1", "created_at": "2026-09-02T12:46:39Z",
     "body": "> [@orenc1](https://github.com/orenc1) are you planing to gratuate this "
             "one in 1.10? if yes, then we'll need a VEP update please\n\n"
             "Hi @vladikr ,\n"
             "The feature hasn't been thoroughly tested by our QE yet, and we haven't "
             "hear enough feedback from customers/users who use this new feature, so I "
             "think we'll defer the graduation to GA for the next release (1.11).\n\n"
             "thanks"},
]

# Tracker 41: the approver's cycle ping says only "this release"; the owner's
# affirmative reply commits this cycle's work without naming the version.
COMMENTS_41 = [
    {"author": "vladikr", "created_at": "2026-11-19T15:50:09Z",
     "body": "> The beta work I plan to do in the next VEP cycle includes an API "
             "refactor plus clearer semantics for runtime vs non-runtime "
             "dependencies.\n\n"
             "@alromeros is there a plan to progress during this release? "},
    {"author": "alromeros", "created_at": "2026-11-20T16:11:26Z",
     "body": "> [@alromeros](https://github.com/alromeros) is there a plan to "
             "progress during this release?\n\n"
             "Yes, I have some major updates in mind. The plan involves a refactor "
             "and potentially extracting the core of the feature into an external "
             "library, using instancetypes and preferences as a reference. I'm "
             "currently drafting a PR and will start a thread in kubevirt-dev soon. "
             "Will keep you updated. Thanks!"},
]

# Tracker 401: the owner answers the status ping by promising v1.11 updates.
COMMENTS_401 = [
    {"author": "iholder101", "created_at": "2026-11-19T10:59:15Z",
     "body": "Hey @alromeros!\n\nCan you provide a status update regarding the work "
             "on this one, and update the issue body please? Thanks!"},
    {"author": "alromeros", "created_at": "2026-11-19T11:35:39Z",
     "body": "Sure, the main implementation PR was merged in kubevirt in time. I've "
             "just included it in the description. There'll be some updates for "
             "v1.11, will update the VEP accordingly and post the PR once I open it."},
]

# Tracker 403: the owner answers the same ping noncommittally.
COMMENTS_403 = [
    {"author": "iholder101", "created_at": "2026-11-19T10:59:15Z",
     "body": "Hey @kmatsuo3225! \n\nCan you provide a status update regarding the "
             "work on this one, and update the issue body please? Thanks!"},
    {"author": "kmatsuo3225", "created_at": "2026-11-24T09:28:20Z",
     "body": "@iholder101 \n\nThanks.\nI've updated the issue body. We are currently "
             "discussing use cases and how to implement this feature here: "
             "https://github.com/kubevirt/enhancements/pull/404"},
]

# Real tracker-body timeline sections (kubevirt/enhancements, trimmed).
# Tracker 161: Stable names the current release but the timeline never executed.
BODY_161 = (
    "**Timeline**:\n\n"
    "This work will introduce no FG but will be targeted at the v1.9.0 cycle.\n\n"
    "Alpha release target (x.y): 1.9\n\n"
    "Beta release target (x.y): 1.10\n\n"
    "Stable release target (x.y): 1.11\n\n"
    "[ ] Alpha\n"
    "  - [ ] VEP PRs: https://github.com/kubevirt/enhancements/pull/122\n"
)

# Tracker 403: Beta names the current release (the owner rewrote the body
# 11-24) but no stage ever landed - a stale timeline, like 161's.
BODY_403 = (
    "**Timeline**:\n\n"
    "* Beta release target (x.y): 1.11\n"
    "* Stable release target (x.y): \n\n\n"
    "* [ ] Beta\n"
    "  * [ ] VEP PRs: #404 \n"
    "* [ ] GA\n"
)

# Tracker 16: GA names the current release and earlier stages are checked off.
BODY_16 = (
    "**Timeline**:\n\n"
    "* [X] Alpha (v1.6.0)\n"
    "* [X] Beta (v1.7.0)\n"
    "* [ ] GA (v1.11.0)\n"
    "* [ ] Post GA (v1.12.0)\n"
)

# Tracker 141: every stage including GA is checked off, target lines are stale.
BODY_141 = (
    "**Timeline**:\n\n"
    "* Stable release target (1.8):\n\n"
    "* [x] Alpha\n"
    "* [x] Beta\n"
    "* [x] GA\n"
    "  * [x] VEP PRs:\n"
    "  https://github.com/kubevirt/enhancements/pull/368\n"
    "  * [x]  Mark FG as GA\n"
    " https://github.com/kubevirt/kubevirt/pull/18687\n"
)

# Tracker 45: no stage names the current release.
BODY_45 = (
    "**Timeline**:\n\n"
    "* Alpha release target (x.y): v1.9\n"
    "* Beta release target (x.y):\n"
    "* Stable release target (x.y):\n"
    "* [ ] Alpha\n"
    "* [] Beta\n"
)

V1_11_DEADLINES = {"enhancement_freeze": "2027-01-06", "code_freeze": "2027-02-24",
                   "ga": "2027-03-24", "cycle_start": "2026-10-21"}


def _comment(author, created_at, body):
    from state import VEPComment
    return VEPComment(author=author, created_at=created_at, body=body)


def _statements(raw):
    return [_comment(c["author"], c["created_at"], c["body"]) for c in raw]


def _vep(tracking_issue_id, status="open", milestone_status="unset", body="",
         statements=(), owner="someone", impl_prs=(), target_stage_board=None,
         enhancement_prs=()):
    """A minimal VEPInfo carrying the inputs the scope rules read."""
    from datetime import timedelta

    from state import VEPActivity, VEPCompliance, VEPInfo, VEPMilestone

    milestone = VEPMilestone(
        version=V1_11,
        status=milestone_status,
        promotion_phase="unknown",
        exception_phase="None",
        target_stage=target_stage_board or "unknown",
        all_code_prs_merged=False,
    )
    return VEPInfo(
        tracking_issue_id=tracking_issue_id,
        name=f"vep-{tracking_issue_id:04d}",
        title=f"VEP {tracking_issue_id}",
        owner=owner,
        owning_sig="compute",
        status=status,
        last_updated=datetime.now(UTC) - timedelta(days=1),
        created_at=datetime.now(UTC) - timedelta(days=100),
        current_milestone=milestone,
        compliance=VEPCompliance(tracker_closed=status == "closed", prs_linked=False,
                                 labels_valid=True),
        activity=VEPActivity(last_activity=datetime.now(UTC), days_since_update=1),
        tracking_issue=None,
        implementation_prs=list(impl_prs),
        enhancement_prs=list(enhancement_prs),
        owner_statements=list(statements),
        board_fields={"body": body, "fields": {}},
    )


def _pr(number, state="open", merged_at=None, title="Impl PR", conversation=None):
    from state import PRInfo

    return PRInfo(
        number=number, title=title,
        url=f"https://github.com/kubevirt/kubevirt/pull/{number}",
        state=state, created_at=datetime(2026, 10, 1, tzinfo=UTC),
        updated_at=datetime(2026, 11, 1, tzinfo=UTC), author="dev",
        merged_at=merged_at,
        conversation=conversation or {},
    )


def _askers():
    return fetch_veps_module._valid_askers(V1_11)


def _board_item(number, title, comments, state="OPEN", fields=None, body="", assignees=()):
    return {
        "item_id": f"PVTI_{number}",
        "title": title,
        "url": f"https://github.com/kubevirt/enhancements/issues/{number}",
        "state": state,
        "body": body,
        "fields": fields or {},
        "assignees": list(assignees),
        "author": assignees[0] if assignees else "someone",
        "labels": ["sig/compute"],
        "comments": list(comments),
    }


def _fetch(monkeypatch, board_veps, issues=(), prs=(), enhancements_prs=()):
    context = {
        "current_release": V1_11,
        "board_veps": board_veps,
        "issues_index": list(issues),
        "vep_files_index": [],
        "enhancements_prs": list(enhancements_prs),
        "prs_index": list(prs),
        "release_deadlines": dict(V1_11_DEADLINES),
    }
    monkeypatch.setattr(fetch_veps_module, "create_indexed_context",
                        lambda cache_max_age_minutes=60: context)
    veps = fetch_veps_module.fetch_veps_node({})["veps"]
    return {vep.tracking_issue_id: vep for vep in veps}


def _open_proposal(vep):
    """A current-cycle proposal PR: a board item with no Status stays a
    cycle member only with one (fetch drops the rest)."""
    number = 420000 + vep
    url = f"https://github.com/kubevirt/enhancements/pull/{number}"
    return {
        "number": number, "title": f"VEP {vep}: design", "state": "open",
        "merged": False, "merged_at": None, "url": url, "html_url": url,
        "created_at": TS, "updated_at": TS, "vep_issue_number": vep,
        "conversation": {},
    }


# --- Board query and parsing -------------------------------------------------

def test_board_query_fetches_comments_assignees_author_labels():
    query = graphql_module._PROJECT_BOARD_QUERY
    assert "items(first: 25" in query
    assert "comments(last: 30)" in query
    assert "assignees(first: 10)" in query
    assert "updatedAt" in query
    assert "labels(first: 20)" in query


def test_board_items_parse_comments_and_owner_fields(monkeypatch):
    response = {"data": {"organization": {"projectV2": {"items": {
        "nodes": [{
            "id": "PVTI_1",
            "content": {
                "__typename": "Issue", "number": 192, "title": "VEP 192",
                "url": "https://github.com/kubevirt/enhancements/issues/192",
                "state": "OPEN", "body": "body text", "updatedAt": "2026-11-19T13:21:36Z",
                "repository": {"nameWithOwner": "kubevirt/enhancements"},
                "author": {"login": "awels"},
                "assignees": {"nodes": [{"login": "awels"}]},
                "labels": {"nodes": [{"name": "sig/network"}]},
                "comments": {"nodes": [
                    {"author": {"login": "iholder101"}, "body": "Hey!",
                     "createdAt": "2026-11-19T11:28:21Z"},
                    {"author": None, "body": "ghosted user",
                     "createdAt": "2026-11-19T12:00:00Z"},
                ]},
            },
            "fieldValues": {"nodes": []},
        }],
        "pageInfo": {"hasNextPage": False, "endCursor": None},
    }}}}}

    monkeypatch.setattr(graphql_module, "execute_graphql_query", lambda q, v: response)
    items = graphql_module.get_project_board_items(project_number=23)

    assert len(items) == 1
    item = items[0]
    assert item["author"] == "awels"
    assert item["assignees"] == ["awels"]
    assert item["labels"] == ["sig/network"]
    assert item["updated_at"] == "2026-11-19T13:21:36Z"
    assert [c["author"] for c in item["comments"]] == ["iholder101", None]
    assert item["comments"][0]["created_at"] == "2026-11-19T11:28:21Z"


def test_get_veps_from_project_board_carries_owner_data(monkeypatch):
    # The copy of the owner-data keys onto the Issue vep is the seam between
    # the GraphQL parse and the scope computation - dropping a key there
    # silently loses all owner statements.
    issue_item = {
        "item_id": "PVTI_1", "number": 192, "title": "VEP 192",
        "url": "https://github.com/kubevirt/enhancements/issues/192",
        "state": "OPEN", "body": "body text", "content_type": "Issue",
        "repository": "kubevirt/enhancements", "fields": {},
        "author": "awels", "assignees": ["awels"], "labels": ["sig/network"],
        "updated_at": "2026-11-19T13:21:36Z",
        "comments": [{"author": "iholder101", "body": "Hey!",
                      "created_at": "2026-11-19T11:28:21Z"}],
    }
    pr_item = dict(issue_item, content_type="PullRequest", number=42)
    monkeypatch.setattr(
        graphql_module, "get_project_board_items",
        lambda project_number, org_name="kubevirt", filter_repo=None:
        [issue_item, pr_item])

    veps = graphql_module.get_veps_from_project_board(23)

    assert set(veps) == {192}
    for key in ("author", "assignees", "labels", "updated_at", "comments"):
        assert key in veps[192], key


# --- Comment filtering --------------------------------------------------------

def test_human_comment_filtering_drops_bots_and_slash_only():
    raw = [
        {"author": "kubevirt-bot", "created_at": "2026-11-17T15:38:58Z",
         "body": "Issues go stale after 90d of inactivity.\n/lifecycle stale"},
        {"author": "rthallisey", "created_at": "2026-10-21T15:59:12Z",
         "body": "/remove-lifecycle stale"},
        {"author": "awels", "created_at": "2026-11-19T13:21:36Z",
         "body": "Nothing else planned.\n\n/remove-lifecycle stale"},
    ]
    kept = fetch_veps_module._filter_human_comments(raw)
    assert [c.author for c in kept] == ["awels"]
    assert "Nothing else planned" in kept[0].body


# --- Ping detection (real comments of trackers 10, 192, 312, 362) -------------

def test_pending_ping_tracker_10_graduation_question_unanswered():
    ping = fetch_veps_module._detect_pending_ping(
        _statements(COMMENTS_10), {"alaypatel07"}, _askers(), NOW)
    assert ping is not None
    assert ping.asked_by == "nirdothan"
    assert ping.days_unanswered == 4
    assert "alaypatel07" in ping.mentions


def test_no_pending_ping_tracker_192_owner_replied():
    ping = fetch_veps_module._detect_pending_ping(
        _statements(COMMENTS_192), {"awels"}, _askers(), NOW)
    assert ping is None


def test_no_pending_ping_tracker_312_owner_replied():
    ping = fetch_veps_module._detect_pending_ping(
        _statements(COMMENTS_312), {"alromeros"}, _askers(), NOW)
    assert ping is None


def test_pending_ping_tracker_362_unanswered():
    ping = fetch_veps_module._detect_pending_ping(
        _statements(COMMENTS_362), {"keinsword"}, _askers(), NOW)
    assert ping is not None
    assert ping.asked_by == "iholder101"
    assert ping.days_unanswered == 9


def test_no_pending_ping_tracker_183_quoted_mention_is_not_an_ask():
    ping = fetch_veps_module._detect_pending_ping(
        _statements(COMMENTS_183), {"oshoval"}, _askers(), NOW)
    assert ping is None


def test_ping_requires_release_team_or_approver_asker():
    comments = _statements([
        {"author": "randomdev", "created_at": "2026-11-19T11:00:00Z",
         "body": "Hey @owner, any plans for this?"},
    ])
    ping = fetch_veps_module._detect_pending_ping(comments, {"owner"}, _askers(), NOW)
    assert ping is None


def test_ping_answered_by_mentioned_non_assignee_69():
    # rthallisey is mentioned in the ask but is neither assignee nor author.
    statements = fetch_veps_module._filter_human_comments(COMMENTS_69)
    assert [c.author for c in statements] == ["vladikr", "rthallisey"]
    ping = fetch_veps_module._detect_pending_ping(
        statements, {"sreeja1725"}, _askers(), NOW)
    assert ping is None


def test_ping_answered_by_mentioned_or_assignee_reply_only():
    # A third party replying does not answer the ask.
    bystander_replies = _statements([
        {"author": "iholder101", "created_at": "2026-11-19T11:00:00Z",
         "body": "Hey @owner, any plans for v1.11?"},
        {"author": "bystander", "created_at": "2026-11-20T11:00:00Z",
         "body": "I believe this is still planned."},
    ])
    owners = {"owner", "coassignee"}  # both are assignees on the tracker
    ping = fetch_veps_module._detect_pending_ping(bystander_replies, owners, _askers(), NOW)
    assert ping is not None
    assert ping.days_unanswered == 9

    # An assignee who was not the mentioned login still answers it.
    assignee_replies = bystander_replies + [
        _comment("coassignee", "2026-11-21T11:00:00Z", "Taking this one over."),
    ]
    ping = fetch_veps_module._detect_pending_ping(assignee_replies, owners, _askers(), NOW)
    assert ping is None


def test_owner_silence_threshold_far_from_freeze():
    ping = fetch_veps_module._detect_pending_ping(
        _statements(COMMENTS_362), {"keinsword"}, _askers(), NOW)
    assert fetch_veps_module._owner_silent(ping, V1_11_DEADLINES, NOW) is False

    old = [_comment("iholder101", "2026-11-08T11:49:47Z",
                    "Hey @keinsword! Any plans for v1.11?")]
    ping = fetch_veps_module._detect_pending_ping(old, {"keinsword"}, _askers(), NOW)
    assert ping.days_unanswered == 20
    assert fetch_veps_module._owner_silent(ping, V1_11_DEADLINES, NOW) is True


def test_owner_silence_threshold_near_freeze():
    near_freeze_now = datetime(2026, 12, 20, 0, 0, tzinfo=UTC)  # 17 days to EF
    comments = [_comment("iholder101", "2026-12-10T11:49:47Z",
                         "Hey @keinsword! Any plans for v1.11?")]
    ping = fetch_veps_module._detect_pending_ping(comments, {"keinsword"}, _askers(),
                                                  near_freeze_now)
    assert ping.days_unanswered == 9
    assert fetch_veps_module._owner_silent(ping, V1_11_DEADLINES, near_freeze_now) is True


def test_owner_silent_band_edges():
    # 27-day-old ping: silent everywhere in this test, so the band edges
    # below pass the silence in directly.
    old = [_comment("iholder101", "2026-11-01T11:49:47Z",
                    "Hey @keinsword! Any plans for v1.11?")]
    ping = fetch_veps_module._detect_pending_ping(old, {"keinsword"}, _askers(), NOW)
    assert ping.days_unanswered == 27
    assert fetch_veps_module._owner_silent(ping, V1_11_DEADLINES, NOW) is True

    # Next freeze 22 days out: silent, but the band caps at watch.
    deadlines = {"enhancement_freeze": "2026-12-21", "code_freeze": "2027-02-24"}
    assert fetch_veps_module._owner_silent_band(True, deadlines, NOW) == "watch"
    # 21 days out: inside the RED window before the freeze.
    deadlines = {"enhancement_freeze": "2026-12-20", "code_freeze": "2027-02-24"}
    assert fetch_veps_module._owner_silent_band(True, deadlines, NOW) == "needs_attention"
    # No deadlines known: watch.
    assert fetch_veps_module._owner_silent_band(True, None, NOW) == "watch"
    # Not silent (ping below the threshold): no band, context only.
    young = [_comment("iholder101", "2026-11-24T11:49:47Z",
                      "Hey @keinsword! Any plans for v1.11?")]
    young_ping = fetch_veps_module._detect_pending_ping(young, {"keinsword"}, _askers(), NOW)
    assert fetch_veps_module._owner_silent(young_ping, deadlines, NOW) is False
    assert fetch_veps_module._owner_silent_band(False, deadlines, NOW) is None


@pytest.mark.parametrize("asked_at,still_pending", [
    ("2026-10-26T09:43:20Z", False),  # predates the 11-20 merge: answered by it
    ("2026-11-21T09:43:20Z", True),   # postdates the merge: stands
])
def test_merged_proposal_answers_only_asks_that_predate_it(asked_at, still_pending):
    # A VEP PR merged after the ask answers it - the merged proposal is the
    # outcome the ask pressed for.
    vep = _vep(359, statements=[
        _comment("fossedihelm", asked_at,
                 "@someone Can you adjust the issue description linking the correct PRs?"),
    ], enhancement_prs=[
        _pr(542, state="merged", merged_at=datetime(2026, 11, 20, tzinfo=UTC),
            title="VEP 359: beta update"),
    ])
    fetch_veps_module._apply_tracker_scope_signals(
        vep, V1_11, None, 0, V1_11_DEADLINES, now=NOW)
    assert (vep.pending_ping is not None) is still_pending


@pytest.mark.parametrize("release_phase,cr_on_impl,expected", [
    ("design", True, False),      # impl PRs never silence during design
    ("development", True, True),  # outside design they still count
    ("design", False, True),      # proposal PRs count in design too
])
def test_change_request_silence_ignores_impl_prs_in_design(release_phase, cr_on_impl, expected):
    cr_pr = _pr(19565, conversation={
        "waiting_reason": "unaddressed change request", "waiting_days": 30})
    vep = _vep(359, impl_prs=[cr_pr] if cr_on_impl else [],
               enhancement_prs=[] if cr_on_impl else [cr_pr])
    assert fetch_veps_module._owner_silent_via_change_request(
        vep, V1_11_DEADLINES, NOW, release_phase=release_phase) is expected


# --- Owner intent -------------------------------------------------------------

def test_owner_declines_current_release_192_222_312():
    for comments, owner in ((COMMENTS_192, "awels"), (COMMENTS_222, "0xFelix"),
                            (COMMENTS_312, "alromeros")):
        intent, statement = fetch_veps_module._classify_owner_intent(
            _statements(comments), {owner}, _askers(), V1_11)
        assert intent == "out", owner
        assert statement.author == owner


def test_owner_commits_current_release_321():
    intent, statement = fetch_veps_module._classify_owner_intent(
        _statements(COMMENTS_321), {"noamasu"}, _askers(), V1_11)
    assert intent == "committed"
    assert "Beta" in statement.body


def test_owner_commits_with_bare_yes_and_link():
    comments = [
        _comment("iholder101", "2026-11-19T11:29:56Z", "Hey @ksimon1! Any plans for v1.11?"),
        _comment("ksimon1", "2026-11-23T13:15:07Z",
                 "@iholder101 yes - https://github.com/kubevirt/enhancements/pull/534/"),
    ]
    intent, _ = fetch_veps_module._classify_owner_intent(
        comments, {"ksimon1"}, _askers(), V1_11)
    assert intent == "committed"


def test_owner_deferral_delegates_voice_183():
    intent, statement = fetch_veps_module._classify_owner_intent(
        _statements(COMMENTS_183), {"oshoval"}, _askers(), V1_11)
    assert intent == "committed"
    # The teammate's comment commits, not the asker's later meta remark.
    assert statement.author == "nirdothan"


def test_delegation_requires_a_deferral_cue():
    # A bare @-mention in an owner reply is not a hand-off: the mentioned
    # reviewer's later comment is not the owner's word.
    comments = [
        _comment("iholder101", "2026-11-19T11:00:00Z", "Hey @owner, any plans for v1.11?"),
        _comment("owner", "2026-11-19T12:00:00Z",
                 "Hi @vladikr, I do not have permissions to edit this tracker, "
                 "@reviewer might know the details."),
        _comment("reviewer", "2026-11-20T12:00:00Z",
                 "yes, we plan to graduate this to GA in v1.11."),
    ]
    result = fetch_veps_module._classify_owner_intent(comments, {"owner"}, _askers(), V1_11)
    assert result is None


def test_owner_permissions_reply_is_not_a_decline_31():
    # The 11-19 permissions complaint must not outweigh the 11-10 GA
    # re-target commitment (newest-match-wins).
    intent, statement = fetch_veps_module._classify_owner_intent(
        _statements(COMMENTS_31), {"dsanatar", "mhenriks"}, _askers(), V1_11)
    assert intent == "committed"
    assert statement.created_at.date().isoformat() == "2026-11-10"
    # Every ask on the thread was answered.
    ping = fetch_veps_module._detect_pending_ping(
        _statements(COMMENTS_31), {"dsanatar", "mhenriks"}, _askers(), NOW)
    assert ping is None


def test_owner_defers_graduation_in_own_words_160():
    # The quoted ask contains "if yes" - the commitment must come from the
    # owner's own defer sentence, not the quote.
    intent, statement = fetch_veps_module._classify_owner_intent(
        _statements(COMMENTS_160), {"orenc1"}, _askers(), V1_11)
    assert intent == "committed"
    assert statement.author == "orenc1"


def test_statement_intent_ignores_quoted_reply_text():
    quoted_ask = ("> @orenc1 are you planing to gratuate this one in 1.10? "
                  "if yes, then we'll need a VEP update please")
    prose = ("Hi, The feature hasn't been thoroughly tested by our QE yet, and we "
             "haven't hear enough feedback from customers/users.")
    assert fetch_veps_module._statement_intent(f"{quoted_ask}\n\n{prose}") is None
    assert fetch_veps_module._statement_intent(
        "I think we'll defer the graduation to GA for the next release (1.11)."
    ) == "committed"


def test_previous_release_decline_is_not_current_release_intent():
    # Tracker 10's August reply declines v1.10 and only vaguely returns "next
    # release"; it must not read as a v1.11 decline or commitment.
    result = fetch_veps_module._classify_owner_intent(
        _statements(COMMENTS_10), {"alaypatel07"}, _askers(), V1_11)
    assert result is None


def test_owner_affirmative_reply_to_cycle_ping_commits_41():
    # The ping asks about "this release" without naming v1.11; once the
    # previous release is cut, a cycle ping is about the current release, so
    # the affirmative reply is tied to it.
    intent, statement = fetch_veps_module._classify_owner_intent(
        _statements(COMMENTS_41), {"alromeros"}, _askers(), V1_11,
        cycle_start=BOUNDARY.cutoff)
    assert intent == "committed"
    assert statement.author == "alromeros"


def test_cycle_ping_ties_only_when_it_refers_to_the_release():
    # A cycle ping ties the owner's affirmative reply only when it refers to
    # the release: by name, or generically once the previous release is cut.
    # Other cycle-window asks - a close/complete check - do not.
    reply = _comment("owner", "2026-11-20T16:11:26Z",
                     "Yes, I have some major updates in mind.")
    cases = [
        ("before the cutoff, 'this release' meant the previous release",
         _comment("vladikr", "2026-10-15T15:50:09Z",
                  "@owner is there a plan to progress during this release? ")),
        ("after the cutoff, no release reference",
         _comment("iholder101", "2026-11-19T11:29:56Z",
                  "Hey @owner! Is this complete now, can we close it?")),
    ]
    for name, ask in cases:
        result = fetch_veps_module._classify_owner_intent(
            [ask, reply], {"owner"}, _askers(), V1_11, cycle_start=BOUNDARY.cutoff)
        assert result is None, name


def test_owner_promises_updates_for_the_current_release_401():
    intent, statement = fetch_veps_module._classify_owner_intent(
        _statements(COMMENTS_401), {"alromeros"}, _askers(), V1_11)
    assert intent == "committed"
    assert "updates for v1.11" in statement.body


def test_updates_for_a_previous_release_do_not_commit():
    # The promise must name the current release: updates for v1.10 in a reply
    # a v1.11 ask ties is not a v1.11 commitment.
    comments = [
        _comment("iholder101", "2026-11-19T10:59:15Z",
                 "Hey @alromeros! Any plans for v1.11?"),
        _comment("alromeros", "2026-11-19T11:35:39Z",
                 "The updates for v1.10 are all merged. We are still deciding what "
                 "to do for v1.11."),
    ]
    assert fetch_veps_module._classify_owner_intent(
        comments, {"alromeros"}, _askers(), V1_11) is None


# --- Tracker-body stage parsing ----------------------------------------------

def test_body_declares_stale_timeline_161():
    stage, credible = fetch_veps_module._body_declared_stage(BODY_161, V1_11)
    assert stage == "Stable"
    assert credible is False


def test_body_declares_ga_with_landed_beta_16():
    stage, credible = fetch_veps_module._body_declared_stage(BODY_16, V1_11)
    assert stage == "Stable"
    assert credible is True


def test_body_declares_alpha_without_predecessor():
    body = "* Alpha release target (x.y): 1.11\n"
    stage, credible = fetch_veps_module._body_declared_stage(body, V1_11)
    assert (stage, credible) == ("Alpha", True)


def test_body_without_current_release_target_45():
    stage, _ = fetch_veps_module._body_declared_stage(BODY_45, V1_11)
    assert stage is None


def test_body_shipped_stage():
    assert fetch_veps_module._body_shipped_stage(BODY_141) == "Stable"
    assert fetch_veps_module._body_shipped_stage(BODY_16) == "Beta"
    assert fetch_veps_module._body_shipped_stage(BODY_161) is None


# --- Scope computation --------------------------------------------------------

BOUNDARY = ReleaseBoundary(version="v1.10",
                           cutoff=datetime(2026, 10, 29, 23, 59, tzinfo=UTC))


def test_scope_closed_tracker_is_out():
    vep = _vep(17, status="closed")
    scope, _ = fetch_veps_module._compute_scope(
        vep, {"someone"}, _askers(), V1_11, BOUNDARY, 0)
    assert scope == "out"


def test_scope_owner_decline_is_out_192():
    vep = _vep(192, statements=_statements(COMMENTS_192), owner="awels", body=BODY_45)
    scope, evidence = fetch_veps_module._compute_scope(
        vep, {"awels"}, _askers(), V1_11, BOUNDARY, 0)
    assert scope == "out"
    assert "owner said not this release" in evidence


def test_scope_owner_commitment_is_committed_321():
    vep = _vep(321, statements=_statements(COMMENTS_321), owner="noamasu")
    scope, _ = fetch_veps_module._compute_scope(
        vep, {"noamasu"}, _askers(), V1_11, BOUNDARY, 0)
    assert scope == "committed"


def test_scope_tracked_status_is_committed():
    vep = _vep(31, milestone_status="Tracked")
    scope, _ = fetch_veps_module._compute_scope(
        vep, {"someone"}, _askers(), V1_11, BOUNDARY, 0)
    assert scope == "committed"

    vep = _vep(32, milestone_status="At risk")
    scope, _ = fetch_veps_module._compute_scope(
        vep, {"someone"}, _askers(), V1_11, BOUNDARY, 0)
    assert scope == "committed"

    vep = _vep(33, milestone_status="Exception Required")
    scope, _ = fetch_veps_module._compute_scope(
        vep, {"someone"}, _askers(), V1_11, BOUNDARY, 0)
    assert scope == "committed"


def test_scope_removed_and_complete_statuses_are_out():
    vep = _vep(174, milestone_status="Removed from Milestone")
    scope, evidence = fetch_veps_module._compute_scope(
        vep, {"someone"}, _askers(), V1_11, BOUNDARY, 0)
    assert (scope, evidence) == ("out", "board Status is Removed from Milestone")

    vep = _vep(426, milestone_status="Complete")
    scope, _ = fetch_veps_module._compute_scope(
        vep, {"someone"}, _askers(), V1_11, BOUNDARY, 0)
    assert scope == "out"


def test_scope_owner_decline_beats_tracked_status():
    vep = _vep(199, milestone_status="Tracked",
               statements=_statements(COMMENTS_192), owner="awels", body=BODY_45)
    scope, evidence = fetch_veps_module._compute_scope(
        vep, {"awels"}, _askers(), V1_11, BOUNDARY, 0)
    assert scope == "out"
    assert "owner said not this release" in evidence


def test_scope_shipped_stage_beats_tracked_status():
    merged_before_branch = _pr(18687, state="merged",
                               merged_at=datetime(2026, 10, 15, tzinfo=UTC))
    vep = _vep(141, milestone_status="Tracked", body=BODY_141,
               impl_prs=[merged_before_branch])
    scope, _ = fetch_veps_module._compute_scope(
        vep, {"Barakmor1"}, _askers(), V1_11, BOUNDARY, 0)
    assert scope == "out"


def test_scope_stale_body_timeline_is_undeclared_161():
    vep = _vep(161, body=BODY_161, owner="harshitgupta1337")
    scope, _ = fetch_veps_module._compute_scope(
        vep, {"harshitgupta1337"}, _askers(), V1_11, BOUNDARY, 0)
    assert scope == "undeclared"


def test_scope_stale_body_timeline_names_the_reason_403():
    # The body does target this release; the evidence must say why that
    # target does not count instead of claiming no target exists.
    vep = _vep(403, body=BODY_403, owner="kmatsuo3225",
               statements=_statements(COMMENTS_403))
    scope, evidence = fetch_veps_module._compute_scope(
        vep, {"kmatsuo3225"}, _askers(), V1_11, BOUNDARY, 0)
    assert scope == "undeclared"
    assert evidence == ("tracker body targets Beta for this release but no "
                        "earlier stage has merged impl PRs")


def test_scope_credible_body_declaration_is_declared_16():
    vep = _vep(16, body=BODY_16, owner="Barakmor1")
    scope, _ = fetch_veps_module._compute_scope(
        vep, {"Barakmor1"}, _askers(), V1_11, BOUNDARY, 0)
    assert scope == "declared"


def test_scope_unset_status_without_declaration_is_undeclared():
    vep = _vep(45, body=BODY_45)
    scope, _ = fetch_veps_module._compute_scope(
        vep, {"someone"}, _askers(), V1_11, BOUNDARY, 0)
    assert scope == "undeclared"


def test_scope_proposed_status_means_owner_wants_this_release():
    vep = _vep(160, milestone_status="Proposed for consideration", body=BODY_45)
    scope, _ = fetch_veps_module._compute_scope(
        vep, {"someone"}, _askers(), V1_11, BOUNDARY, 0)
    assert scope == "declared"


def test_scope_shipped_beta_reaching_declared_target_is_out():
    vep = _vep(76, body="**Timeline**:\n\n* [x] Beta\n", target_stage_board="Beta")
    vep.resolved_target_stage = "Beta"
    merged_before_branch = _pr(19902, state="merged",
                               merged_at=datetime(2026, 10, 15, tzinfo=UTC))
    vep.implementation_prs.append(merged_before_branch)
    scope, _ = fetch_veps_module._compute_scope(
        vep, {"someone"}, _askers(), V1_11, BOUNDARY, 0)
    assert scope == "out"


def test_scope_shipped_ga_with_nothing_new_is_out_141():
    merged_before_branch = _pr(18687, state="merged",
                               merged_at=datetime(2026, 10, 15, tzinfo=UTC))
    vep = _vep(141, body=BODY_141, impl_prs=[merged_before_branch])
    scope, evidence = fetch_veps_module._compute_scope(
        vep, {"Barakmor1"}, _askers(), V1_11, BOUNDARY, 0)
    assert scope == "out"
    assert "already shipped" in evidence


def test_scope_shipped_stage_with_open_impl_pr_stays_in_scope():
    merged_before_branch = _pr(18687, state="merged",
                               merged_at=datetime(2026, 10, 15, tzinfo=UTC))
    open_pr = _pr(19901, state="open")
    vep = _vep(141, body=BODY_141, impl_prs=[merged_before_branch, open_pr])
    scope, _ = fetch_veps_module._compute_scope(
        vep, {"Barakmor1"}, _askers(), V1_11, BOUNDARY, 0)
    assert scope != "out"


def test_scope_shipped_stage_with_open_proposal_pr_stays_in_scope():
    merged_before_branch = _pr(18687, state="merged",
                               merged_at=datetime(2026, 10, 15, tzinfo=UTC))
    vep = _vep(141, body=BODY_141, impl_prs=[merged_before_branch])
    scope, _ = fetch_veps_module._compute_scope(
        vep, {"Barakmor1"}, _askers(), V1_11, BOUNDARY, 1)
    assert scope != "out"


def test_scope_shipped_rule_needs_boundary_when_impl_prs_exist():
    merged_unknown_cycle = _pr(18687, state="merged",
                               merged_at=datetime(2026, 11, 15, tzinfo=UTC))
    vep = _vep(141, body=BODY_141, impl_prs=[merged_unknown_cycle])
    scope, _ = fetch_veps_module._compute_scope(
        vep, {"Barakmor1"}, _askers(), V1_11, None, 0)
    assert scope != "out"


def test_scope_this_cycle_graduation_is_not_out():
    # A GA graduation merged after the branch point is this cycle's work.
    merged_this_cycle = _pr(19637, state="merged",
                            merged_at=datetime(2026, 11, 10, tzinfo=UTC),
                            title="Graduate to GA")
    vep = _vep(106, body=BODY_141, impl_prs=[merged_this_cycle])
    scope, _ = fetch_veps_module._compute_scope(
        vep, {"nirdothan"}, _askers(), V1_11, BOUNDARY, 0)
    assert scope != "out"


# --- Target stage resolution --------------------------------------------------

def test_target_stage_resolution_order():
    statement = _comment("noamasu", "2026-11-24T13:09:59Z",
                         "yes, the plan for v1.11 is Beta.")
    # Board field wins over statement and body.
    assert fetch_veps_module._resolve_target_stage("Beta", statement, "Stable") == "Beta"
    # Statement wins over body; GA maps to the board's Stable vocabulary.
    ga_statement = _comment("nirdothan", "2026-11-19T12:04:24Z",
                            "This feature will be GA in 1.11.")
    assert fetch_veps_module._resolve_target_stage("unknown", ga_statement, "Alpha") == "Stable"
    assert fetch_veps_module._resolve_target_stage("unknown", statement, "Stable") == "Beta"
    # Body is the last source.
    assert fetch_veps_module._resolve_target_stage("unknown", None, "Stable") == "Stable"
    assert fetch_veps_module._resolve_target_stage("unknown", None, None) == "unknown"


# --- End to end through fetch_veps_node ---------------------------------------

class _FrozenClock(datetime):
    """Wall clock pinned to the snapshot date, so ping ages and silence
    thresholds in the e2e path do not depend on the run date."""

    @classmethod
    def now(cls, tz=None):
        return NOW


def _issue(number, assignee, state="open"):
    return {
        "number": number,
        "title": f"VEP {number}",
        "state": state,
        "body": BODY_45,
        "labels": ["sig/compute"],
        "assignee": {"login": assignee},
        "author": {"login": assignee},
        "created_at": TS,
        "updated_at": "2026-11-19T13:21:36Z",
    }


def test_fetch_veps_computes_scope_and_ping_end_to_end(monkeypatch):
    monkeypatch.setattr(fetch_veps_module, "datetime", _FrozenClock)
    board = {
        192: _board_item(192, "VEP 192", COMMENTS_192, assignees=("awels",)),
        362: _board_item(362, "VEP 362", COMMENTS_362, assignees=("keinsword",)),
        10: _board_item(10, "VEP 10", COMMENTS_10, assignees=("alaypatel07",)),
    }
    veps = _fetch(monkeypatch, board, issues=[
        _issue(192, "awels"), _issue(362, "keinsword"), _issue(10, "alaypatel07")],
        enhancements_prs=[_open_proposal(192), _open_proposal(362), _open_proposal(10)])

    v192 = veps[192]
    assert v192.scope == "out"
    assert v192.pending_ping is None
    assert [c.author for c in v192.owner_statements] == ["iholder101", "awels"]
    assert v192.owner_silent is False

    v362 = veps[362]
    assert v362.scope == "undeclared"
    assert v362.pending_ping is not None
    assert v362.pending_ping.asked_by == "iholder101"
    assert v362.owner_silent is False  # 9 days, freeze 38 days away
    assert v362.owner_silent_band is None

    v10 = veps[10]
    assert v10.scope == "undeclared"
    assert v10.pending_ping.asked_by == "nirdothan"
    assert v10.resolved_target_stage == "unknown"


def test_fetch_veps_target_stage_from_owner_statement(monkeypatch):
    board = {321: _board_item(321, "VEP 321", COMMENTS_321, assignees=("noamasu",))}
    veps = _fetch(monkeypatch, board, issues=[_issue(321, "noamasu")],
                  enhancements_prs=[_open_proposal(321)])
    assert veps[321].scope == "committed"
    assert veps[321].resolved_target_stage == "Beta"


def test_fetch_veps_handles_board_items_without_comments(monkeypatch):
    # Old index caches carry board items without a comments key.
    item = _board_item(207, "VEP 207", [])
    item.pop("comments")
    board = {207: item}
    veps = _fetch(monkeypatch, board, issues=[_issue(207, "ksimon1")],
                  enhancements_prs=[_open_proposal(207)])
    assert veps[207].owner_statements == []
    assert veps[207].scope == "undeclared"


def test_fetch_veps_board_only_vep_uses_board_labels_and_author(monkeypatch):
    # Tracker absent from the issue index: the board item is the only source.
    item = _board_item(266, "VEP 266", [], assignees=())
    item["labels"] = ["sig/network"]
    item["author"] = "fossedihelm"
    veps = _fetch(monkeypatch, {266: item}, enhancements_prs=[_open_proposal(266)])
    vep = veps[266]
    assert vep.owning_sig == "network"
    assert vep.owner == "fossedihelm"


# --- LLM payload --------------------------------------------------------------

def test_llm_payload_carries_scope_facts_not_raw_comments():
    vep = _vep(192, statements=_statements(COMMENTS_192), owner="awels")
    vep.scope = "out"
    vep.board_fields = {"body": "b", "fields": {"Status": "unset"},
                        "comments": COMMENTS_192, "impl_prs": []}
    payload = analyze_module._vep_llm_payload(vep, "design", None, now=datetime.now(UTC))
    assert payload["scope"] == "out"
    assert payload["owner_statements"][0]["author"] == "iholder101"
    assert "comments" not in payload["board_fields"]


def test_llm_payload_caps_owner_statements():
    vep = _vep(41, owner="someone")
    vep.owner_statements = [
        _comment(f"author{n}", "2026-11-01T00:00:00Z", "x" * 700) for n in range(12)
    ]
    payload = analyze_module._vep_llm_payload(vep, "design", None, now=datetime.now(UTC))
    statements = payload["owner_statements"]
    assert len(statements) == 10
    assert [st["author"] for st in statements] == [f"author{n}" for n in range(2, 12)]
    assert all(len(st["body"]) <= 600 for st in statements)
    assert len(vep.owner_statements) == 12  # the VEP keeps the full list


def test_prompt_caps_silent_owner_at_watch(monkeypatch):
    # The analysis prompt must carry the release team's rule: a silent owner
    # is watch at most, needs_attention only inside the pre-freeze window,
    # and a young pending ping is context only.
    from services.response_models import AnalyzeAttentionResponse

    captured = {}

    def fake_invoke(op_name, batch_context, system_prompt, user_prompt,
                    response_model, use_tools=False):
        captured["system"] = system_prompt
        return AnalyzeAttentionResponse(analyses=[], alerts=[], general_insights=[],
                                        sheets_need_update=False)

    indexed_context = {"release_phase": "design", "release_deadlines": {},
                       "board_veps": {}, "phase_detail": {}, "cycle_start_date": None}
    monkeypatch.setattr(analyze_module, "create_indexed_context",
                        lambda cache_max_age_minutes=60: indexed_context)
    monkeypatch.setattr(analyze_module, "invoke_llm_check", fake_invoke)

    vep = _vep(362, statements=_statements(COMMENTS_362), owner="keinsword")
    analyze_module.analyze_combined_node({"veps": [vep], "last_check_times": {}})

    prompt = captured["system"]
    assert "owner_silent_band" in prompt
    assert 'at most "watch"' in prompt
    assert "never an attention reason by itself" in prompt
