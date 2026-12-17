"""Regression test: impl-PR reconciliation must not double-list a PR across VEPs.

Bug: nodes/fetch_veps.py built each VEP's implementation_prs straight from its
own board_vep["impl_prs"] (parsed per-issue-body) with no cross-issue
reconciliation, so the same impl PR could land on two different VEPs (e.g.
PR #18750 on both VEP 25 and VEP 416, whose issue body also happens to link
it). The fix wires nodes/fetch_veps.py to the same
services.attribution.resolve_impl_pr_ownership reconciliation the clean
alert/board summary table already used, so each PR resolves to exactly one
owning VEP.
"""

from types import SimpleNamespace

import pytest

import nodes.fetch_veps as fetch_veps_module
import services.graphql_client as graphql_module
import services.indexer as indexer_module

TS = "2026-01-01T00:00:00+00:00"


def _issue(number, title, body):
    return {
        "number": number,
        "title": title,
        "state": "open",
        "body": body,
        "labels": [],
        "assignee": None,
        "author": {"login": "someone"},
        "created_at": TS,
        "updated_at": TS,
    }


def _board_item(title, impl_pr_numbers, body=None, status="Tracked"):
    return {
        "title": title,
        "state": "open",
        "body": body,
        "impl_prs": [
            {"number": n, "url": f"https://github.com/kubevirt/kubevirt/pull/{n}"}
            for n in impl_pr_numbers
        ],
        "fields": {"Status": status},
        "assignees": [],
        "labels": [],
    }


def _pr(number, vep_issue_number):
    url = f"https://github.com/kubevirt/kubevirt/pull/{number}"
    return {
        "number": number,
        "vep_issue_number": vep_issue_number,
        "state": "open",
        "merged": False,
        "base_ref": "main",
        "title": f"Impl PR #{number}",
        "url": url,
        "html_url": url,
        "created_at": TS,
        "updated_at": TS,
        "author": "someone",
    }


def _indexed_context():
    return {
        "current_release": "v1.10",
        # VEP 416's issue body enumerates PR #18750 too, even though the PR's
        # own self-ref (in prs_index) points at VEP 25.
        "board_veps": {
            25: _board_item("VEP 25: Foo", [18750]),
            416: _board_item("VEP 25.2: Bar", [18750]),
        },
        "issues_index": [
            _issue(25, "VEP 25: Foo", "no enumeration here"),
            _issue(416, "VEP 25.2: Bar", "https://github.com/kubevirt/kubevirt/pull/18750"),
        ],
        "vep_files_index": [],
        "enhancements_prs": [],
        "prs_index": [_pr(18750, vep_issue_number=25)],
    }


def _by_tracking_id(veps, tracking_id):
    return next(v for v in veps if v.tracking_issue_id == tracking_id)


def test_impl_pr_attributed_to_single_vep(monkeypatch):
    monkeypatch.setattr(fetch_veps_module, "create_indexed_context", lambda cache_max_age_minutes=60: _indexed_context())

    result = fetch_veps_module.fetch_veps_node({})
    veps = result["veps"]

    vep_25 = _by_tracking_id(veps, 25)
    vep_416 = _by_tracking_id(veps, 416)

    assert {pr.number for pr in vep_25.implementation_prs} == {18750}
    assert {pr.number for pr in vep_416.implementation_prs} == set()


@pytest.mark.parametrize("board_key", [int, str], ids=["int-keys", "str-keys"])
def test_reconciliation_tracker_body_comes_from_the_board_query(monkeypatch, board_key):
    """Reconciliation reads tracker bodies from the board query, with the
    issue index as fallback. When the issue index has lost an entry (the
    historical "No issue found" case), the board body must still drive
    ownership: a PR enumerated by two board VEPs with no self-ref stays
    unassigned (ambiguous) instead of being quietly awarded to the one VEP
    whose issue-index body happened to survive. Board keys arrive as int in
    memory and as str after a JSON index-cache round-trip - both must work.
    """
    def _context():
        return {
            "current_release": "v1.10",
            # Both board bodies enumerate the PR.
            "board_veps": {
                board_key(25): _board_item("VEP 25: Foo", [18750], body="Impl PRs: https://github.com/kubevirt/kubevirt/pull/18750"),
                board_key(416): _board_item("VEP 25.2: Bar", [18750], body="Impl PRs: https://github.com/kubevirt/kubevirt/pull/18750"),
            },
            # The issue index lost 416's entry; only 25's body enumerates.
            "issues_index": [
                _issue(25, "VEP 25: Foo", "https://github.com/kubevirt/kubevirt/pull/18750"),
            ],
            "vep_files_index": [],
            "enhancements_prs": [],
            "prs_index": [_pr(18750, vep_issue_number=None)],
        }

    monkeypatch.setattr(fetch_veps_module, "create_indexed_context",
                        lambda cache_max_age_minutes=60: _context())

    result = fetch_veps_module.fetch_veps_node({})

    vep_25 = _by_tracking_id(result["veps"], 25)
    vep_416 = _by_tracking_id(result["veps"], 416)

    # Ambiguous enumeration with no self-ref: assigned to neither VEP.
    assert {pr.number for pr in vep_25.implementation_prs} == set()
    assert {pr.number for pr in vep_416.implementation_prs} == set()


def _single_tracker_context(board_key, pr):
    return {
        "current_release": "v1.11",
        "board_veps": {board_key(4242): _board_item("VEP 4242: Foo", [])},
        "issues_index": [_issue(4242, "VEP 4242: Foo", "no PR list here")],
        "vep_files_index": [],
        "enhancements_prs": [],
        "prs_index": [pr],
    }


def test_vep_mention_alone_does_not_attribute_an_impl_pr(monkeypatch):
    """A kubevirt PR that only mentions the VEP in its title (no tracker
    declaration, not listed by the tracker) is not the VEP's implementation:
    the attribution layer's PR sets are the only PR facts."""
    mention = _pr(424500, vep_issue_number=None)
    mention["title"] = "vep-4242: unrelated cleanup"
    context = _single_tracker_context(int, mention)
    monkeypatch.setattr(fetch_veps_module, "create_indexed_context",
                        lambda cache_max_age_minutes=60: context)

    result = fetch_veps_module.fetch_veps_node({})

    assert {pr.number for pr in _by_tracking_id(result["veps"], 4242).implementation_prs} == set()


@pytest.mark.parametrize("board_key", [int, str], ids=["int-keys", "str-keys"])
def test_self_declared_impl_pr_attributed_for_any_board_key_type(monkeypatch, board_key):
    """A PR declaring its tracker belongs to the VEP whether the board keys
    are int (a freshly built index) or str (the JSON index-cache round-trip
    every cached cycle reads)."""
    context = _single_tracker_context(board_key, _pr(424501, vep_issue_number=4242))
    monkeypatch.setattr(fetch_veps_module, "create_indexed_context",
                        lambda cache_max_age_minutes=60: context)

    result = fetch_veps_module.fetch_veps_node({})

    assert {pr.number for pr in _by_tracking_id(result["veps"], 4242).implementation_prs} == {424501}


def _pr_with_candidates(number, vep_issue_number, candidates):
    pr = _pr(number, vep_issue_number)
    pr["vep_issue_candidates"] = candidates
    return pr


def _board_index(monkeypatch, tracker_id, title, body):
    """Run the real board indexing over one tracker body, GraphQL faked."""
    item = {
        "item_id": "PVTI_item",
        "title": title,
        "url": f"https://github.com/kubevirt/enhancements/issues/{tracker_id}",
        "state": "OPEN",
        "body": body,
        "fields": {"Status": "Tracked"},
    }
    monkeypatch.setattr(indexer_module, "_find_active_release_project", lambda version: 23)
    monkeypatch.setattr(graphql_module, "get_veps_from_project_board",
                        lambda project_number: {tracker_id: item})
    return indexer_module.index_project_board_items("v1.11")


def test_post_ga_cleanup_pr_not_added_to_state(monkeypatch):
    """Real VEP 118 / kubevirt/kubevirt#18715: the tracker lists the PR only
    under a "Post GA ... remove:" line. The board-side impl-PR parse is
    section-aware, so the PR never enters the VEP's state."""
    body = (
        "* [] Post GA ()\n"
        "    * [] Once it is safe remove all noop init containers and old workaround code.\n"
        "    * remove: https://github.com/kubevirt/kubevirt/pull/18715\n"
    )
    board_veps = _board_index(monkeypatch, 118, "VEP 118: Foo", body)
    # The legacy keyword parse would have picked #18715 out of the remove line.
    assert [p["number"] for p in board_veps[118]["impl_prs"]] == []

    def _context():
        return {
            "current_release": "v1.10",
            "board_veps": board_veps,
            "issues_index": [_issue(118, "VEP 118: Foo", body)],
            "vep_files_index": [],
            "enhancements_prs": [],
            "prs_index": [_pr(18715, vep_issue_number=None)],
        }

    monkeypatch.setattr(fetch_veps_module, "create_indexed_context",
                        lambda cache_max_age_minutes=60: _context())
    result = fetch_veps_module.fetch_veps_node({})
    vep_118 = _by_tracking_id(result["veps"], 118)
    assert {pr.number for pr in vep_118.implementation_prs} == set()


def test_off_board_declaring_pr_dropped_from_state(monkeypatch):
    """Real VEP 371 / kubevirt/kubevirt#18727: the PR declares tracker 349 (a
    real issue, not on this board) while board tracker 371 lists it. The PR
    is related to 371, never owned by it, so reconciliation drops it."""

    def _context():
        return {
            "current_release": "v1.10",
            "board_veps": {
                371: _board_item(
                    "VEP 371: Bar", [18727],
                    body="Code PRs: https://github.com/kubevirt/kubevirt/pull/18727"),
            },
            "issues_index": [
                _issue(371, "VEP 371: Bar",
                       "Code PRs: https://github.com/kubevirt/kubevirt/pull/18727"),
                _issue(349, "VEP 349: Other", "no PRs"),
            ],
            "vep_files_index": [],
            "enhancements_prs": [],
            "prs_index": [_pr_with_candidates(18727, 349, [349])],
        }

    monkeypatch.setattr(fetch_veps_module, "create_indexed_context",
                        lambda cache_max_age_minutes=60: _context())
    result = fetch_veps_module.fetch_veps_node({})
    vep_371 = _by_tracking_id(result["veps"], 371)
    assert {pr.number for pr in vep_371.implementation_prs} == set()


def test_tracker_listed_proposal_pr_added_to_state(monkeypatch):
    """Real VEP 416 / enh#527: the proposal PR declares nothing, the tracker
    lists it under its Alpha VEP PRs. The state's enhancement_prs must agree
    with the summary table: 416 gets 527, and the pre-cycle merged 417 does
    not reach the state (it is not a current-cycle proposal)."""

    def _context():
        return {
            "current_release": "v1.10",
            "cycle_start_date": "2026-06-24",
            "board_veps": {
                416: _board_item(
                    "VEP 416: Bar", [],
                    body=(
                        "* [X] Alpha\n"
                        "  * [X] VEP PRs:\n"
                        "    * https://github.com/kubevirt/enhancements/pull/417\n"
                        "    * https://github.com/kubevirt/enhancements/pull/527\n"
                    )),
            },
            "issues_index": [
                _issue(416, "VEP 416: Bar",
                       "* [X] Alpha\n  * [X] VEP PRs:\n"
                       "    * https://github.com/kubevirt/enhancements/pull/417\n"
                       "    * https://github.com/kubevirt/enhancements/pull/527\n"),
            ],
            "vep_files_index": [],
            "enhancements_prs": [
                {"number": 527, "vep_issue_number": None, "state": "open",
                 "merged_at": None, "url": "https://github.com/kubevirt/enhancements/pull/527",
                 "title": "Update VEP target version"},
                {"number": 417, "vep_issue_number": None, "state": "closed",
                 "merged_at": "2026-01-02T00:00:00Z",
                 "url": "https://github.com/kubevirt/enhancements/pull/417",
                 "title": "Auto provision backup PVCs"},
            ],
            "prs_index": [],
        }

    monkeypatch.setattr(fetch_veps_module, "create_indexed_context",
                        lambda cache_max_age_minutes=60: _context())
    result = fetch_veps_module.fetch_veps_node({})
    vep_416 = _by_tracking_id(result["veps"], 416)
    assert {pr.number for pr in vep_416.enhancement_prs} == {527}


def test_previous_attention_threaded_onto_rebuilt_veps():
    """The previous cycle's computed level and LLM move survive the fetch
    rebuild as code-only memory for the move-hysteresis check."""
    from types import SimpleNamespace

    def _existing(vep_id, computed, move):
        return SimpleNamespace(tracking_issue_id=vep_id,
                               analysis={"attention": {
                                   "attention_level": "watch",
                                   "computed_level": computed,
                                   "level_move": move,
                               }})

    existing = [
        _existing(7031, "watch", {"direction": 1, "reason_code": "CONTESTED", "applied": True}),
        _existing(7032, "ok", None),
        SimpleNamespace(tracking_issue_id=7033, analysis={}),  # nothing computed yet
    ]
    rebuilt = [
        SimpleNamespace(tracking_issue_id=7031, analysis={}),
        SimpleNamespace(tracking_issue_id=7032, analysis={}),
        SimpleNamespace(tracking_issue_id=7033, analysis={}),
        SimpleNamespace(tracking_issue_id=7034, analysis={}),  # new on the board
    ]

    fetch_veps_module._carry_previous_attention(existing, rebuilt)

    assert rebuilt[0].analysis["previous_attention"] == {
        "computed_level": "watch",
        "level_move": {"direction": 1, "reason_code": "CONTESTED", "applied": True},
    }
    assert rebuilt[1].analysis["previous_attention"] == {"computed_level": "ok", "level_move": None}
    assert rebuilt[2].analysis == {}
    assert rebuilt[3].analysis == {}


# --- Membership drop ---------------------------------------------------------

def _drop_candidate(vep_id, status, enhancement_states=()):
    """A minimal VEP carrying only the fields the membership drop reads."""
    return SimpleNamespace(
        tracking_issue_id=vep_id,
        name=f"vep-{vep_id:04d}",
        current_milestone=SimpleNamespace(status=status),
        enhancement_prs=[SimpleNamespace(state=state) for state in enhancement_states],
    )


@pytest.mark.parametrize("status, enhancement_states, dropped", [
    pytest.param("unset", [], True, id="no Status and no VEP PR"),
    pytest.param("unset", ["open"], False, id="open VEP PR"),
    pytest.param("unset", ["merged"], False, id="merged VEP PR"),
    pytest.param("Tracked", [], False, id="a Status"),
])
def test_membership_drop_table(status, enhancement_states, dropped):
    vep = _drop_candidate(7040, status, enhancement_states)

    kept = fetch_veps_module._drop_veps_without_cycle_membership([vep], True)

    assert (vep in kept) is not dropped


def test_membership_drop_skipped_on_incomplete_index():
    vep = _drop_candidate(7041, "unset", [])

    kept = fetch_veps_module._drop_veps_without_cycle_membership([vep], False)

    assert kept == [vep]


def test_unrecognized_status_counts_as_unset_for_the_drop(monkeypatch):
    """A Status string the release workflow does not define normalizes to
    unset at discovery, so the item is dropped like an empty one - while its
    triage ask still reaches the hygiene digest."""
    def _context():
        return {
            "current_release": "v1.10",
            "board_veps": {7042: _board_item("VEP 7042: Foo", [], status="Bogus")},
            "issues_index": [],
            "vep_files_index": [],
            "enhancements_prs": [],
            "prs_index": [],
        }

    monkeypatch.setattr(fetch_veps_module, "create_indexed_context",
                        lambda cache_max_age_minutes=60: _context())
    result = fetch_veps_module.fetch_veps_node({})

    assert 7042 not in {vep.tracking_issue_id for vep in result["veps"]}
    assert result["board_hygiene"] == [
        ("VEP 7042: owner to confirm v1.10 or drop it (no owner statement, "
         "committed Status or body target names this release)")]
