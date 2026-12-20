"""Regression tests: the analysis inputs carry real values, never guesses.

Bugs found in the v1.11 board audit:
- Agent-owned board fields (Agent Comment, Impl PRs, ...) were regex-parsed
  for PR references and kept as implementation PRs, and the agent's previous
  urgency/comment went back into the analysis input.
- An empty board Status became "Tracked", an empty Target Stage "Alpha".
- A tracker missing from the issue index read the wrong board keys and was
  reported as open and unlabelled.
- VEPs were named from their title, so tracker #525 "VEP 519: ..." became
  vep-0519.
- Every PR handed to the analysis LLM carried never-set review booleans.
- A closed tracking issue was reported as a merged proposal.
"""

import nodes.analyze_combined as analyze_module
import nodes.fetch_veps as fetch_veps_module
import services.graphql_client as graphql_module
import services.indexer as indexer_module
from services.response_models import AnalyzeAttentionResponse
from state import VEPCompliance

TS = "2026-11-01T00:00:00+00:00"
AGENT_FIELDS = {"Agent Urgency", "Agent Comment", "Proposal PRs", "Impl PRs"}


def _kv_url(number):
    return f"https://github.com/kubevirt/kubevirt/pull/{number}"


def _issue(number, title, state="open"):
    return {
        "number": number,
        "title": title,
        "state": state,
        "body": "",
        "labels": ["kind/tracker", "sig/compute"],
        "assignee": None,
        "author": None,
        "created_at": TS,
        "updated_at": TS,
    }


def _board_item(title, fields, state="OPEN"):
    return {
        "item_id": "PVTI_item",
        "title": title,
        "url": "https://github.com/kubevirt/enhancements/issues/1",
        "state": state,
        "body": "",
        "fields": fields,
    }


def _kv_pr(number, vep_issue_number=None, labels=()):
    return {
        "number": number,
        "vep_issue_number": vep_issue_number,
        "state": "open",
        "merged": False,
        "base_ref": "main",
        "title": f"Impl PR #{number}",
        "url": _kv_url(number),
        "html_url": _kv_url(number),
        "created_at": TS,
        "updated_at": TS,
        "author": "dev",
        "labels": list(labels),
    }


def _open_proposal(vep):
    """A current-cycle proposal PR: a board item with no Status stays a
    cycle member only with one (fetch drops the rest)."""
    url = f"https://github.com/kubevirt/enhancements/pull/{420000 + vep}"
    return {
        "number": 420000 + vep, "title": f"VEP {vep}: design", "state": "open",
        "merged": False, "merged_at": None, "url": url, "html_url": url,
        "created_at": TS, "updated_at": TS, "vep_issue_number": vep,
        "conversation": {},
    }


def _fetch(monkeypatch, board_veps, issues=(), prs=(), enhancements_prs=()):
    """Run fetch_veps_node over a fake indexed context, return VEPs by tracker id."""
    context = {
        "current_release": "v1.11",
        "board_veps": board_veps,
        "issues_index": list(issues),
        "vep_files_index": [],
        "enhancements_prs": list(enhancements_prs),
        "prs_index": list(prs),
    }
    monkeypatch.setattr(fetch_veps_module, "create_indexed_context",
                        lambda cache_max_age_minutes=60: context)
    veps = fetch_veps_module.fetch_veps_node({})["veps"]
    return {vep.tracking_issue_id: vep for vep in veps}


def test_agent_owned_board_fields_are_not_read_back(monkeypatch):
    # The agent wrote the four agent fields itself last cycle. Notes is human-owned.
    fields = {
        "Status": "Tracked",
        "Agent Urgency": "RED",
        "Agent Comment": "Waiting on impl PR #19903 review.",
        "Impl PRs": _kv_url(18000),
        "Proposal PRs": "https://github.com/kubevirt/enhancements/pull/500",
        "Notes": "Implementation: " + _kv_url(17000),
    }
    monkeypatch.setattr(indexer_module, "_find_active_release_project", lambda version: 23)
    monkeypatch.setattr(graphql_module, "get_veps_from_project_board",
                        lambda project_number: {489: _board_item("VEP 489: Foo", fields)})
    board_veps = indexer_module.index_project_board_items("v1.11")

    vep = _fetch(monkeypatch, board_veps, issues=[_issue(489, "VEP 489: Foo")],
                 prs=[_kv_pr(19903), _kv_pr(18000), _kv_pr(17000)])[489]

    assert [pr.number for pr in vep.implementation_prs] == [17000]
    assert not AGENT_FIELDS & set(vep.board_fields["fields"])


def test_release_board_pin_used_when_discovery_misses(monkeypatch):
    # Title-based discovery can miss (renamed board or GraphQL error);
    # the config pin must then supply the current release's board, or
    # every VEP loses its board fields.
    fetched = {}
    monkeypatch.setattr(indexer_module, "_find_active_release_project", lambda version: None)

    def fake_fetch(project_number):
        fetched["board"] = project_number
        return {489: _board_item("VEP 489: Foo", {"Status": "Tracked"})}

    monkeypatch.setattr(graphql_module, "get_veps_from_project_board", fake_fetch)
    board_veps = indexer_module.index_project_board_items("v1.11")

    assert fetched.get("board") == 23
    assert 489 in board_veps


def test_empty_board_fields_stay_unset(monkeypatch):
    board = {161: _board_item("VEP 161: Foo", {})}

    vep = _fetch(monkeypatch, board, issues=[_issue(161, "VEP 161: Foo")],
                 enhancements_prs=[_open_proposal(161)])[161]

    milestone = vep.current_milestone
    assert (milestone.status, milestone.target_stage, milestone.promotion_phase) == (
        "unset", "unknown", "unknown")


def test_board_only_vep_takes_state_and_labels_from_board(monkeypatch):
    # Tracker absent from the issue index: the board item is the only source.
    board = {129: _board_item("VEP 129: Foo", {"Labels": ["kind/tracker", "sig/compute"]},
                              state="CLOSED")}

    vep = _fetch(monkeypatch, board, enhancements_prs=[_open_proposal(129)])[129]

    assert (vep.status, vep.owning_sig, vep.compliance.labels_valid) == ("closed", "compute", True)


def test_vep_named_by_tracking_issue_number(monkeypatch):
    title = "VEP 519: Split KubeVirt into a VM API and a VM runtime layer"
    board = {525: _board_item(title, {"Status": "Proposed for consideration"})}

    vep = _fetch(monkeypatch, board, issues=[_issue(525, title)])[525]

    assert vep.name == "vep-0525"


def test_llm_payload_carries_no_unmeasured_values(monkeypatch):
    proposal_url = "https://github.com/kubevirt/enhancements/pull/500"
    proposal = {
        "number": 500, "title": "VEP 10: design", "state": "open", "merged": False,
        "merged_at": None, "url": proposal_url, "html_url": proposal_url,
        "created_at": TS, "updated_at": TS, "vep_issue_number": 10, "conversation": {},
    }
    veps = _fetch(monkeypatch, {10: _board_item("VEP 10: Foo", {"Status": "Tracked"})},
                  issues=[_issue(10, "VEP 10: Foo")],
                  prs=[_kv_pr(18000, vep_issue_number=10, labels=["lgtm", "approved"])],
                  enhancements_prs=[proposal])

    captured = {}

    def fake_invoke(op_name, batch_context, system_prompt, user_prompt, response_model, use_tools=False):
        captured["vep"] = batch_context["veps"][0]
        return AnalyzeAttentionResponse(analyses=[], alerts=[], general_insights=[],
                                        sheets_need_update=False)

    indexed_context = {"release_phase": "development", "release_deadlines": {},
                       "board_veps": {}, "phase_detail": {}, "cycle_start_date": None}
    monkeypatch.setattr(analyze_module, "create_indexed_context",
                        lambda cache_max_age_minutes=60: indexed_context)
    monkeypatch.setattr(analyze_module, "invoke_llm_check", fake_invoke)
    analyze_module.analyze_combined_node({"veps": list(veps.values()), "last_check_times": {}})

    payload = captured["vep"]
    prs = payload["implementation_prs"] + payload["enhancement_prs"]
    assert [pr["number"] for pr in prs] == [18000, 500]
    never_set = {"has_lgtm", "has_approve", "on_hold", "review_count", "merged"}
    assert [never_set & pr.keys() for pr in prs] == [set(), set()]
    fixed = {"template_complete", "all_sigs_signed_off", "docs_pr_created"}
    assert not fixed & payload["compliance"].keys()


def test_closed_tracker_is_not_reported_as_merged_proposal(monkeypatch):
    board = {17: _board_item("VEP 17: Foo", {"Status": "Tracked"}, state="CLOSED")}
    vep = _fetch(monkeypatch, board, issues=[_issue(17, "VEP 17: Foo", state="closed")])[17]

    attention = analyze_module.compute_urgency(vep, "design", {})

    assert attention["attention_level"] == "ok"
    assert [r["text"] for r in attention["attention_reasons"]] == ["Out of scope for this release."]


def test_state_cache_written_before_tracker_rename_still_loads():
    # State caches from before the rename store the tracker-closed fact as
    # vep_merged, alongside keys this model no longer has.
    legacy = {
        "template_complete": True, "all_sigs_signed_off": False,
        "vep_merged": True, "prs_linked": True,
        "docs_pr_created": False, "labels_valid": True,
    }

    compliance = VEPCompliance(**legacy)

    assert (compliance.tracker_closed, compliance.prs_linked,
            compliance.labels_valid) == (True, True, True)
