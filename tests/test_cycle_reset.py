"""Regression test: alerts and general_insights must reset every cycle.

Bug: continuous mode runs every cycle on one long-lived graph state, and
both fields used an append-only reducer, so nothing ever cleared them.
Alerts accumulated across cycles - a prod cycle that generated 28 alerts
fed 1162 into the summary and notifications - and stale alerts kept
escalating as persistent. A --use-state-cache restart restored the whole
accumulated list from the cache on top.
"""

import json

from langgraph.graph import END, StateGraph

import nodes.fetch_veps as fetch_veps_module
from main import load_state_cache
from nodes.fetch_veps import fetch_veps_node
from state import VEPState


def _indexed_context(index_completeness):
    return {
        "current_release": "v1.10",
        "board_veps": {},
        "issues_index": [],
        "vep_files_index": [],
        "enhancements_prs": [],
        "prs_index": [],
        "index_completeness": index_completeness,
    }


def test_graph_cycles_reset_alerts_and_insights(monkeypatch):
    contexts = [
        _indexed_context(["kubevirt/enhancements issues: indexed 1 of 200"]),
        _indexed_context(["kubevirt/enhancements issues: indexed 1 of 200"]),
        _indexed_context([]),
    ]
    monkeypatch.setattr(
        fetch_veps_module, "create_indexed_context",
        lambda cache_max_age_minutes=60: contexts.pop(0),
    )

    analysis_outputs = [
        {"alerts": [{"subject": "analysis", "cycle": 1}], "general_insights": ["insight 1"]},
        {"alerts": [{"subject": "analysis", "cycle": 2}], "general_insights": ["insight 2"]},
        {"alerts": [], "general_insights": []},
    ]

    def stub_analyze(state):
        return analysis_outputs.pop(0)

    workflow = StateGraph(VEPState)
    workflow.add_node("fetch_veps", fetch_veps_node)
    workflow.add_node("analyze_combined", stub_analyze)
    workflow.set_entry_point("fetch_veps")
    workflow.add_edge("fetch_veps", "analyze_combined")
    workflow.add_edge("analyze_combined", END)
    graph = workflow.compile()

    # Re-invoking with the previous state stands in for the scheduler loop's next cycle.
    state = graph.invoke({})
    state = graph.invoke(state)

    alerts = state["alerts"]
    assert len(alerts) == 2
    index_alert, analysis_alert = alerts
    assert index_alert["subject"] == "index_incomplete"
    assert analysis_alert == {"subject": "analysis", "cycle": 2}
    assert state["general_insights"] == ["insight 2"]

    # A cycle whose fetch and analysis emit nothing must clear both lists.
    state = graph.invoke(state)
    assert state["alerts"] == []
    assert state["general_insights"] == []


def test_state_cache_restart_does_not_restore_alerts(tmp_path):
    cache_file = tmp_path / "state_cache.json"
    cache_file.write_text(json.dumps({
        "version": "1.0",
        "timestamp": "2026-12-20T17:00:00+00:00",
        "veps": [],
        "general_insights": ["cached insight"],
        "alerts": [{"subject": "stale alert"}],
    }))

    cached = load_state_cache(cache_file)

    assert cached is not None
    assert cached["general_insights"] == ["cached insight"]
    assert "alerts" not in cached
