"""A frozen replay (scripts/replay_analyze.py --frozen) never re-indexes live.

Before/after comparisons replay the same state/index fixture days apart, so the
index cache must be used whatever its age, and nothing may reach live GitHub.
The replay clock is likewise pinned: ages and urgency levels measure against
the state cache's saved timestamp (or --now), never the day the replay runs.
"""

import importlib.util
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from services import indexer

_SPEC = importlib.util.spec_from_file_location(
    "replay_analyze", Path(__file__).resolve().parent.parent / "scripts" / "replay_analyze.py"
)
replay = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(replay)


def test_frozen_replay_uses_an_old_index_cache_and_no_live_lookups(tmp_path, monkeypatch):
    # _freeze_index rebinds these module globals. monkeypatch restores them.
    monkeypatch.setattr(indexer, "CACHE_FILE", indexer.CACHE_FILE)
    monkeypatch.setattr(indexer, "fetch_pr_metadata_by_number", indexer.fetch_pr_metadata_by_number)

    def reindex(*args, **kwargs):
        raise AssertionError("frozen replay must not re-index live")

    monkeypatch.setattr(indexer, "index_release_schedule", reindex)
    cache = tmp_path / "index_cache.json"

    assert not replay._freeze_index(cache)

    cache.write_text(json.dumps({
        "cached_at": "2020-01-01T00:00:00+00:00",
        "release_info": {}, "enhancements_readme": "", "issues_index": [],
        "prs_index": [{"number": 1}], "vep_files_index": [],
    }))
    assert replay._freeze_index(cache)
    assert indexer.create_indexed_context(cache_max_age_minutes=math.inf)["prs_index"] == [{"number": 1}]
    assert indexer.fetch_pr_metadata_by_number([18109]) == {}


def _write_state_cache(tmp_path: Path, timestamp: str | None) -> Path:
    cache = {
        "version": "1.0",
        "veps": [{
            "tracking_issue_id": 491, "name": "vep-0491", "title": "t", "owner": "o",
            "owning_sig": "compute", "status": "Tracked", "tracking_issue": None,
            "last_updated": "2026-01-01T00:00:00Z", "created_at": "2026-01-01T00:00:00Z",
            "current_milestone": {"version": "v1.10", "status": "Tracked", "promotion_phase": "Net New",
                                  "exception_phase": "None", "target_stage": "Beta", "all_code_prs_merged": False},
            "compliance": {"template_complete": True, "all_sigs_signed_off": True, "vep_merged": False,
                           "prs_linked": True, "docs_pr_created": True, "labels_valid": True},
            "activity": {"last_activity": "2026-01-01T00:00:00Z", "days_since_update": 1},
        }],
    }
    if timestamp:
        cache["timestamp"] = timestamp
    path = tmp_path / "state_cache.json"
    path.write_text(json.dumps(cache))
    return path


@pytest.mark.parametrize("missing", indexer.INDEX_CACHE_REQUIRED_KEYS)
def test_frozen_replay_exits_when_the_cache_misses_a_required_key(missing, tmp_path, monkeypatch):
    # The indexer would silently re-index from live GitHub on a cache like
    # this, so --frozen must refuse it instead. The state cache carries a
    # real VEP so the exit cannot come from the empty-VEP path instead.
    state_cache = _write_state_cache(tmp_path, "2026-12-17T09:30:00+00:00")
    cache = {"cached_at": "2020-01-01T00:00:00+00:00",
             **{key: [] for key in indexer.INDEX_CACHE_REQUIRED_KEYS}}
    del cache[missing]
    index_cache = tmp_path / "index_cache.json"
    index_cache.write_text(json.dumps(cache))
    monkeypatch.setattr(sys, "argv", ["replay_analyze.py", "--state-cache", str(state_cache),
                                      "--frozen", str(index_cache)])
    assert replay.main() == 1


def _stub_analyze_node(monkeypatch):
    """Capture the state the replay builds. The stub node writes nothing."""
    captured = {}

    def fake_node(state):
        captured.update(state)
        return {"vep_summary_table": [], "veps": []}

    monkeypatch.setattr("nodes.analyze_combined.analyze_combined_node", fake_node)
    # The replay's batch-timing wrapper rebinds invoke_llm_check and never
    # removes it, which would leak into the rest of the session. The stub
    # node never calls the LLM, so there are no batches to time.
    monkeypatch.setattr(replay, "_collect_batch_timings", list)
    return captured


@pytest.mark.parametrize("now_arg, expected", [
    pytest.param(None, datetime(2026, 12, 17, 9, 30, tzinfo=UTC),
                 id="default: the state cache's timestamp"),
    pytest.param("2026-12-01", datetime(2026, 12, 1, tzinfo=UTC),
                 id="--now date-only means 00:00 UTC"),
    pytest.param("2026-12-17T11:30:00+02:00", datetime(2026, 12, 17, 9, 30, tzinfo=UTC),
                 id="--now with an offset converts to UTC"),
])
def test_replay_pins_the_analysis_clock(now_arg, expected, tmp_path, monkeypatch):
    state_cache = _write_state_cache(tmp_path, "2026-12-17T09:30:00+00:00")
    captured = _stub_analyze_node(monkeypatch)

    argv = ["replay_analyze.py", "--state-cache", str(state_cache),
            "--out", str(tmp_path / "out.json"),
            "--board-fields", str(tmp_path / "board_fields.json")]
    if now_arg:
        argv += ["--now", now_arg]
    monkeypatch.setattr(sys, "argv", argv)

    assert replay.main() == 0
    assert captured["analysis_now"] == expected


def test_replay_without_a_cache_timestamp_or_now_exits(tmp_path, monkeypatch):
    state_cache = _write_state_cache(tmp_path, None)

    def unreachable(state):
        raise AssertionError("the analysis node must not run without a clock")

    monkeypatch.setattr("nodes.analyze_combined.analyze_combined_node", unreachable)
    monkeypatch.setattr(sys, "argv", ["replay_analyze.py", "--state-cache", str(state_cache),
                                      "--out", str(tmp_path / "out.json"),
                                      "--board-fields", str(tmp_path / "board_fields.json")])

    assert replay.main() == 1
