"""Replay analyze_combined against a cached state - LLM tuning harness.

Loads a state cache (default: the subset cache written by --veps runs),
strips each VEP's analysis so attention is recomputed from scratch, runs
analyze_combined_node directly (no graph, no scheduler, no board/sheets/
notification writes), and prints a per-VEP table plus wall time per batch.
Results are also written to --out as JSON, and the would-be board fields to
--board-fields (the agent's output/board_fields.json format, for eval/grade.py).

Model, thinking level, and timeout come from the usual configuration
(HEAVY_MODEL, HEAVY_THINKING_LEVEL, LLM_TIMEOUT_HEAVY env vars; the
analyze_combined node is on the heavy tier). This script adds no overrides.

Without --frozen the index cache is rebuilt from live GitHub once it is older
than 240 minutes. --frozen replays a fixed state/index pair at any age instead.

The analysis clock is pinned: ages, urgency levels and the prompt's "today"
measure against the state cache's saved timestamp (or --now), so replaying
the same cache on different days computes identical urgency levels before
the LLM step. --frozen is the reproducibility precondition - without it a
stale index cache rebuilds from live GitHub and impl PRs the index lacks
get live state lookups.

Usage (inside the container, from /workspace):
    python3 scripts/replay_analyze.py
    python3 scripts/replay_analyze.py --state-cache cache/state_cache.json --veps 491,465 --out output/replay.json
    python3 scripts/replay_analyze.py --state-cache cache/state_cache_subset.json --frozen cache/index_cache.json
    python3 scripts/replay_analyze.py --state-cache cache/state_cache_subset.json --frozen cache/index_cache.json --now 2026-12-17T06:00:00Z
"""

import argparse
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

# Make the repo root importable when invoked as "python3 scripts/replay_analyze.py"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from main import load_state_cache
from services import indexer
from services.utils import log


def iso_timestamp(value: str) -> datetime:
    """Parse an ISO 8601 timestamp. Naive input means UTC, not the host zone."""
    parsed = datetime.fromisoformat(value)
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def _filter_veps(veps, tokens: list[str]) -> list:
    """Keep VEPs whose tracking issue number or name matches a token."""
    keep: set[str] = {t.strip().lower() for t in tokens if t.strip()}
    if not keep:
        return veps
    return [
        vep for vep in veps
        if str(vep.tracking_issue_id) in keep or vep.name.lower() in keep
    ]


def _freeze_index(index_cache: Path) -> bool:
    """Pin the indexer to index_cache at any age and cut its live GitHub lookups.

    Returns False when the cache cannot be loaded or lacks any key the indexer
    requires, since the indexer would then rebuild the index from live GitHub.
    """
    cached = indexer._load_cached_index(index_cache, math.inf)
    if cached is None or any(key not in cached for key in indexer.INDEX_CACHE_REQUIRED_KEYS):
        return False
    indexer.CACHE_FILE = index_cache
    # Impl PRs that a tracker lists but the index lacks get their state from a
    # live lookup. Frozen, they get none and are dropped as unverifiable.
    indexer.fetch_pr_metadata_by_number = lambda pr_numbers, **_kwargs: {}
    return True


def _collect_batch_timings():
    """Wrap analyze_combined's LLM call to record wall time per batch."""
    import nodes.analyze_combined as analyze_module

    timings: list[float] = []
    original = analyze_module.invoke_llm_check

    def timed_invoke(*args, **kwargs):
        start = time.monotonic()
        try:
            return original(*args, **kwargs)
        finally:
            timings.append(time.monotonic() - start)

    analyze_module.invoke_llm_check = timed_invoke
    return timings


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Replay analyze_combined on a cached state (no external writes)"
    )
    parser.add_argument(
        "--state-cache", type=Path, default=Path("cache/state_cache_subset.json"),
        help="State cache file to load (default: cache/state_cache_subset.json)"
    )
    parser.add_argument(
        "--veps", type=str, default=None,
        help="Optional comma-separated VEP numbers/names to keep (e.g. '491,vep-0465')"
    )
    parser.add_argument(
        "--out", type=Path, default=Path("output/replay_analyze.json"),
        help="JSON output path (default: output/replay_analyze.json)"
    )
    parser.add_argument(
        "--board-fields", type=Path, default=Path("output/board_fields.json"),
        help="Board fields output path, gradeable with eval/grade.py (default: output/board_fields.json)"
    )
    parser.add_argument(
        "--frozen", nargs="?", const=indexer.CACHE_FILE, type=Path, metavar="INDEX_CACHE",
        help="Never use live GitHub: replay on INDEX_CACHE (default: cache/index_cache.json) whatever "
             "its age, exit if it cannot be loaded, and skip the live state lookup for impl PRs "
             "missing from the index"
    )
    parser.add_argument(
        "--now", type=iso_timestamp, default=None, metavar="TIMESTAMP",
        help="Pin the analysis clock, ISO 8601 (a date-only value means 00:00 UTC). "
             "Default: the state cache's saved timestamp"
    )
    args = parser.parse_args()

    from nodes.analyze_combined import analyze_combined_node
    from nodes.snapshot import write_board_fields

    cached = load_state_cache(args.state_cache)
    if not cached:
        log(f"No valid state cache at {args.state_cache}", node="replay_analyze", level="ERROR")
        return 1

    index_cache_minutes = 240
    if args.frozen:
        if not _freeze_index(args.frozen):
            log(f"--frozen: cannot load index cache {args.frozen}", node="replay_analyze", level="ERROR")
            return 1
        index_cache_minutes = math.inf
        log(f"Frozen replay on index cache {args.frozen}", node="replay_analyze")

    veps = cached.get("veps", [])
    if args.veps:
        tokens = args.veps.split(",")
        veps = _filter_veps(veps, tokens)
        log(f"VEP filter: kept {len(veps)} VEP(s) ({', '.join(t.strip() for t in tokens if t.strip())})",
            node="replay_analyze")
    if not veps:
        log("No VEPs to analyze", node="replay_analyze", level="ERROR")
        return 1

    # Strip existing analysis (including _deterministic_attention) so
    # attention is fully recomputed.
    for vep in veps:
        vep.analysis = {}

    if args.now is not None:
        analysis_now = args.now
        clock_source = "--now"
    else:
        cache_timestamp = cached.get("timestamp")
        if not cache_timestamp:
            log("State cache has no timestamp and no --now was given, cannot pin the replay clock",
                node="replay_analyze", level="ERROR")
            return 1
        analysis_now = iso_timestamp(cache_timestamp)
        clock_source = "the state cache's timestamp"
    log(f"Replay clock pinned to {analysis_now.isoformat()} (from {clock_source})", node="replay_analyze")

    log(f"Replaying analyze_combined on {len(veps)} VEP(s) from {args.state_cache}", node="replay_analyze")

    state = {
        "veps": veps,
        "release_schedule": cached.get("release_schedule"),
        "current_release": cached.get("current_release"),
        "general_insights": [],
        "alerts": [],
        # Generous index-cache age: replay should reuse the index written by
        # the paired fetch run (same data for every replayed config) instead
        # of rebuilding it against live GitHub, which would need credentials
        # and shift the prompts between replay runs. Unbounded when frozen.
        "index_cache_minutes": index_cache_minutes,
        "mock_analyzed_combined": False,
        "skip_monitoring": False,
        "last_check_times": {},
        "analysis_now": analysis_now,
    }

    batch_timings = _collect_batch_timings()
    start = time.monotonic()
    result = analyze_combined_node(state)
    total_seconds = time.monotonic() - start

    table = result.get("vep_summary_table", [])
    updated_veps = result.get("veps", veps)
    attention_by_id = {
        vep.tracking_issue_id: (vep.analysis or {}).get("attention", {})
        for vep in updated_veps
    }

    print()
    print(f"{'VEP':>6}  {'URGENCY':<8}  COMMENT")
    print("-" * 100)
    for row in sorted(table, key=lambda r: r.get("vep_number") or 0):
        comment = (row.get("status_comment") or "")[:80]
        print(f"{row.get('vep_number'):>6}  {row.get('urgency', '?'):<8}  {comment}")
    print("-" * 100)

    print(f"Total: {len(table)} VEP(s) in {total_seconds:.1f}s")
    for i, seconds in enumerate(batch_timings, start=1):
        print(f"Batch {i}/{len(batch_timings)}: {seconds:.1f}s")

    out = {}
    for row in table:
        number = row.get("vep_number")
        attention = attention_by_id.get(number, {})
        out[str(number)] = {
            "urgency": row.get("urgency"),
            "comment": row.get("status_comment"),
            "attention_level": attention.get("attention_level"),
            "health_summary": attention.get("health_summary"),
            "suggested_action": attention.get("suggested_action"),
            "phase": attention.get("phase"),
            "computed_level": attention.get("computed_level"),
            "level_move": attention.get("level_move"),
            "comment_source": attention.get("comment_source"),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, default=str)
    log(f"Replay results written to {args.out}", node="replay_analyze")
    write_board_fields(table, updated_veps, args.board_fields)
    return 0


if __name__ == "__main__":
    sys.exit(main())
