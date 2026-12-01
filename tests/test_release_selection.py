"""Release selection: the current release is the lowest version whose GA is
still ahead, and the board write targets the release that was read.

The old rule picked the newest sig-release directory with a readable
schedule, so the release switched the moment the next schedule appeared: the
v1.11 schedule merged 2026-11-17, one day before the v1.10 GA (2026-11-18),
and a v1.12 schedule would switch while v1.11 is unshipped. The GA dates and
freeze rows below are the real v1.9-v1.11 ones; the v1.12 schedule and every
date past 2027-03-31 is synthetic.

The board write must resolve the same version the indexed context read
(board item ids come from that board), even when a stale state value names
the previous release. The deadline node computes its context from the
indexed schedule, never a fetch-tier answer.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

import nodes.check_deadlines as check_deadlines_module
import nodes.fetch_veps as fetch_veps_module
import nodes.update_project_board as update_project_board_module
from services import indexer
from state import PRInfo, VEPActivity, VEPCompliance, VEPInfo, VEPMilestone

# Real freeze/GA dates (kubevirt/sig-release releases/<v>/schedule.md).
# v1.6-v1.8 only pad the directory listing for the walk-cap test; their
# dates are approximate, and the v1.12 row is synthetic.
SCHEDULES = {
    "v1.6": {"vep_freeze": "2025/01/15", "code_freeze": "2025/02/19", "ga": "2025/03/19"},
    "v1.7": {"vep_freeze": "2025/04/09", "code_freeze": "2025/05/14", "ga": "2025/06/11"},
    "v1.8": {"vep_freeze": "2025/06/11", "code_freeze": "2025/07/16", "ga": "2025/08/13"},
    "v1.9": {"vep_freeze": "2026/07/08", "code_freeze": "2026/08/12", "ga": "2026/09/23"},
    "v1.10": {"vep_freeze": "2026/09/02", "code_freeze": "2026/10/21", "ga": "2026/11/18"},
    "v1.11": {"vep_freeze": "2027/01/06", "code_freeze": "2027/02/24", "ga": "2027/03/24"},
    "v1.12": {"vep_freeze": "2027/04/28", "code_freeze": "2027/06/16", "ga": "2027/07/14"},
}


def _schedule_md(dates: dict[str, str], ga: str | None) -> str:
    ga_row = (
        f"| {ga} | **KubeVirt GA** | KubeVirt | Tag on the release branch |\n" if ga else ""
    )
    return f"""# Release schedule

| When | Milestone | Who | What |
| ---- | --------- | --- | ---- |
| {dates['vep_freeze']} | KubeVirt Alpha 0 | KubeVirt | Virtualization Enhancement Proposal (VEP) Freeze |
| {dates['code_freeze']} | KubeVirt Code Freeze | KubeVirt | Change merging rules on main branch |
{ga_row}"""


@dataclass
class _FakeTool:
    name: str
    func: Callable[..., Any]


class _FakeSigRelease:
    """sig-release MCP stand-in: synthetic schedule dirs, every file read recorded."""

    def __init__(self, schedules: dict[str, str | None]):
        # version -> schedule markdown, or None for "GA row missing"
        self.schedules = schedules
        self.file_fetches: list[str] = []

    def tools(self) -> list[_FakeTool]:
        return [
            _FakeTool("list_directory", self._list_directory),
            _FakeTool("get_file_contents", self._get_file_contents),
        ]

    def _list_directory(self, **kwargs):
        assert kwargs["path"] == "releases"
        return json.dumps([{"name": v, "path": f"releases/{v}"} for v in sorted(self.schedules)])

    def _get_file_contents(self, **kwargs):
        path = kwargs["path"]
        self.file_fetches.append(path)
        version = path.removesuffix("/schedule.md").removeprefix("releases/")
        if version not in self.schedules:
            raise RuntimeError(f"no such file: {path}")
        return {"content": _schedule_md(SCHEDULES[version], self.schedules[version])}


def _install(monkeypatch, schedules: dict[str, str | None], today: str):
    """Serve the given schedules to index_release_schedule, with a frozen clock."""
    fake = _FakeSigRelease(schedules)
    monkeypatch.setattr(indexer, "get_mcp_tools_by_name", lambda *names: fake.tools())
    # The previous release's branch point needs a live REST compare; it is
    # not under test here.
    monkeypatch.setattr(indexer, "fetch_merge_base_commit", lambda *args, **kwargs: None)

    class _FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromisoformat(f"{today}T12:00:00+00:00")

    monkeypatch.setattr(indexer, "datetime", _FrozenDateTime)
    return fake


# (name, today, {version: GA date or None}, expected, expected previous)
EDGE_CASES = [
    # Mid-cycle: newest schedule is also the only unshipped release.
    ("mid_cycle", "2026-11-30",
     {"v1.9": "2026/09/23", "v1.10": "2026/11/18", "v1.11": "2027/03/24"}, "v1.11", "v1.10"),
    # The v1.11 schedule exists but v1.10 has not GA'd yet: stay on v1.10.
    ("schedule_before_previous_ga", "2026-11-17",
     {"v1.9": "2026/09/23", "v1.10": "2026/11/18", "v1.11": "2027/03/24"}, "v1.10", "v1.9"),
    # GA day itself counts as shipped (same convention as the phase clock).
    ("ga_day_switches", "2026-11-18",
     {"v1.9": "2026/09/23", "v1.10": "2026/11/18", "v1.11": "2027/03/24"}, "v1.11", "v1.10"),
    # A v1.12 schedule while v1.11 is unshipped must not switch early.
    ("newer_schedule_while_unshipped", "2027-02-25",
     {"v1.10": "2026/11/18", "v1.11": "2027/03/24", "v1.12": "2027/07/14"}, "v1.11", "v1.10"),
    # After the v1.11 GA the v1.12 schedule wins.
    ("after_ga_switches", "2027-03-25",
     {"v1.10": "2026/11/18", "v1.11": "2027/03/24", "v1.12": "2027/07/14"}, "v1.12", "v1.11"),
    # Right after a GA with no next schedule yet: newest readable wins.
    ("no_next_schedule_after_ga", "2027-03-25",
     {"v1.10": "2026/11/18", "v1.11": "2027/03/24"}, "v1.11", "v1.10"),
    # An unparseable GA on the newest schedule is not a candidate; the walk
    # still finds the unshipped release below it.
    ("newest_ga_unparseable", "2027-02-25",
     {"v1.10": "2026/11/18", "v1.11": "2027/03/24", "v1.12": None}, "v1.11", "v1.10"),
]


@pytest.mark.parametrize(
    "name,today,schedules,expected,expected_previous",
    EDGE_CASES,
    ids=[case[0] for case in EDGE_CASES],
)
def test_current_release_is_lowest_version_with_ga_ahead(
    monkeypatch, name, today, schedules, expected, expected_previous
):
    _install(monkeypatch, schedules, today)

    result = indexer.index_release_schedule()

    assert result is not None
    assert result["current_release"] == expected
    # The deadlines and phase come from the selected version's own schedule.
    assert result["release_deadlines"]["code_freeze"] == SCHEDULES[expected]["code_freeze"].replace("/", "-")
    assert result["previous_release"]["version"] == expected_previous


def test_previous_release_schedule_is_not_fetched_twice(monkeypatch):
    fake = _install(
        monkeypatch,
        {"v1.9": "2026/09/23", "v1.10": "2026/11/18", "v1.11": "2027/03/24"},
        "2026-11-30",
    )

    result = indexer.index_release_schedule()

    # The walk already read v1.10 to see its GA had passed; the previous
    # release facts must reuse that fetch instead of reading it again.
    assert fake.file_fetches.count("releases/v1.10/schedule.md") == 1
    assert result["previous_release"]["code_freeze"] == "2026-10-21"
    assert result["previous_release"]["ga"] == "2026-11-18"


def test_unparseable_ga_falls_back_to_newest_within_walk_cap(monkeypatch):
    schedules = {f"v1.{n}": None for n in range(6, 13)}  # 7 dirs, no GA rows
    fake = _install(monkeypatch, schedules, "2026-11-30")

    result = indexer.index_release_schedule()

    # No GA is known ahead, so the newest readable schedule wins (legacy
    # fallback), and the search stays bounded instead of reading every dir.
    assert result["current_release"] == "v1.12"
    assert len(fake.file_fetches) == 5


def test_fetch_veps_prefers_indexed_release_over_stale_state(monkeypatch):
    indexed = {
        "current_release": "v1.12",
        "board_veps": {},
        "issues_index": [],
        "vep_files_index": [],
        "enhancements_prs": [],
        "prs_index": [],
    }
    monkeypatch.setattr(fetch_veps_module, "create_indexed_context", lambda **kwargs: indexed)

    result = fetch_veps_module.fetch_veps_node(
        {"current_release": "v1.11", "veps": [], "next_tasks": [], "last_check_times": {}}
    )

    # The board was read under the indexed version; a stale state value must
    # not keep the cycle on the previous release.
    assert result["current_release"] == "v1.12"


def test_board_update_targets_the_indexed_release(monkeypatch):
    indexed = {"current_release": "v1.12", "board_veps": {}}
    monkeypatch.setattr(
        update_project_board_module, "create_indexed_context", lambda **kwargs: indexed
    )
    resolved = []

    def _record(version):
        # Implicit None return skips the update path after resolution.
        resolved.append(version)

    monkeypatch.setattr(update_project_board_module, "_resolve_board_number", _record)

    update_project_board_module.update_project_board_node(
        {
            "current_release": "v1.11",
            "vep_summary_table": [{"vep_number": 525}],
            "last_check_times": {},
        }
    )

    # The write must resolve the same release the indexed context read, whose
    # board the item ids belong to.
    assert resolved == ["v1.12"]


def _deadline_vep(enhancement_prs=None):
    return VEPInfo(
        tracking_issue_id=525,
        name="vep-0525",
        title="VEP 525: something",
        owner="owner1",
        owning_sig="compute",
        status="Tracked",
        last_updated=datetime.now(UTC),
        created_at=datetime.now(UTC),
        current_milestone=VEPMilestone(
            version="v1.11", status="Tracked", promotion_phase="Net New",
            exception_phase="None", target_stage="Beta", all_code_prs_merged=False,
        ),
        compliance=VEPCompliance(tracker_closed=False, prs_linked=True, labels_valid=True),
        activity=VEPActivity(last_activity=datetime.now(UTC), days_since_update=1),
        tracking_issue=None,
        enhancement_prs=enhancement_prs or [],
        target_release="v1.11",
    )


def _deadline_index(ef_offset, cf_offset, ga_offset):
    today = datetime.now(UTC).date()
    return {
        "current_release": "v1.11",
        "release_deadlines": {
            "enhancement_freeze": (today + timedelta(days=ef_offset)).isoformat(),
            "code_freeze": (today + timedelta(days=cf_offset)).isoformat(),
            "ga": (today + timedelta(days=ga_offset)).isoformat(),
        },
    }


def test_deadline_context_computed_from_the_indexed_schedule(monkeypatch):
    """The deadline context is date math on the indexed schedule: days until
    each freeze and whether it has passed, plus the VEP's own merged proposal
    and target release. The schedule is built from the same indexed parse
    when the state has none."""
    indexed = _deadline_index(ef_offset=10, cf_offset=60, ga_offset=90)
    monkeypatch.setattr(
        check_deadlines_module, "create_indexed_context", lambda **kwargs: indexed)

    result = check_deadlines_module.check_deadlines_node(
        {"veps": [_deadline_vep()], "current_release": "v1.11", "last_check_times": {},
         "vep_updates_by_check": {}})

    update = result["vep_updates_by_check"]["check_deadlines"]["updates"][525]
    assert update["days_until_ef"] == 10
    assert update["ef_passed"] is False
    assert update["days_until_cf"] == 60
    assert update["cf_passed"] is False
    assert update["vep_merged"] is False
    assert update["target_release"] == "v1.11"
    assert result["release_schedule"].version == "v1.11"
    assert result["release_schedule"].enhancement_freeze.date() == date.fromisoformat(
        indexed["release_deadlines"]["enhancement_freeze"])


def test_deadline_context_marks_passed_freezes_and_merged_proposals(monkeypatch):
    """A freeze behind us counts negative days and reads as passed, and a
    merged proposal PR reads as the VEP being merged."""
    indexed = _deadline_index(ef_offset=-5, cf_offset=40, ga_offset=70)
    monkeypatch.setattr(
        check_deadlines_module, "create_indexed_context", lambda **kwargs: indexed)
    merged_pr = PRInfo(
        number=517, title="VEP 525: something", state="merged",
        url="https://github.com/kubevirt/enhancements/pull/517",
        created_at=datetime.now(UTC), updated_at=datetime.now(UTC), author="owner1",
    )

    result = check_deadlines_module.check_deadlines_node(
        {"veps": [_deadline_vep([merged_pr])], "current_release": "v1.11",
         "last_check_times": {}, "vep_updates_by_check": {}})

    update = result["vep_updates_by_check"]["check_deadlines"]["updates"][525]
    assert update["days_until_ef"] == -5
    assert update["ef_passed"] is True
    assert update["cf_passed"] is False
    assert update["vep_merged"] is True


def test_state_schedule_is_kept_over_the_indexed_one(monkeypatch):
    """A state schedule (a warm start) is not replaced by the indexed parse."""
    indexed = _deadline_index(ef_offset=10, cf_offset=60, ga_offset=90)
    monkeypatch.setattr(
        check_deadlines_module, "create_indexed_context", lambda **kwargs: indexed)
    state_schedule = SimpleNamespace(version="v1.10")

    result = check_deadlines_module.check_deadlines_node(
        {"veps": [_deadline_vep()], "current_release": "v1.11",
         "release_schedule": state_schedule, "last_check_times": {},
         "vep_updates_by_check": {}})

    assert result["release_schedule"] is state_schedule
