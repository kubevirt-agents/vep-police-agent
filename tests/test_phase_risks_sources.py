"""Development-phase impl-PR sources in check_phase_risks.

Board keys arrive as int on a freshly built index and as str on every cached
cycle (the JSON index-cache round-trip), while the PR index's
vep_issue_number is always int - the self-declared source must compare on
the int tracking id or it never matches on cached cycles.
"""

from datetime import UTC, datetime, timedelta

import pytest

from nodes.check_phase_risks import _check_development_phase_risks

# Development phase: Enhancement Freeze behind us, Code Freeze ahead.
DEADLINES = {
    "enhancement_freeze": "2026-11-01",
    "code_freeze": "2027-02-24",
    "ga": "2027-03-24",
}


def _indexed(prs, board):
    return {
        "prs_index": prs,
        "enhancements_prs": [],
        "board_veps": board,
        "release_deadlines": DEADLINES,
    }


def _board_vep():
    return {"fields": {"Status": "Tracked"}, "impl_prs": [], "title": "t", "url": "u"}


def _self_declared_pr(number, vep):
    return {
        "number": number,
        "vep_issue_number": vep,
        "state": "open",
        "html_url": f"https://github.com/kubevirt/kubevirt/pull/{number}",
        "base_ref": "main",
        "updated_at": (datetime.now(UTC) - timedelta(days=1)).isoformat(),
    }


@pytest.mark.parametrize("board_key", ["176", 176], ids=["str-board-key", "int-board-key"])
def test_self_declared_impl_pr_covers_the_board_vep(board_key):
    """A kubevirt PR referencing the tracking issue is the VEP's
    implementation, so the VEP is not flagged as missing impl PRs - on
    cached cycles too, where the board key comes back as str."""
    board = {board_key: _board_vep()}
    risks = _check_development_phase_risks(
        _indexed([_self_declared_pr(500, 176)], board), DEADLINES, board)

    assert not risks


def test_vep_without_impl_prs_is_still_flagged():
    """No PR references the tracker: the VEP is flagged as missing impl PRs."""
    board = {"176": _board_vep()}
    risks = _check_development_phase_risks(_indexed([], board), DEADLINES, board)

    assert len(risks) == 1
    assert next(iter(risks.values()))["missing_impl_prs"]
