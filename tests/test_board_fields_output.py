"""output/board_fields.json holds the board field values of every run.

It is the eval grader's input (eval/grade.py), so it must carry the exact text
update_project_board writes, plus the board Status, even when board writes are
skipped (--skip-update-board, or a --veps subset run).
"""

import json
from types import SimpleNamespace

import nodes.snapshot as snapshot_module

ROWS = [
    {
        "vep_number": 20,
        "urgency": "GREEN",
        "status_comment": "Design merged. Next: author to open the impl PR.",
        "proposal_prs": [{"number": 7, "url": "https://github.com/kubevirt/enhancements/pull/7"}],
        "impl_prs": [],
    },
    {
        "vep_number": 3,
        "urgency": "RED",
        "status_comment": "No proposal yet.",
        "proposal_prs": [],
        "impl_prs": [
            {"number": 101, "url": "https://github.com/kubevirt/kubevirt/pull/101"},
            {"number": 102, "url": "https://github.com/kubevirt/kubevirt/pull/102"},
        ],
    },
]
VEPS = [
    SimpleNamespace(tracking_issue_id=20, board_fields={"fields": {"Status": "Tracked"}}),
    SimpleNamespace(tracking_issue_id=3, board_fields={"fields": {}}),
]


def test_subset_run_writes_board_fields_but_no_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(snapshot_module, "OUTPUT_DIR", tmp_path)

    snapshot_module.snapshot_node({"vep_summary_table": ROWS, "veps": VEPS, "vep_filter": ["3", "20"]})

    assert json.loads((tmp_path / "board_fields.json").read_text()) == [
        {
            "vep": 3,
            "urgency": "RED",
            "comment": "No proposal yet.",
            "proposal_prs": "-",
            "impl_prs": "https://github.com/kubevirt/kubevirt/pull/101, https://github.com/kubevirt/kubevirt/pull/102",
            "status": None,
        },
        {
            "vep": 20,
            "urgency": "GREEN",
            "comment": "Design merged. Next: author to open the impl PR.",
            "proposal_prs": "https://github.com/kubevirt/enhancements/pull/7",
            "impl_prs": "-",
            "status": "Tracked",
        },
    ]
    assert not list(tmp_path.glob("vep_snapshot_*.yaml"))
