"""Tests for the eval grader (eval/grade.py).

All fixtures are synthetic and hand-computed, except the final test, which
pins the audited baseline numbers on the real 11-29 dev fixture so label or
grader edits cannot silently move them.
"""

import json
from pathlib import Path

import pytest

from eval.grade import (
    comment_flags,
    grade,
    load_labels,
    main,
    next_actor_forms,
    pr_numbers,
)

ROOT = Path(__file__).resolve().parent.parent

# Synthetic labels: 1-3 graded, 4 excluded (not in eval), 5 absent from input.
LABELS = [
    {"vep": 1, "in_eval": True, "status": "Tracked", "correct_urgency": "RED",
     "proposal_prs": [11], "impl_prs": [111], "impl_prs_alt": [], "comment_factual_error": False},
    {"vep": 2, "in_eval": True, "status": None, "correct_urgency": "GREEN",
     "proposal_prs": [], "impl_prs": [222], "impl_prs_alt": [[222, 333]], "comment_factual_error": True},
    {"vep": 3, "in_eval": True, "status": "Tracked", "correct_urgency": "YELLOW",
     "proposal_prs": [33], "impl_prs": [], "impl_prs_alt": [], "comment_factual_error": False},
    {"vep": 4, "in_eval": False, "status": None, "correct_urgency": None,
     "proposal_prs": None, "impl_prs": None, "impl_prs_alt": [], "comment_factual_error": None},
    {"vep": 5, "in_eval": True, "status": None, "correct_urgency": "GREEN",
     "proposal_prs": [], "impl_prs": [], "impl_prs_alt": [], "comment_factual_error": False},
]

BOARD = [
    {"vep": 1, "urgency": "RED", "comment": "Proposal #11 is open. Next: reviewer to approve.",
     "proposal_prs": "https://github.com/kubevirt/enhancements/pull/11",
     "impl_prs": "https://github.com/kubevirt/kubevirt/pull/111", "status": "Tracked"},
    {"vep": 2, "urgency": "RED", "comment": "Impl #999 merged. Next: owner to confirm.",
     "proposal_prs": "-", "impl_prs": [222, 333], "status": None},
    {"vep": 3, "urgency": "YELLOW", "comment": "No proposal yet. Next: author to open one.",
     "proposal_prs": "-", "impl_prs": "-", "status": "In Progress"},
    {"vep": 4, "urgency": "GREEN", "comment": "Removed from the milestone.",
     "proposal_prs": "-", "impl_prs": "-", "status": None},
    {"vep": 9, "urgency": "RED", "comment": "Not labelled.",
     "proposal_prs": "-", "impl_prs": "-", "status": None},
]


def _labels_by_vep():
    return {rec["vep"]: rec for rec in LABELS}


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, set()),
        ("", set()),
        ("-", set()),
        ("https://github.com/kubevirt/enhancements/pull/46, https://github.com/kubevirt/enhancements/pull/390", {46, 390}),
        ("https://github.com/kubevirt/kubevirt/pull/17878", {17878}),
        ([11, 222], {11, 222}),
        (["https://github.com/kubevirt/kubevirt/pull/333"], {333}),
    ],
)
def test_pr_numbers(value, expected):
    assert pr_numbers(value) == expected


@pytest.mark.parametrize(
    "comment, proposal, impl, status, expected",
    [
        ("Proposal #11 is open. Next: reviewer to approve.", [11], [], None, set()),
        # A cited PR the row's own fields do not list.
        ("Impl #999 merged. Next: owner to confirm.", [], [888], None, {"cited_pr_not_in_fields"}),
        ("See https://github.com/kubevirt/kubevirt/pull/999. Next: author to fix.", [], [888], None, {"cited_pr_not_in_fields"}),
        # The tracking issue number itself is not a PR citation.
        ("VEP #25 needs a proposal. Next: author to open one.", [], [], None, set()),
        ('Says "Tracked" while Status is not.', [], [], "In Progress", {"tracked_status_mismatch", "missing_next"}),
        ('Says "Tracked" and Status is Tracked.', [], [], "Tracked", {"missing_next"}),
        ("Fix the impl_prs list. Next: author to rebase.", [], [], None, {"snake_case_leak"}),
        ("a" * (280 - len(" Next: author to rebase.")) + " Next: author to rebase.", [], [], None, set()),
        ("a" * (281 - len(" Next: author to rebase.")) + " Next: author to rebase.", [], [], None, {"too_long"}),
        ("Stalled with no next step.", [], [], None, {"missing_next"}),
    ],
)
def test_comment_flags(comment, proposal, impl, status, expected):
    row = {"vep": 25, "comment": comment, "proposal_prs": proposal, "impl_prs": impl, "status": status}
    assert comment_flags(row) == expected


@pytest.mark.parametrize(
    "comment, expected",
    [
        ("Next: author to open a proposal.", {"handle": False, "next_contract": True}),
        ("Next: release team to decide on v1.11.", {"handle": False, "next_contract": True}),
        # The contract wording is case-sensitive, like the "Next:" clause check.
        ("next: author to open a proposal.", {"handle": False, "next_contract": False}),
        ("Waiting on @lyarwood. Next: reviewer to re-check.", {"handle": True, "next_contract": True}),
        ("Waiting on @lyarwood for review.", {"handle": True, "next_contract": False}),
        # Role outside the comment contract does not count.
        ("Next: maintainer to review.", {"handle": False, "next_contract": False}),
        # An email address is not an @handle.
        ("Contact user@example.com.", {"handle": False, "next_contract": False}),
    ],
)
def test_next_actor_forms(comment, expected):
    assert next_actor_forms(comment) == expected


def test_grade_board_fields():
    result = grade(BOARD, _labels_by_vep())
    assert result["input"] == "board_fields"
    assert result["graded"] == 3
    assert result["urgency_agreement"] == {"hits": 2, "total": 3}
    assert result["confusion"] == {"RED": {"RED": 1, "YELLOW": 0, "GREEN": 1},
                                   "YELLOW": {"RED": 0, "YELLOW": 1, "GREEN": 0}}
    assert result["red_precision"] == {"hits": 1, "total": 2}
    assert result["red_recall"] == {"hits": 1, "total": 1}
    assert result["proposal_prs"] == {"hits": 2, "total": 3}
    assert result["impl_prs_lenient"] == {"hits": 3, "total": 3}
    assert result["impl_prs_strict"] == {"hits": 2, "total": 3}
    assert result["next_actor"] == {"either": 3, "handle": 0, "next_contract": 3, "total": 3}
    # VEP 2 cites #999, which its fields do not list, and is labelled a factual error.
    assert result["factual_check_recall"] == {"hits": 1, "total": 1}
    assert result["factual_check_precision"] == {"hits": 1, "total": 1}
    assert result["status_changed"] == [3]


def test_grade_counts_every_exclusion():
    result = grade(BOARD, _labels_by_vep())
    ex = result["exclusions"]
    assert ex["not_in_eval"] == [4]
    assert ex["unlabelled"] == [9]
    assert ex["missing_from_input"] == [5]


def test_grade_missing_urgency_gets_its_own_confusion_row():
    board = [{"vep": 7, "urgency": None, "comment": "x", "proposal_prs": "-", "impl_prs": "-", "status": None}]
    labels = {7: dict(LABELS[0], vep=7)}
    result = grade(board, labels)
    assert result["confusion"] == {"(empty)": {"RED": 1, "YELLOW": 0, "GREEN": 0}}
    assert result["urgency_agreement"] == {"hits": 0, "total": 1}


def test_grade_attribution_dump_scores_pr_fields_only():
    dump = {"veps": [
        {"vep": 1, "proposal_prs": [11], "impl_prs": [111]},
        {"vep": 2, "proposal_prs": [], "impl_prs": [222, 333]},
        {"vep": 4, "proposal_prs": [], "impl_prs": []},
    ]}
    result = grade(dump, _labels_by_vep())
    assert result["input"] == "attribution_dump"
    assert result["graded"] == 2
    assert result["proposal_prs"] == {"hits": 2, "total": 2}
    assert result["impl_prs_strict"] == {"hits": 1, "total": 2}
    assert result["impl_prs_lenient"] == {"hits": 2, "total": 2}
    assert "urgency_agreement" not in result


def test_report_and_cli(tmp_path, capsys):
    labels_path = tmp_path / "labels.jsonl"
    labels_path.write_text("".join(json.dumps(rec) + "\n" for rec in LABELS))
    board_path = tmp_path / "board.json"
    board_path.write_text(json.dumps(BOARD))
    out_path = tmp_path / "result.json"

    exit_code = main([str(board_path), "--labels", str(labels_path), "--json", str(out_path)])

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Graded 3 item(s) from board_fields against labels.jsonl." in out
    assert "Excluded: 1 not in eval, 1 unlabelled, 1 missing from input." in out
    assert ("SUMMARY graded=3 urgency=2/3 red_precision=1/2 red_recall=1/1 "
            "proposal=2/3 impl=3/3 impl_strict=2/3 next_actor=3/3 claim_recall=1/1 "
            "not_in_eval=1 unlabelled=1 missing=1") in out
    assert json.loads(out_path.read_text())["graded"] == 3


def test_dev_fixture_reproduces_the_audited_baseline():
    """The 11-29 dev set must keep grading to the audited 2026-11-29 numbers.

    Labels change in label PRs, which may also update these pinned numbers
    in the same PR, with the rationale in the PR description.
    """
    fixture = ROOT / "eval" / "fixtures" / "board-20261129.json"
    labels = load_labels(ROOT / "eval" / "labels" / "dev-20261129.jsonl")
    result = grade(json.loads(fixture.read_text()), labels)

    assert result["input"] == "board_fields"
    assert result["graded"] == 85
    assert result["exclusions"] == {"not_in_eval": [426], "unlabelled": [], "missing_from_input": []}
    assert result["urgency_agreement"] == {"hits": 46, "total": 85}
    assert result["red_precision"] == {"hits": 11, "total": 34}
    assert result["red_recall"] == {"hits": 11, "total": 12}
    assert result["proposal_prs"] == {"hits": 80, "total": 85}
    assert result["impl_prs_lenient"] == {"hits": 75, "total": 85}
    assert result["impl_prs_strict"] == {"hits": 72, "total": 85}
    assert result["factual_check_recall"] == {"hits": 24, "total": 30}
