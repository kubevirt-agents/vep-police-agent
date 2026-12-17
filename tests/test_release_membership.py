"""Release membership of the board's Impl PR and Proposal PR columns.

Fixture modeled on the real v1.10 -> v1.11 boundary: the v1.10 Code Freeze
was 2026-10-21, release-1.10 branched from main on 2026-10-29 at the merge of
kubevirt#19294 (GitHub dates that merge commit one second before the PR's
merged_at), and v1.10.0 went GA on 2026-11-18. The CF-to-EF midpoint the old
borderline filter used is 2026-11-28. PR numbers above 19899, proposal PRs
601-603, and any PR merged after 2026-12-01 are synthetic: the post-midpoint
originals with pre-GA cherry-picks cannot occur in the real v1.10 timeline
(their cherry-picks would follow the GA) - they exist to separate the
ancestry rule from the midpoint heuristic it replaces.
"""

from types import SimpleNamespace

import pytest

from nodes.alert_formatting import build_vep_summary_table


def _kv_pr(number, vep, merged_at, base_ref="main", body="", state=None):
    return {
        "number": number,
        "vep_issue_number": vep,
        "state": state or ("merged" if merged_at else "open"),
        "merged_at": merged_at,
        "base_ref": base_ref,
        "url": f"https://github.com/kubevirt/kubevirt/pull/{number}",
        "title": f"kubevirt PR {number}",
        "body_preview": body,
    }


def _cherry_pick(number, original, merged_at, state=None, body=None):
    text = body or f"This is an automated cherry-pick of #{original}\n\n/assign someone"
    return _kv_pr(number, None, merged_at, base_ref="release-1.10", body=text, state=state)


def _enh_pr(number, vep, merged_at):
    return {"number": number, "vep_issue_number": vep,
            "state": "merged" if merged_at else "open", "merged_at": merged_at}


def _context():
    return {
        "current_release": "v1.11",
        "cycle_start_date": "2026-10-21",
        "release_deadlines": {"enhancement_freeze": "2027-01-06", "code_freeze": "2027-02-24",
                              "ga": "2027-03-24"},
        "previous_release": {
            "version": "v1.10",
            "branch": "release-1.10",
            "ga": "2026-11-18",
            "branch_point": "2026-10-29T02:50:44Z",
            "branch_point_pr": 19294,
        },
        "issues_index": [],
        "prs_index": [
            _kv_pr(19294, 401, "2026-10-29T02:50:45Z"),
            _kv_pr(19511, 183, "2026-10-25T21:40:41Z"),
            _kv_pr(19404, 25, "2026-10-30T02:26:51Z"),
            _cherry_pick(19688, 19404, "2026-10-30T11:21:48Z"),
            _kv_pr(19637, 25, "2026-10-30T05:58:42Z"),
            _cherry_pick(19690, 19637, "2026-10-30T18:07:50Z"),
            _kv_pr(19478, 25, "2026-10-30T21:19:47Z"),
            _cherry_pick(20024, 19478, None, state="closed"),
            _kv_pr(19900, 900, "2026-10-29T22:52:44Z"),
            _kv_pr(19901, 900, "2026-11-16T10:00:00Z"),
            _cherry_pick(19902, 19901, "2026-11-25T21:37:54Z"),
            _kv_pr(19903, 900, None),
            _kv_pr(19904, 900, "2026-12-05T10:00:00Z"),
            _cherry_pick(19905, 19904, "2026-11-10T10:00:00Z"),
        ],
        "enhancements_prs": [
            _enh_pr(603, 312, "2026-10-25T12:00:00Z"),
            _enh_pr(601, 359, "2026-11-05T12:00:00Z"),
            _enh_pr(602, 359, None),
            _enh_pr(258, 265, "2026-09-10T14:33:14Z"),
            _enh_pr(442, 287, "2026-09-10T06:19:11Z"),
            _enh_pr(524, 287, "2026-11-26T14:17:49Z"),
        ],
    }


def _rows(vep_ids=(25, 183, 265, 287, 312, 359, 401, 900), context=None):
    veps = [
        SimpleNamespace(tracking_issue_id=n, name=f"vep-{n:04d}", title=f"VEP {n}", analysis=None)
        for n in vep_ids
    ]
    return {r["vep_number"]: r for r in build_vep_summary_table(veps, indexed_context=context or _context())}


@pytest.mark.parametrize("vep, pr, on_board", [
    pytest.param(401, 19294, False, id="branch-point-merge-shipped"),
    pytest.param(183, 19511, False, id="merged-after-code-freeze-before-cut-shipped"),
    pytest.param(25, 19404, False, id="backported-before-ga-shipped"),
    pytest.param(25, 19637, False, id="backported-before-ga-shipped-2"),
    pytest.param(25, 19478, True, id="only-closed-backport-is-current"),
    pytest.param(900, 19900, True, id="merged-after-cut-same-day-is-current"),
    pytest.param(900, 19901, True, id="backported-after-ga-is-current"),
    pytest.param(900, 19904, False, id="backported-after-midpoint-before-ga-shipped"),
    pytest.param(900, 19903, True, id="open-is-current"),
])
def test_impl_pr_membership_follows_release_branch(vep, pr, on_board):
    impl_numbers = {p["number"] for p in _rows()[vep]["impl_prs"]}
    assert (pr in impl_numbers) == on_board


@pytest.mark.parametrize("vep, pr, on_board", [
    pytest.param(312, 603, True, id="merged-between-code-freeze-and-cut-is-current"),
    pytest.param(265, 258, False, id="merged-before-code-freeze-is-previous"),
    pytest.param(287, 442, False, id="merged-before-code-freeze-is-previous-2"),
    pytest.param(287, 524, True, id="merged-after-code-freeze-is-current"),
    pytest.param(359, 602, True, id="open-is-current"),
])
def test_proposal_pr_membership_follows_code_freeze_date(vep, pr, on_board):
    proposal_numbers = {p["number"] for p in _rows()[vep]["proposal_prs"]}
    assert (pr in proposal_numbers) == on_board


@pytest.mark.parametrize("body", [
    pytest.param("This is an automated cherry-pick of #{original}", id="automated-cherry-pick"),
    pytest.param("manual cherrypick of https://github.com/kubevirt/kubevirt/pull/{original}",
                 id="cherrypick-url"),
    pytest.param("manual cherry-pick for: https://github.com/kubevirt/kubevirt/pull/{original}",
                 id="cherry-pick-for-url"),
    pytest.param("Backports upstream PR #{original}", id="backports-upstream-pr"),
    pytest.param("Manual backport of #{original}", id="manual-backport"),
])
def test_backport_wording_marks_original_previous(body):
    # Real release-branch wordings (URL and plural forms among them). The
    # original merges after the CF-to-EF midpoint with the cherry-pick landed
    # before GA, so only the ancestry rule drops it - a midpoint cap or a
    # narrower wording regex would keep it on the board.
    context = _context()
    context["prs_index"] = context["prs_index"] + [
        _kv_pr(19910, 901, "2026-12-05T10:00:00Z"),
        _cherry_pick(19911, 19910, "2026-11-10T10:00:00Z", body=body.format(original=19910)),
    ]
    impl_numbers = {p["number"] for p in _rows((901,), context)[901]["impl_prs"]}
    assert 19910 not in impl_numbers


def test_impl_pr_membership_falls_back_to_code_freeze():
    # Before the branch cut there is no branch point: the Code Freeze day
    # ends the previous release. With no boundary at all (no branch point and
    # no cycle start) the cycle filter is skipped entirely.
    context = _context()
    context.pop("previous_release")
    context["prs_index"] = [
        _kv_pr(19920, 902, "2026-10-21T15:00:00Z"),
        _kv_pr(19921, 902, "2026-10-22T08:00:00Z"),
    ]
    impl_numbers = {p["number"] for p in _rows((902,), context)[902]["impl_prs"]}
    assert impl_numbers == {19921}

    context["cycle_start_date"] = None
    impl_numbers = {p["number"] for p in _rows((902,), context)[902]["impl_prs"]}
    assert impl_numbers == {19920, 19921}
