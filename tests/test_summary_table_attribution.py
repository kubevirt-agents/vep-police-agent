"""End-to-end attribution test for build_vep_summary_table.

Reconstructs the VEP 25 family and the VEP 349/371 impl-PR cluster as a fake
indexed_context and asserts the exact Proposal/Impl PR columns the board should
show after the WS1 fix:

  - VEP 25   keeps proposal #398 (drops #400) and its five impl PRs incl. #18750
  - VEP 25.1 gets proposal #400 (no longer #398), no impl PRs
  - VEP 25.2 gets proposal #417 (no longer #398), no impl PRs (18750 stays on 25)
  - VEP 371  gets the reciprocated impl PRs #18726/#18841
  - VEP 349  keeps the impl PRs that self-declare it (#18727-31), flagged as
    conflicts (PR-wins-on-unreciprocated-conflict decision)

The attribution v2 cases reconstruct the real shapes behind the remaining
dev-set misses: a proposal PR listed only by its tracker (enh#527 on VEP 416),
an impl PR whose keyword declaration points at a kubevirt PR number while its
title carries the real tracker (kubevirt/kubevirt#20041 on VEP 265), a Post GA
cleanup listing (VEP 118), a Code PRs section disclaimed as related work
(VEP 371), and a PR declaring a real off-board tracker (kubevirt/kubevirt#18727).
"""

from types import SimpleNamespace

import pytest

from nodes.alert_formatting import build_vep_summary_table


def _vep(issue_id, name, title):
    return SimpleNamespace(tracking_issue_id=issue_id, name=name, title=title, analysis=None)


def _enh_pr(number, vep_issue_number):
    return {"number": number, "vep_issue_number": vep_issue_number,
            "state": "open", "merged_at": None}


def _kv_pr(number, self_ref, candidates=None, title=None):
    pr = {
        "number": number,
        "vep_issue_number": self_ref,
        "state": "open",
        "merged_at": None,
        "base_ref": "main",
        "url": f"https://github.com/kubevirt/kubevirt/pull/{number}",
        "title": title or f"kubevirt PR {number}",
        "body_preview": "",
    }
    if candidates is not None:
        pr["vep_issue_candidates"] = candidates
    return pr


def _kv_url(number):
    return f"https://github.com/kubevirt/kubevirt/pull/{number}"


def _build_context():
    enhancements_prs = [
        _enh_pr(398, 25),
        _enh_pr(400, 399),
        _enh_pr(417, 416),
        _enh_pr(324, 323),
    ]
    prs_index = [
        _kv_pr(18313, 25), _kv_pr(18416, 25), _kv_pr(18537, 25),
        _kv_pr(18725, 25), _kv_pr(18750, 25),
        _kv_pr(18726, 371), _kv_pr(18841, 371),
        _kv_pr(18727, 349), _kv_pr(18728, 349), _kv_pr(18729, 349),
        _kv_pr(18730, 349), _kv_pr(18731, 349),
    ]
    issues_index = [
        {"number": 25, "body": "VEP 25 tracking issue"},
        {"number": 399, "body": "VEP 25.1 tracking issue"},
        # 25.2's body mislabels an impl PR under a checkbox - must NOT steal it
        # from VEP 25 (18750 self-declares issue 25).
        {"number": 416, "body": f"VEP 25.2. VEP PRs: {_kv_url(18750)}"},
        # 349 (EFI/vTPM) does not enumerate any of the cluster PRs.
        {"number": 349, "body": "Block-mode backend storage VEP. No impl PRs listed."},
        # 371 enumerates the whole cluster.
        {"number": 371, "body": "Impl PRs: " + " ".join(
            _kv_url(n) for n in (18726, 18727, 18728, 18729, 18730, 18731, 18841))},
    ]
    return {
        "enhancements_prs": enhancements_prs,
        "prs_index": prs_index,
        "issues_index": issues_index,
        "cycle_start_date": "2026-06-24",
        "release_deadlines": {},
        "current_release": "v1.10",
    }


def _rows_by_vep(veps):
    rows = build_vep_summary_table(veps, indexed_context=_build_context())
    return {r["vep_number"]: r for r in rows}


def _rows(veps, context, fetcher=None, proposal_fetcher=None):
    rows = build_vep_summary_table(
        veps, indexed_context=context,
        pr_metadata_fetcher=fetcher, proposal_pr_metadata_fetcher=proposal_fetcher,
    )
    return {r["vep_number"]: r for r in rows}


def _context(**overrides):
    context = {
        "enhancements_prs": [],
        "prs_index": [],
        "issues_index": [],
        "cycle_start_date": "2026-06-24",
        "release_deadlines": {},
        "current_release": "v1.10",
    }
    context.update(overrides)
    return context


TRACKER_118_POST_GA_BODY = (
    "**Timeline**:\n"
    "* [] GA ()\n"
    "    * [] ImageVolumeWithDigest is GAed in Kubernetes on the latest 3 versions\n"
    "* [] Post GA ()\n"
    "    * [] Once it is safe remove all noop init containers and old workaround code.\n"
    "    * remove: https://github.com/kubevirt/kubevirt/pull/18715\n"
)

TRACKER_371_DISCLAIMED_BODY = (
    "* [ ] Beta v1.11.0\n"
    "  * [ ] Code PRs:\n"
    "    * Merged after v1.10.0:\n"
    "      * [x] https://github.com/kubevirt/kubevirt/pull/18728\n"
    "      * [x] https://github.com/kubevirt/kubevirt/pull/19707\n"
    "    * Open against `main`, adding integration tests or framework capabilities "
    "(checked 2026-11-25; inclusion here tracks related work and does not establish beta scope):\n"
    "      * [ ] https://github.com/kubevirt/kubevirt/pull/20064\n"
    "      * [ ] https://github.com/kubevirt/kubevirt/pull/18727\n"
)

TRACKER_416_BODY = (
    "* [X] Alpha\n"
    "  * [X] VEP PRs:\n"
    "    * https://github.com/kubevirt/enhancements/pull/417\n"
    "    * https://github.com/kubevirt/enhancements/pull/527\n"
    "  * [X] Code PRs:\n"
    "    * https://github.com/kubevirt/kubevirt/pull/18750\n"
)


def _numbers(prs):
    return {p["number"] for p in prs}


def test_proposal_attribution_is_reference_based():
    veps = [
        _vep(25, "vep-0025", "VEP 25"),
        _vep(399, "vep-0025", "VEP 25.1"),
        _vep(416, "vep-0025", "VEP 25.2"),
    ]
    rows = _rows_by_vep(veps)
    # VEP 25 keeps its own design PR #398, and NO LONGER #400.
    assert _numbers(rows[25]["proposal_prs"]) == {398}
    # Sibling sub-VEPs drop the contaminating #398 and get their own PRs.
    assert _numbers(rows[399]["proposal_prs"]) == {400}
    assert _numbers(rows[416]["proposal_prs"]) == {417}


def test_impl_attribution_one_pr_one_vep():
    veps = [
        _vep(25, "vep-0025", "VEP 25"),
        _vep(399, "vep-0025", "VEP 25.1"),
        _vep(416, "vep-0025", "VEP 25.2"),
        _vep(371, "vep-0371", "VEP 371"),
        _vep(349, "vep-0349", "VEP 349"),
    ]
    rows = _rows_by_vep(veps)
    # VEP 25's five impl PRs, including #18750 (which 25.2 mislabels).
    assert _numbers(rows[25]["impl_prs"]) == {18313, 18416, 18537, 18725, 18750}
    assert _numbers(rows[399]["impl_prs"]) == set()
    assert _numbers(rows[416]["impl_prs"]) == set()
    # Reciprocated impl PRs land on 371; the copy-paste-declared ones stay on
    # their self-declared 349 (PR-wins-on-conflict). Each PR appears once.
    assert _numbers(rows[371]["impl_prs"]) == {18726, 18841}
    assert _numbers(rows[349]["impl_prs"]) == {18727, 18728, 18729, 18730, 18731}


def test_widen_attributes_enumerated_pr_absent_from_prs_index():
    """A tracking issue can enumerate an impl PR that never showed up in
    prs_index (e.g. beyond the fetch window). The widen pass must still
    attribute it to the sole enumerating in-scope VEP, but a PR enumerated by
    two in-scope issues (ambiguous, no self-ref to break the tie) must stay
    unlinked rather than being guessed onto either.
    """
    context = {
        "enhancements_prs": [],
        "prs_index": [],
        "issues_index": [
            {"number": 900, "body": f"Impl PRs: {_kv_url(99999)}"},
            {"number": 901, "body": f"Impl PRs: {_kv_url(88888)}"},
            {"number": 902, "body": f"Impl PRs: {_kv_url(88888)}"},
        ],
        "cycle_start_date": "2026-06-24",
        "release_deadlines": {},
        "current_release": "v1.10",
    }
    veps = [
        _vep(900, "vep-0900", "VEP 900"),
        _vep(901, "vep-0901", "VEP 901"),
        _vep(902, "vep-0902", "VEP 902"),
    ]

    # This test targets attribution, not cycle-scoping, so the fake fetcher
    # reports 99999 as open (a current-cycle candidate regardless of age) to
    # keep it clear of the cycle filter.
    def fake_fetcher(nums):
        assert nums == [99999]
        return {99999: {"state": "open", "merged_at": None, "base_ref": "main"}}

    rows = {r["vep_number"]: r for r in build_vep_summary_table(
        veps, indexed_context=context, pr_metadata_fetcher=fake_fetcher)}

    # Unambiguous: 99999 is enumerated only by 900, though absent from prs_index.
    assert 99999 in _numbers(rows[900]["impl_prs"])

    # Ambiguous: 88888 is enumerated by both 901 and 902, with no self-ref and
    # absent from prs_index -> must not be guessed onto either.
    assert 88888 not in _numbers(rows[901]["impl_prs"])
    assert 88888 not in _numbers(rows[902]["impl_prs"])


def test_widen_fetches_real_metadata_and_applies_cycle_filters():
    """Widened impl PRs (enumerated but absent from prs_index) must be run
    through the same cycle-scoping filters as indexed PRs, using real
    metadata from the injected fetcher - not silently included with
    _state=None/_merged_at=None.
    """
    context = {
        "enhancements_prs": [],
        "prs_index": [],
        "issues_index": [
            {"number": 950, "body": f"Impl PRs: {_kv_url(77001)} {_kv_url(77002)}"},
        ],
        "cycle_start_date": "2026-06-24",
        "release_deadlines": {},
        "current_release": "v1.10",
    }
    veps = [_vep(950, "vep-0950", "VEP 950")]

    def fake_fetcher(nums):
        assert nums == [77001, 77002]
        return {
            # Closed, never merged -> must be filtered out (closed-unmerged filter).
            77001: {"state": "closed", "merged_at": None, "base_ref": "main"},
            # Merged after cycle start on main -> must stay.
            77002: {"state": "merged", "merged_at": "2026-07-01T00:00:00Z", "base_ref": "main"},
        }

    rows = {r["vep_number"]: r for r in build_vep_summary_table(veps, indexed_context=context, pr_metadata_fetcher=fake_fetcher)}
    impl_numbers = _numbers(rows[950]["impl_prs"])
    assert 77001 not in impl_numbers
    assert 77002 in impl_numbers


def test_impl_pr_merged_on_cycle_start_is_dropped():
    """A PR merged exactly on cycle_start (the previous release's Code Freeze)
    is previous-cycle work and must be dropped; one merged the next day is
    current-cycle and must be kept.
    """
    context = {
        "enhancements_prs": [],
        "prs_index": [
            {**_kv_pr(19001, 960), "state": "closed", "merged_at": "2026-06-24T19:30:44Z"},
            {**_kv_pr(19002, 960), "state": "closed", "merged_at": "2026-06-25T00:00:00Z"},
        ],
        "issues_index": [],
        "cycle_start_date": "2026-06-24",
        "release_deadlines": {},
        "current_release": "v1.10",
    }
    veps = [_vep(960, "vep-0960", "VEP 960")]
    rows = {r["vep_number"]: r for r in build_vep_summary_table(veps, indexed_context=context)}
    impl_numbers = _numbers(rows[960]["impl_prs"])
    assert 19001 not in impl_numbers
    assert 19002 in impl_numbers


def test_widen_with_empty_fetcher_metadata_is_dropped():
    """A widened impl PR (enumerated by an issue, absent from prs_index) whose
    metadata fetch fails (empty dict) must be dropped by the cycle filter
    rather than kept indefinitely with state=None/merged_at=None.
    """
    context = {
        "enhancements_prs": [],
        "prs_index": [],
        "issues_index": [
            {"number": 961, "body": f"Impl PRs: {_kv_url(77003)}"},
        ],
        "cycle_start_date": "2026-06-24",
        "release_deadlines": {},
        "current_release": "v1.10",
    }
    veps = [_vep(961, "vep-0961", "VEP 961")]

    def fake_fetcher(nums):
        assert nums == [77003]
        return {}

    rows = {r["vep_number"]: r for r in build_vep_summary_table(
        veps, indexed_context=context, pr_metadata_fetcher=fake_fetcher)}
    assert 77003 not in _numbers(rows[961]["impl_prs"])


def test_regression_impl_pr_18001_merged_on_cycle_start_dropped():
    """Regression test for VEP 190 / kubevirt/kubevirt#18001: an impl PR
    merged exactly on cycle_start (2026-06-24) must not leak onto the board
    as a current-cycle PR.
    """
    context = {
        "enhancements_prs": [],
        "prs_index": [
            {**_kv_pr(18001, 190), "state": "closed", "merged_at": "2026-06-24T19:30:44Z"},
        ],
        "issues_index": [],
        "cycle_start_date": "2026-06-24",
        "release_deadlines": {},
        "current_release": "v1.10",
    }
    veps = [_vep(190, "vep-0190", "VEP 190")]
    rows = {r["vep_number"]: r for r in build_vep_summary_table(veps, indexed_context=context)}
    assert 18001 not in _numbers(rows[190]["impl_prs"])


def test_no_pr_attributed_to_more_than_one_vep():
    veps = [
        _vep(25, "vep-0025", "VEP 25"),
        _vep(399, "vep-0025", "VEP 25.1"),
        _vep(416, "vep-0025", "VEP 25.2"),
        _vep(371, "vep-0371", "VEP 371"),
        _vep(349, "vep-0349", "VEP 349"),
    ]
    rows = _rows_by_vep(veps)
    seen = []
    for r in rows.values():
        seen += [p["number"] for p in r["impl_prs"]]
        seen += [p["number"] for p in r["proposal_prs"]]
    assert len(seen) == len(set(seen)), f"PR attributed to multiple VEPs: {seen}"


@pytest.mark.parametrize("board_key", [int, str], ids=["int-keys", "str-keys"])
def test_tracker_body_comes_from_the_board_query(board_key):
    """Impl-PR ownership reads tracker bodies from the board query first: the
    issue index comes from the flakier MCP search, so a body present only on
    the board must still attribute, and a differing board body must win over
    the issue-index body. Board keys arrive as int in memory and as str
    after a JSON index-cache round-trip - both must work.
    """
    context = {
        "enhancements_prs": [],
        "prs_index": [_kv_pr(31415, None)],
        "issues_index": [
            # Differing body: enumerates 27182 instead of the board's 31415.
            {"number": 970, "body": f"Impl PRs: {_kv_url(27182)}"},
            # No issue-index entry for 971 at all (the "No issue found" case).
        ],
        "board_veps": {
            board_key(970): {"body": f"Impl PRs: {_kv_url(31415)}", "fields": {}},
            board_key(971): {"body": f"Impl PRs: {_kv_url(16180)}", "fields": {}},
        },
        "cycle_start_date": "2026-06-24",
        "release_deadlines": {},
        "current_release": "v1.10",
    }
    veps = [_vep(970, "vep-0970", "VEP 970"), _vep(971, "vep-0971", "VEP 971")]

    # The widen fetcher must only see the board-enumerated 16180. If the
    # issue-index body were used for 970, 27182 would be widened instead.
    def fake_fetcher(nums):
        assert nums == [16180]
        return {16180: {"state": "open", "merged_at": None, "base_ref": "main"}}

    rows = {r["vep_number"]: r for r in build_vep_summary_table(
        veps, indexed_context=context, pr_metadata_fetcher=fake_fetcher)}

    # Board body wins over the differing issue-index body.
    assert 31415 in _numbers(rows[970]["impl_prs"])
    assert 27182 not in _numbers(rows[970]["impl_prs"])
    # Board-only body attributes when the issue index has no entry.
    assert 16180 in _numbers(rows[971]["impl_prs"])


def test_tracker_listed_proposal_pr_without_self_ref_is_owned():
    """Real VEP 416 / enh#527: the proposal PR's template is unfilled, the
    tracker lists it under its Alpha VEP PRs. A tracker listing with nothing
    competing owns the PR; a pre-cycle merged listing (417) is still dropped
    by the proposal cycle filter."""
    context = _context(
        enhancements_prs=[
            # enh#527: open, declares nothing (unfilled template).
            _enh_pr(527, None),
            # enh#417: the long-merged original Alpha proposal.
            {"number": 417, "vep_issue_number": None, "state": "closed",
             "merged_at": "2026-01-02T00:00:00Z"},
        ],
        issues_index=[{"number": 416, "body": TRACKER_416_BODY}],
    )
    rows = _rows([_vep(416, "vep-0416", "VEP 416")], context)
    assert _numbers(rows[416]["proposal_prs"]) == {527}


def test_widen_fetches_tracker_listed_proposal_pr_missing_from_the_index():
    """A tracker-listed proposal PR absent from the enhancements index (a
    short listing) is fetched and included, through the same cycle filter:
    the long-merged listing is dropped as pre-cycle, the open one kept. The
    tracker-listed impl PR is served from prs_index, so only the proposal
    side widens."""
    context = _context(
        enhancements_prs=[],
        prs_index=[_kv_pr(18750, 25)],
        issues_index=[{"number": 416, "body": TRACKER_416_BODY}],
    )

    def fake_proposal_fetcher(nums):
        assert nums == [417, 527]
        return {
            527: {"state": "open", "merged_at": None, "base_ref": "main"},
            417: {"state": "closed", "merged_at": "2026-01-02T00:00:00Z", "base_ref": "main"},
        }

    def fail_impl_fetcher(nums):
        raise AssertionError(f"impl widening must not run: {nums}")

    rows = _rows([_vep(416, "vep-0416", "VEP 416")], context,
                 fetcher=fail_impl_fetcher, proposal_fetcher=fake_proposal_fetcher)
    assert _numbers(rows[416]["proposal_prs"]) == {527}


def test_impl_pr_garbage_declaration_falls_through_to_title_candidate():
    """Real VEP 265 / kubevirt/kubevirt#20041: the body's "VEP tracking issue"
    line points at a kubevirt PR number, the title carries tracker 265. The
    first candidate naming a real tracker issue wins, so the PR is attributed
    to 265 even though the tracker does not list it."""
    context = _context(
        prs_index=[
            _kv_pr(
                20041,
                17685,
                candidates=[17685, 265],
                title="VEP-265: tests: increase VMI test memory to 512Mi on ppc64le Arch",
            ),
            _kv_pr(19189, 265),
        ],
        # The known tracker-issue set comes from the issue index (plus board
        # keys): 265 is a real tracker, 17685 is a kubevirt PR number.
        issues_index=[{"number": 265, "body": "ppc64le support"}, {"number": 19189, "body": ""}],
    )
    rows = _rows([_vep(265, "vep-0265", "VEP 265")], context)
    assert _numbers(rows[265]["impl_prs"]) == {19189, 20041}


def test_post_ga_cleanup_pr_is_related_not_implementation():
    """Real VEP 118 / kubevirt/kubevirt#18715: listed only under the tracker's
    "Post GA ... remove:" line. It must not appear as an impl PR, but stays
    visible as a related PR the tracker links."""
    context = _context(
        prs_index=[_kv_pr(18715, None)],
        issues_index=[{"number": 118, "body": TRACKER_118_POST_GA_BODY}],
    )
    rows = _rows([_vep(118, "vep-0118", "VEP 118")], context)
    assert _numbers(rows[118]["impl_prs"]) == set()
    assert _numbers(rows[118]["related_impl_prs"]) == {18715}


def test_disclaimed_code_prs_section_keeps_only_self_declaring_prs():
    """Real VEP 371: the Beta Code PRs section disclaims its own list as
    tracking related work. Only PRs that declare the tracker themselves are
    implementation PRs; the disclaimed and off-board-declaring ones surface
    as related."""
    context = _context(
        prs_index=[
            _kv_pr(18728, 371),                                        # declares 371, listed
            _kv_pr(19784, 371),                                        # declares 371, not listed
            _kv_pr(20064, 371),                                        # declares 371, disclaimed list
            _kv_pr(19707, None),                                       # listed, declares nothing
            _kv_pr(18727, 349, candidates=[349]),                      # declares off-board 349
        ],
        issues_index=[
            {"number": 371, "body": TRACKER_371_DISCLAIMED_BODY},
            {"number": 349, "body": "no PRs listed"},
        ],
    )
    rows = _rows([_vep(371, "vep-0371", "VEP 371")], context)
    assert _numbers(rows[371]["impl_prs"]) == {18728, 19784, 20064}
    assert _numbers(rows[371]["related_impl_prs"]) == {19707, 18727}
    # 349 is a real tracker but not a board VEP: the PR declaring it is not
    # owned by 371 and has no row of its own.
    assert 349 not in rows


def test_off_board_declaring_pr_not_owned_by_enumerating_vep():
    """Real VEP 371 / kubevirt/kubevirt#18727 in a disclaimer-free listing:
    the PR declares tracker 349 (a real issue, not on this board). It is
    related to the enumerating tracker, never owned by it."""
    body = "  * [ ] Code PRs:\n    * https://github.com/kubevirt/kubevirt/pull/18727\n"
    context = _context(
        prs_index=[_kv_pr(18727, 349, candidates=[349])],
        issues_index=[{"number": 371, "body": body}, {"number": 349, "body": "no PRs"}],
    )
    rows = _rows([_vep(371, "vep-0371", "VEP 371")], context)
    assert _numbers(rows[371]["impl_prs"]) == set()
    assert _numbers(rows[371]["related_impl_prs"]) == {18727}


def test_previous_release_impl_prs_are_not_related():
    """Real VEP 69 shape: the tracker's Beta (v1.7) stage lists six
    long-merged Code PRs. They are the tracker's own previous-release work -
    dropped from Impl PRs by the cycle filter, not cross-references - so they
    must not surface as related. Related means the tracker links the PR but
    the ownership resolution does not place it on the tracker."""
    body = (
        "* [x] Alpha (Done)\n"
        "* [x] Beta (v1.7)\n"
        "  * [x] VEP PRs:\n"
        "           https://github.com/kubevirt/enhancements/pull/70\n"
        "  * [x] Code PRs:\n"
        "           https://github.com/kubevirt/kubevirt/pull/15123\n"
        "           https://github.com/kubevirt/kubevirt/pull/15503\n"
        "* [ ] GA (v1.10)\n"
        "  * [ ] Code PRs:\n"
        "    * https://github.com/kubevirt/kubevirt/pull/20999\n"
    )
    context = _context(
        prs_index=[
            {**_kv_pr(15123, None), "state": "closed", "merged_at": "2026-01-05T00:00:00Z"},
            {**_kv_pr(15503, None), "state": "closed", "merged_at": "2026-01-20T00:00:00Z"},
            _kv_pr(20999, 69),
        ],
        issues_index=[{"number": 69, "body": body}],
    )
    rows = _rows([_vep(69, "vep-0069", "VEP 69")], context)
    assert _numbers(rows[69]["impl_prs"]) == {20999}
    assert _numbers(rows[69]["related_impl_prs"]) == set()
