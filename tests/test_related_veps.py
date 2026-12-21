"""Cross-VEP context: related VEPs are found in code at discovery time and
reach the analysis as one line each with the related VEP's state this cycle.

The fixtures are real kubevirt/enhancements data (trimmed): VEPs 487 and
515 are children of the stalled umbrella VEP 82, tracker 174's alpha design
is VEP 10's proposal, VEP 492's proposal builds on VEP 491, VEP 416's
proposals live in VEP 25's directory, and off-board trackers 227 (an
own-number title) and 309 (the unnumbered "VEP:" form), neither carrying
the tracker label, still relate to VEP 210. The
precision cases are real data too where it exists: title typos, a merged
proposal naming a VEP only to drop it, a bare number from another
repository's list, a bot listing every tracker, a discussion issue listing
VEPs, a phase work item titled with its parent VEP's number, and a PR in a
directory named with the wrong number.
"""

from datetime import UTC, datetime
from unittest.mock import patch

import pytest

import nodes.analyze_combined as analyze_module
import nodes.fetch_veps as fetch_veps_module
import services.indexer as indexer_module
from services.attribution import extract_tracking_candidates
from services.response_models import (
    AnalyzeAttentionResponse,
    AttentionLevel,
    VEPAttention,
    VEPAttentionUpdate,
)
from state import VEPActivity, VEPCompliance, VEPInfo, VEPMilestone

TS = "2026-11-01T00:00:00+00:00"
ENH = "https://github.com/kubevirt/enhancements"

TRACKER_82 = (
    f"**Enhancement link**: {ENH}/pull/311\n\n"
    "* [ ] Alpha\n"
    f"  * [ ] VEP PRs: {ENH}/pull/311\n"
    "    * Child VEP PRs: \n"
    f"      *  {ENH}/pull/488\n"
    f"      * {ENH}/pull/516\n"
    "  * [ ] Code PRs:\n"
)
TRACKER_487 = (
    f"**Enhancement link**: {ENH}/pull/488\n\n"
    "**Parent VEP**:\n\n#82\n\n"
    "This enhancement is a focused child of VEP 82 and defines pluggable\n"
    "`virt-launcher` Pod rendering in `virt-controller` through in-tree, CEL, and\n"
    "Pod-level RPC renderers.\n\n"
    "* [ ] Alpha\n"
    f"  * [ ] VEP PRs: {ENH}/pull/488\n"
)
TRACKER_515 = (
    f"**Enhancement link**: {ENH}/pull/516\n\n"
    "**Parent VEP**:\n\n#82\n\n"
    "This enhancement is a focused child of VEP 82 and defines the plugin interface for "
    "`virt-handler` to invoke virtualization-stack-specific logic.\n\n"
    "* [ ] Alpha\n"
    f"  * [ ] VEP PRs: {ENH}/pull/516\n"
)
PR_311 = (
    "### VEP Metadata\n\n**Tracking issue**: #82 \n**SIG label**: /sig compute\n\n"
    "### What this PR does\n\n"
    "3. Allow VMI --> Virt-Launcher rendering to be pluggable: This is covered by the VEP #487 \n"
    f"    - VEP PR: {ENH}/pull/488\n"
    "4. Virt-Handler's interactions with the virtualization layer need to be invoked over a "
    "Plugin API. This is covered by the VEP #515 \n"
    f"    - VEP PR: {ENH}/pull/516\n"
)
PR_488 = (
    "### VEP Metadata\n\n**Tracking issue**: #487 \n**SIG label**: /sig compute\n\n"
    "### What this PR does\n\nThis enhancement makes `virt-launcher` Pod rendering in "
    "`virt-controller`\npluggable as part of the virtualization-stack architecture tracked by #82.\n"
)
PR_516 = (
    "### VEP Metadata\n\n**Tracking issue**: #515\n**SIG label**: /sig compute\n\n"
    "### Special notes for your reviewer\n\n"
    "This is a child VEP of VEP #311 (tracked by VEP Issue #82)."
)


def _issue(number, title, body="", labels=None, parent=None):
    return {
        "number": number, "title": title, "state": "open", "body": body,
        "labels": labels if labels is not None else ["kind/tracker"],
        "assignee": None, "author": "someone", "created_at": TS, "updated_at": TS,
        "parent": parent,
    }


def _board_item(title, body="", status=None):
    return {
        "title": title, "state": "OPEN", "body": body, "impl_prs": [],
        "fields": {"Status": status} if status else {}, "assignees": [], "labels": [],
    }


def _proposal(number, title, body, state="open", files=()):
    """A proposal-PR index entry, references extracted as the index does."""
    candidates = extract_tracking_candidates(title, body)
    return {
        "number": number, "title": title, "body": body, "state": state,
        "merged": state == "merged", "merged_at": TS if state == "merged" else None,
        "url": f"{ENH}/pull/{number}", "created_at": TS, "updated_at": TS,
        "vep_issue_number": candidates[0] if candidates else None,
        "vep_issue_candidates": candidates, "labels": [], "is_draft": False,
        "file_paths": list(files),
    }


def _context(board, issues=(), proposals=()):
    return {
        "current_release": "v1.11",
        "board_veps": board,
        "issues_index": list(issues),
        "vep_files_index": [],
        "enhancements_prs": list(proposals),
        "prs_index": [],
    }


def _umbrella_context():
    """The VEP 82 family, with 82's tracker listing its children's proposals."""
    return _context(
        board={
            82: _board_item("VEP 82: Plugin-based generalization of KubeVirt's virtualization stack",
                            TRACKER_82),
            487: _board_item("VEP 487: Pluggable virt-launcher Pod rendering in virt-controller",
                             TRACKER_487, status="Proposed for consideration"),
            515: _board_item("VEP 515: Virt-Runtime Plugin for Virt-Handler", TRACKER_515,
                             status="Proposed for consideration"),
        },
        proposals=[
            _proposal(311, "Pluggable Virt-Stack Components", PR_311,
                      files=["veps/sig-compute/82-plugin-virtstack/vep.md"]),
            _proposal(488, "VEP 487: Pluggable virt-launcher Pod rendering in virt-controller", PR_488,
                      files=["veps/sig-compute/487-virt-ctrl-plugin/vep.md"]),
            _proposal(516, "VEP 515: Virt-Runtime Plugin for Virt-Handler", PR_516,
                      files=["veps/sig-compute/515-virt-handler-runtime-plugin/vep.md"]),
        ],
    )


def _related(monkeypatch, context, vep_filter=None):
    """Run discovery and return tracking id -> related tracking id -> entry."""
    monkeypatch.setattr(fetch_veps_module, "create_indexed_context",
                        lambda cache_max_age_minutes=60: context)
    result = fetch_veps_module.fetch_veps_node({"vep_filter": vep_filter or []})
    return {vep.tracking_issue_id: {r.tracking_issue_id: r for r in vep.related_veps}
            for vep in result["veps"]}


def test_children_and_umbrella_are_related_both_ways(monkeypatch):
    related = _related(monkeypatch, _umbrella_context())

    assert set(related[487]) == {82}
    assert set(related[515]) == {82}
    assert set(related[82]) == {487, 515}
    evidence = related[487][82].evidence
    assert any(line.startswith("tracker #487 names VEP 82:") and "Parent VEP: #82" in line
               for line in evidence)
    assert "tracker #82 links enh#488, a proposal of VEP 487" in evidence
    assert any(line.startswith("enh#311 (a proposal of VEP 82) names VEP 487:") for line in evidence)
    # The snapshot carries the related VEP's own code-computed facts.
    parent = related[487][82]
    assert parent.on_board and parent.tracker_state == "open" and parent.status == "unset"
    assert parent.scope and parent.scope != "unset"


def test_subset_run_keeps_the_related_snapshot(monkeypatch):
    """--veps keeps only the child, but its parent's facts were snapshot
    before the filter."""
    related = _related(monkeypatch, _umbrella_context(), vep_filter=["487"])

    assert set(related) == {487}
    assert related[487][82].scope and related[487][82].scope != "unset"


def test_tracker_linking_another_veps_proposal(monkeypatch):
    """Tracker 174's alpha design is enh#11, VEP 10's proposal."""
    context = _context(
        board={
            10: _board_item("VEP 10: Support GPU DRA devices in KubeVirt",
                            f"**Enhancement link**: {ENH}/pull/11\n"),
            # A Status keeps 174 a cycle member; the relation under test is
            # its body link, not its membership.
            174: _board_item("VEP 174: HostDevicesWithDRA",
                             f"**Enhancement link**:\n\n- alpha1: {ENH}/pull/11\n- alpha2: TBD\n",
                             status="Proposed for consideration"),
        },
        proposals=[_proposal(
            11, "add design for supporting DRA devices in KubeVirt",
            f"**What this PR does / why we need it**:\nVEP for Supporting DRA Devices in Kubevirt\n\n"
            f"Tracking issue: {ENH}/issues/10\n",
            state="merged", files=["veps/sig-compute/10-dra-devices/vep.md"])],
    )

    related = _related(monkeypatch, context)

    assert related[174][10].evidence == ["tracker #174 links enh#11, a proposal of VEP 10"]
    assert set(related[10]) == {174}


def test_open_proposal_naming_another_vep(monkeypatch):
    """enh#494 (VEP 492) builds on VEP 491's socket authentication."""
    context = _context(
        board={
            491: _board_item("VEP 491: Authenticate virt-launcher command sockets",
                             f"* [ ] VEP PRs: {ENH}/pull/493\n"),
            492: _board_item("VEP 492: Replace ghost record cache with VMI-based launcher discovery",
                             f"* [ ] VEP PRs: {ENH}/pull/494\n"),
        },
        proposals=[_proposal(
            494, "VEP-492: Replace ghost record cache with VMI-based launcher discovery",
            f"### VEP Metadata\n\n**Tracking issue**: {ENH}/issues/492\n\n### What this PR does\n"
            "Add VEP for removing the on-disk ghost record cache that causes VMIs to be killed during "
            "virt-handler restarts. Discovery moves to the Kubernetes pod informer, with "
            "authentication from VEP-491.\n",
            files=["veps/sig-compute/492-ghost-record-removal/vep.md"])],
    )

    related = _related(monkeypatch, context)

    [line] = related[492][491].evidence
    assert line.startswith("enh#494 (a proposal of VEP 492) names VEP 491:")
    assert "authentication from VEP-491" in line


def test_proposal_editing_another_veps_directory(monkeypatch):
    """VEP 416's proposals live in VEP 25's directory - and VEP 165's PR in
    a directory named 161-... proves nothing, VEP 161's own proposals never
    edit it."""
    context = _context(
        board={
            25: _board_item("VEP 25: Incremental backup with CBT", ""),
            416: _board_item("VEP 416 Auto provision backup volumes PVC (follow up of VEP 25)",
                             f"* [X] Alpha\n  * [X] VEP PRs:\n    * {ENH}/pull/417\n    * {ENH}/pull/527\n"),
            161: _board_item("VEP 161: Platform-specific (Hypervisor/Arch) Feature discovery", ""),
            165: _board_item("VEP 165: ContainerPath Volumes", ""),
        },
        proposals=[
            _proposal(445, "VEP 25: Cleanup and graduate to Beta", "**Tracking issue**: #25\n",
                      state="merged", files=["veps/sig-storage/25-incremental-backup/vep.md"]),
            _proposal(527, "Update VEP target version to 1.11 from 1.10",
                      "This is just an update to the target version since it just missed the 1.10 cutoff.",
                      files=["veps/sig-storage/25-incremental-backup/auto_provision_pvc.md"]),
            _proposal(164, "VEP 165: ContainerPath Volumes", "This VEP introduces a new ContainerPath volume type.",
                      state="merged",
                      files=["veps/sig-storage/161-containerpath-volumes/containerpath-volumes.md"]),
        ],
    )

    related = _related(monkeypatch, context)

    assert related[416][25].evidence == [(
        "enh#527 (a proposal of VEP 416) edits veps/sig-storage/25-incremental-backup/, "
        "the directory of VEP 25")]
    assert 161 not in related[165]


def _precision_cases():
    many = list(range(424201, 424208))
    return [
        pytest.param(  # tracker 294 is titled with VEP 293's number
            _context(board={
                293: _board_item("VEP 293: Extend Hot Plug APIs", status="Proposed for consideration"),
                294: _board_item("VEP 293: Experimental Migration Options", "Primary contact (assignee):",
                                 status="Proposed for consideration"),
            }), (294, 293), id="tracker-title-typo"),
        pytest.param(  # enh#490 is VEP 489's proposal, its title says 389
            _context(board={389: _board_item("VEP 389: Disk serials"), 489: _board_item("VEP 489: Disk serials")},
                     proposals=[_proposal(490, "VEP-389: Disk Serial Number Assignment and Visibility",
                                          "**Tracking issue**: <!-- For example, "
                                          f"{ENH}/pull/2 -->  #489\n")]),
            (489, 389), id="proposal-title-typo"),
        pytest.param(  # merged enh#329 names VEP 293 only to drop it
            _context(board={248: _board_item("VEP 248: Migration convergence"),
                            293: _board_item("VEP 293: Extend Hot Plug APIs")},
                     proposals=[_proposal(329, "VEP 248: Syncing VEP with implementation & target beta",
                                          f"**Tracking issue**: {ENH}/issues/248\n"
                                          "- **Removed VEP 293** - References to VEP 293 removed.",
                                          state="merged")]),
            (248, 293), id="merged-proposal-history"),
        pytest.param(  # "#8" is a PR of another repository listed before it
            _context(board={29: _board_item("VEP 29: NIC hotplug"), 392: _board_item("VEP 392: Remove bazel")},
                     proposals=[
                         _proposal(537, "VEP 392: describe base image publishing",
                                   f"**Tracking issue**: {ENH}/issues/392\n"
                                   "The implementation so far is in the fork: kubevirt/kubevirt-no-bazel#2, #4 and #8."),
                         _proposal(8, "Integrate NIC Hotplug", "VEP Tracking Issue: #29", state="merged"),
                     ]),
            (392, 29), id="bare-number-of-another-repo"),
        pytest.param(  # a bot covering every tracker names them all
            _context(board={n: _board_item(f"VEP {n}: Item") for n in many},
                     proposals=[_proposal(424299, "Add a bot that comments on incomplete VEP tracker issues",
                                          f"**Tracking issue**: #{many[0]}\n"
                                          + " ".join(f"#{n}" for n in many))]),
            (many[0], many[1]), id="list-of-all-veps"),
        pytest.param(  # a discussion issue, not a VEP, lists VEPs
            _context(board={424211: _board_item("VEP 424211: Item", status="Proposed for consideration")},
                     issues=[_issue(424210, "How should we handle the remaining open design proposals?",
                                    "See #424211.", labels=["lifecycle/rotten"])]),
            (424211, 424210), id="non-vep-issue"),
        pytest.param(  # "VEP" in the title without a number is not a tracker
            _context(board={424261: _board_item("VEP 424261: Item", status="Proposed for consideration")},
                     issues=[_issue(424263, "Improve VEP process documentation",
                                    "See #424261.", labels=["lifecycle/rotten"])]),
            (424261, 424263), id="vep-word-without-number"),
        pytest.param(  # issue 415 is VEP 210's phase work item, titled with 210's number
            _context(board={210: _board_item("VEP 210: CentOS Stream 10 Support",
                                             status="Proposed for consideration")},
                     issues=[_issue(415, "VEP #210: Beta (v1.11) - validate dual host/container matrix",
                                    "VEP #210 maintains both EL9 and EL10 userspace container builds.",
                                    labels=[])]),
            (210, 415), id="work-item-of-another-vep"),
        pytest.param(  # template instructions are HTML comments
            _context(board={424221: _board_item("VEP 424221: Item",
                                                "<!-- For example, depends on #424222 -->",
                                                status="Proposed for consideration"),
                            424222: _board_item("VEP 424222: Item", status="Proposed for consideration")}),
            (424221, 424222), id="template-comment"),
        pytest.param(  # a sweep over every VEP directory is housekeeping
            _context(board={n: _board_item(f"VEP {n}: Item") for n in many[:4]},
                     proposals=[_proposal(424230 + i, f"VEP {n}: Item", f"**Tracking issue**: #{n}",
                                          state="merged", files=[f"veps/sig-compute/{n}-item/vep.md"])
                                for i, n in enumerate(many[:4])]
                     + [_proposal(424239, "VEP 424201: Normalize VEP directory names",
                                  f"**Tracking issue**: #{many[0]}", state="merged",
                                  files=[f"veps/sig-compute/{n}-item/vep.md" for n in many[:4]])]),
            (many[0], many[1]), id="bulk-directory-sweep"),
    ]


@pytest.mark.parametrize("context, pair", _precision_cases())
def test_generic_or_false_mentions_relate_nothing(monkeypatch, context, pair):
    related = _related(monkeypatch, context)

    vep, other = pair
    assert other not in related.get(vep, {})


def test_sub_issue_parent_read_from_the_issue_listing(monkeypatch):
    """GitHub sub-issue links come with the issue listing; a parent in
    another repository is not a VEP."""
    def node(number, title, parent=None, repo="kubevirt/enhancements"):
        return {
            "number": number, "title": title, "state": "OPEN", "body": "", "url": f"{ENH}/issues/{number}",
            "labels": {"nodes": [{"name": "kind/tracker"}]},
            "parent": {"number": parent, "repository": {"nameWithOwner": repo}} if parent else None,
        }

    nodes = [node(424241, "VEP 424241: Umbrella"),
             node(424242, "VEP 424242: Child", parent=424241),
             node(424243, "VEP 424243: Foreign child", parent=424241, repo="kubevirt/kubevirt")]
    monkeypatch.setattr(indexer_module, "fetch_repository_issues",
                        lambda owner, repo: {"nodes": nodes, "totalCount": len(nodes)})
    issues = indexer_module.index_enhancements_issues(days_back=None)

    assert {i["number"]: i["parent"] for i in issues} == {424241: None, 424242: 424241, 424243: None}

    context = _context(board={424241: _board_item("VEP 424241: Umbrella", status="Proposed for consideration"),
                              424242: _board_item("VEP 424242: Child", status="Proposed for consideration")},
                       issues=issues)
    related = _related(monkeypatch, context)

    assert related[424242][424241].evidence == [
        "GitHub sub-issue link: VEP 424242 is a sub-issue of VEP 424241"]


def _off_board_admission_cases():
    return [
        pytest.param(  # VEP 227 is a de-facto tracker: own-number title, no label
            _issue(227, "VEP 227: Enable Secure Boot for ARM64 Guests",
                   "Dependencies: VEP #210 - required for GA.", labels=[]),
            id="own-number-title"),
        pytest.param(  # off-template tracker 309: the unnumbered title form, no label
            _issue(309, "VEP: CRD Field Deprecation and Removal Policy",
                   "Depends on #210.", labels=[]),
            id="unnumbered-title"),
        pytest.param(  # a labeled tracker whose title names no number
            _issue(424262, "Follow-up hardening for ARM64 secure boot", "Depends on #210."),
            id="tracker-label"),
    ]


@pytest.mark.parametrize("issue", _off_board_admission_cases())
def test_off_board_tracker_admission(monkeypatch, issue):
    """An off-board issue is a tracker only when its title names its own
    number or it carries the tracker label - either way a real tracker the
    board missed still relates."""
    context = _context(board={210: _board_item("VEP 210: CentOS Stream 10 Support",
                                               status="Proposed for consideration")},
                       issues=[issue])

    related = _related(monkeypatch, context)

    [line] = related[210][issue["number"]].evidence
    assert line.startswith(f'tracker #{issue["number"]} names VEP 210:')


def test_removed_tracker_never_owns_a_proposal_in_relations(monkeypatch):
    """The relations resolve proposal ownership over the same trackers as
    the summary: a PR listed only by a Removed from Milestone tracker is
    nobody's proposal there, so no evidence line may call it one."""
    context = _context(
        board={
            10: _board_item("VEP 10: Support GPU DRA devices in KubeVirt", ""),
            174: _board_item("VEP 174: HostDevicesWithDRA",
                             f"**Enhancement link**:\n\n- alpha1: {ENH}/pull/11\n",
                             status="Removed from Milestone"),
        },
        proposals=[
            _proposal(12, "VEP 10: Support GPU DRA devices in KubeVirt",
                      f"**Tracking issue**: {ENH}/issues/10\n",
                      state="merged", files=["veps/sig-compute/10-dra-devices/vep.md"]),
            _proposal(11, "add design for supporting DRA devices in KubeVirt", "",
                      state="merged", files=["veps/sig-compute/10-dra-devices/vep.md"]),
        ],
    )

    related = _related(monkeypatch, context)

    assert related == {10: {}}


def _vep(number, related_veps=()):
    return VEPInfo(
        tracking_issue_id=number, name=f"vep-{number:04d}", title=f"VEP {number}",
        owner="owner1", owning_sig="compute", status="open",
        last_updated=datetime.now(UTC), created_at=datetime.now(UTC),
        current_milestone=VEPMilestone(version="v1.11", status="Tracked", promotion_phase="Net New",
                                       exception_phase="None", target_stage="Beta",
                                       all_code_prs_merged=False),
        compliance=VEPCompliance(tracker_closed=False, prs_linked=False, labels_valid=True),
        activity=VEPActivity(last_activity=datetime.now(UTC), days_since_update=1),
        tracking_issue=None,
        related_veps=list(related_veps),
    )


PARENT_ENTRY = {
    "tracking_issue_id": 424251, "title": "VEP 424251: Umbrella",
    "evidence": ['tracker #424252 names VEP 424251: "Parent VEP: #424251"'],
    "on_board": True, "tracker_state": "open", "status": "unset",
    "scope": "declared", "target_stage": "Alpha",
}


def test_related_line_carries_this_cycles_computed_state():
    off_board = {"tracking_issue_id": 424253, "title": "VEP 424253: Old design",
                 "evidence": ["enh#424254 (a proposal of VEP 424253) names VEP 424252: \"for this VEP\""],
                 "on_board": False, "tracker_state": "closed"}
    vep = _vep(424252, [PARENT_ENTRY, off_board])

    payload = analyze_module._vep_llm_payload(
        vep, "design", None,
        {424251: ("needs_attention", "No maintainer engagement on the proposal for 45 days.")},
        now=datetime.now(UTC))

    assert payload["related_veps"] == [
        ('VEP 424251 "VEP 424251: Umbrella" (tracker #424252 names VEP 424251: "Parent VEP: #424251"): '
         "on this board, Status unset, scope declared, target Alpha, tracker open; "
         "computed level needs_attention: No maintainer engagement on the proposal for 45 days."),
        ('VEP 424253 "VEP 424253: Old design" (enh#424254 (a proposal of VEP 424253) names VEP 424252: '
         '"for this VEP"): not on this release\'s board, tracker closed'),
    ]


def test_related_state_is_the_computed_one_not_the_llm_verdict():
    """The parent lands in the first batch and the child in the second: the
    child's line must carry the parent's computed level, not the LLM's move
    applied in the first batch."""
    parent = _vep(424251)
    fillers = [_vep(424260 + i) for i in range(6)]
    child = _vep(424252, [PARENT_ENTRY])
    payloads = {}

    def fake_invoke(op_name, batch_context, system_prompt, user_prompt, response_model, use_tools=False):
        payloads.update({v["tracking_issue_id"]: v for v in batch_context["veps"]})
        payloads["system_prompt"] = system_prompt
        if any(v["tracking_issue_id"] == 424251 for v in batch_context["veps"]):
            return AnalyzeAttentionResponse(analyses=[VEPAttentionUpdate(
                tracking_issue_id=424251,
                attention=VEPAttention(
                    attention_level=AttentionLevel.NEEDS_ATTENTION,
                    attention_reasons=[{"kind": "review", "text": "LLM-written reason."}],
                    health_summary="LLM verdict.", phase="development",
                    level_move_reason="IMPL_BLOCKED"))])
        return AnalyzeAttentionResponse()

    context = {"release_phase": "development", "release_deadlines": {}, "board_veps": {},
               "phase_detail": {"fraction_through_phase": 0.5}, "cycle_start_date": None}
    with patch("nodes.analyze_combined.create_indexed_context", return_value=context), \
         patch("nodes.analyze_combined.invoke_llm_check", side_effect=fake_invoke):
        result = analyze_module.analyze_combined_node(
            {"veps": [parent, *fillers, child], "last_check_times": {}})

    by_id = {v.tracking_issue_id: v for v in result["veps"]}
    assert by_id[424251].analysis["attention"]["attention_level"] == "needs_attention"
    [line] = payloads[424252]["related_veps"]
    assert line.endswith("computed level watch: No implementation PRs yet.")
    assert "related_veps" in payloads["system_prompt"]
