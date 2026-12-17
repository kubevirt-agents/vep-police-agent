"""Unit tests for deterministic PR -> VEP attribution.

Fixtures are grounded in real kubevirt/enhancements + kubevirt/kubevirt data
(the VEP 25 / 25.1 / 25.2 family and the VEP 349 vs 371 impl-PR cluster) that
drove the WS1 attribution redesign, plus the candidate-collection and
section-aware-enumeration shapes of the attribution v2 pass.
"""

from services.attribution import (
    extract_tracking_candidates,
    extract_tracking_issue,
    parse_enumerated_impl_prs,
    parse_enumerated_proposal_prs,
    resolve_impl_owner,
    resolve_impl_pr_ownership,
    resolve_proposal_pr_ownership,
)


class TestExtractTrackingIssue:
    def test_markdown_bold_tracking_issue_url(self):
        # PR #398 - the "VEP 25 Extension" design PR. Belongs to VEP 25 only.
        assert extract_tracking_issue(
            "VEP 25 Extension: Improve Pull Mode Design",
            "**Tracking issue**: https://github.com/kubevirt/enhancements/issues/25",
        ) == 25

    def test_tracking_issue_beats_footnote(self):
        # PR #400 - declares tracking issue 399 (VEP 25.1) but also footnotes the
        # parent VEP 25. The explicit tracking-issue line must win over the
        # generic enhancements URL, so this is 399 - not 25.
        body = (
            "**Tracking issue**: https://github.com/kubevirt/enhancements/issues/399\n\n"
            "This is an extension of https://github.com/kubevirt/enhancements/issues/25"
        )
        assert extract_tracking_issue("VEP 25.1: Multi-checkpoint", body) == 399

    def test_sibling_proposal_prs(self):
        assert extract_tracking_issue(
            "VEP 25.2: Auto provision",
            "**Tracking issue**: https://github.com/kubevirt/enhancements/issues/416",
        ) == 416
        assert extract_tracking_issue(
            "VEP 323 proposal",
            "**Tracking issue**: https://github.com/kubevirt/enhancements/issues/323",
        ) == 323

    def test_sub_vep_title_alone_does_not_truncate(self):
        # "VEP 25.1" in a title must NOT collapse to 25 - that was the root of
        # the #398-on-sibling contamination. With no explicit link -> unlinked.
        assert extract_tracking_issue("VEP 25.1: Multi-checkpoint", "") is None

    def test_whole_number_title_still_matches(self):
        assert extract_tracking_issue("VEP 165: Something", "") == 165

    def test_impl_pr_bare_enhancements_issue_url(self):
        # The approved-vep bot's signal: a bare enhancements issue URL in an
        # impl PR body. Kept as the last-resort pattern.
        assert extract_tracking_issue(
            "Add integration test framework",
            "Implements https://github.com/kubevirt/enhancements/issues/371",
        ) == 371

    def test_keyword_inline_number(self):
        assert extract_tracking_issue("Some PR", "Tracking issue: #80") == 80
        assert extract_tracking_issue("Some PR", "VEP tracking issue: #349") == 349

    def test_placeholder_rejected(self):
        assert extract_tracking_issue(
            "Some PR", "Closes kubevirt/enhancements#<vep_tracking_issue_number>"
        ) is None
        assert extract_tracking_issue(
            "Some PR",
            "Tracking issue: https://github.com/kubevirt/enhancements/issues/<vep_tracking_issue_number>",
        ) is None

    def test_empty_and_none(self):
        assert extract_tracking_issue("", "") is None
        assert extract_tracking_issue(None, None) is None

    def test_template_comment_between_keyword_and_number(self):
        # Real enh#490 and enh#122 bodies (VEP Metadata block, CRLF as stored):
        # the PR template leaves an HTML comment between "Tracking issue:" and
        # the number. enh#490's title says VEP-389, a typo for its #489.
        enh_490 = (
            "### VEP Metadata\r\n\r\n"
            "**Tracking issue**: <!-- For example, https://github.com/kubevirt/enhancements/pull/2 -->  #489\r\n"
            "**SIG label**: <!-- For example, /sig $SIG --> /sig storage\r\n"
        )
        enh_122 = (
            "### VEP Metadata\r\n\r\n"
            "**Tracking issue**: <!-- For example, https://github.com/kubevirt/enhancements/pull/2 --> #161 \r\n"
            "**SIG label**: <!-- For example, /sig $SIG --> /sig compute\r\n"
        )
        assert extract_tracking_issue(
            "VEP-389: Disk Serial Number Assignment and Visibility", enh_490
        ) == 489
        assert extract_tracking_issue("VEP 97.1 hypervisor feature discovery", enh_122) == 161

    def test_tracking_issue_pull_url(self):
        # Real enh#420 body: the tracking issue linked with a pull/ URL.
        enh_420 = (
            "### VEP Metadata\r\n\r\n"
            "**Tracking issue**: https://github.com/kubevirt/enhancements/pull/419\r\n"
            "**SIG label**: /sig storage\r\n"
        )
        assert extract_tracking_issue("VMExport externalink certificate strategy", enh_420) == 419

    def test_template_example_link_ignored(self):
        # The PR template's example link (.../pull/2) is not a reference: real
        # enh#375 is the unfilled template, real enh#211 deleted only part of
        # the comment and left the example as link text.
        enh_375 = (
            "### VEP Metadata\r\n\r\n"
            "**Tracking issue**: <!-- For example, https://github.com/kubevirt/enhancements/pull/2 -->\r\n"
            "**SIG label**: <!-- For example, /sig $SIG -->\r\n\r\n"
            "### What this PR does\r\n"
            "<!-- Please summarize the VEP update here -->\r\n\r\n"
            "### Special notes for your reviewer\r\n"
        )
        enh_211 = (
            "### VEP Metadata\r\n\r\n"
            "**Tracking issue**: [https://github.com/kubevirt/enhancements/pull/2 -->]"
            "(https://github.com/kubevirt/enhancements/issues/76)\r\n"
            "**SIG label**: /sig compute\r\n"
        )
        assert extract_tracking_issue("OWNERS: add Barakmor1 as reviewer", enh_375) is None
        assert extract_tracking_issue("VEP76: Update VMT status section", enh_211) == 76

    def test_short_form_tracking_declaration(self):
        # After a keyword, "kubevirt/enhancements#N" or "enhancements#N" is a
        # declaration: it beats a footnoted issue URL and the title.
        body = (
            "**Tracking issue**: kubevirt/enhancements#399\n\n"
            "This is an extension of https://github.com/kubevirt/enhancements/issues/25"
        )
        assert extract_tracking_issue("VEP 25.1: Multi-checkpoint", body) == 399
        assert extract_tracking_issue("VEP-389: Disk serials", "Tracker: enhancements#489.") == 489

    def test_short_form_reference_last_resort(self):
        # Without a keyword a short form is a plain reference, like a bare
        # issue URL (line from kv#17638). It does not beat the title, and
        # another org's enhancements repo (a Kubernetes KEP) is not a VEP.
        assert extract_tracking_issue(
            "device-manager: Added secure guest capacity device plugin",
            "- Partially addresses kubevirt/enhancements#80",
        ) == 80
        assert extract_tracking_issue("Some PR", "Depends on enhancements#80") == 80
        assert extract_tracking_issue("VEP-507: Attach failures", "See kubevirt/enhancements#508") == 507
        assert extract_tracking_issue("Some PR", "Implements kubernetes/enhancements#3063") is None


class TestExtractTrackingCandidates:
    def test_keyword_declaration_then_title_fallback(self):
        # Real kubevirt/kubevirt#20041 shape: the "VEP tracking issue" line
        # points at #17685, which is a kubevirt PR, not a tracker issue; the
        # title carries the real tracker. Both are candidates so the caller
        # can keep the first one that names a known tracker issue.
        candidates = extract_tracking_candidates(
            "VEP-265: tests: increase VMI test memory to 512Mi on ppc64le Arch",
            "### References\n- VEP tracking issue: #17685\n- Depends on: #19189\n",
        )
        assert candidates == [17685, 265]

    def test_first_candidate_matches_the_legacy_extractor(self):
        title = "VEP 25.1: Multi-checkpoint"
        body = (
            "**Tracking issue**: https://github.com/kubevirt/enhancements/issues/399\n\n"
            "This is an extension of https://github.com/kubevirt/enhancements/issues/25"
        )
        assert extract_tracking_candidates(title, body) == [399]
        assert extract_tracking_issue(title, body) == 399

    def test_title_and_body_disagreement_keeps_both(self):
        # Real enh#490 shape: the body declares tracker #489, the title carries
        # a typo'd "VEP-389". Both candidates are kept in priority order; the
        # disagreement is surfaced as a hygiene flag by the indexer.
        candidates = extract_tracking_candidates(
            "VEP-389: Disk Serial Number Assignment and Visibility",
            "**Tracking issue**: #489\n",
        )
        assert candidates == [489, 389]

    def test_no_candidates(self):
        assert extract_tracking_candidates("", "") == []
        assert extract_tracking_candidates("Some PR", "plain body with no reference") == []


class TestParseEnumeratedImplPrs:
    def test_issue_371_enumerates_full_cluster(self):
        # Real shape of issue #371's body: full kubevirt/kubevirt pull URLs,
        # plus an enhancements proposal-PR URL and a bare #ref that must NOT be
        # picked up as impl PRs.
        body = (
            "Design PR: https://github.com/kubevirt/enhancements/pull/348\n"
            "Related: #18238\n"
            "Impl PRs:\n"
            "- https://github.com/kubevirt/kubevirt/pull/18726\n"
            "- https://github.com/kubevirt/kubevirt/pull/18727\n"
            "- https://github.com/kubevirt/kubevirt/pull/18728\n"
            "- https://github.com/kubevirt/kubevirt/pull/18729\n"
            "- https://github.com/kubevirt/kubevirt/pull/18730\n"
            "- https://github.com/kubevirt/kubevirt/pull/18731\n"
            "- https://github.com/kubevirt/kubevirt/pull/18841\n"
        )
        assert parse_enumerated_impl_prs(body) == {
            18726, 18727, 18728, 18729, 18730, 18731, 18841,
        }

    def test_excludes_enhancements_pull_urls(self):
        assert parse_enumerated_impl_prs(
            "https://github.com/kubevirt/enhancements/pull/350"
        ) == set()

    def test_empty(self):
        assert parse_enumerated_impl_prs("") == set()
        assert parse_enumerated_impl_prs(None) == set()


class TestSectionAwareEnumeration:
    """Tracker timelines list PRs under stage checklists; not every listed
    PR is implementation work of the current cycle. Grounded in the real
    tracker bodies that motivated each rule."""

    def test_post_ga_cleanup_list_is_not_implementation(self):
        # Real tracker #118 shape: kubevirt/kubevirt#18715 is listed only under
        # a "Post GA ... remove:" cleanup item - code to delete after GA, not
        # work implementing the release.
        body = (
            "**Timeline**:\n"
            "* [ ] Alpha\n"
            "  * [ ] Code PRs:\n"
            "* [] GA ()\n"
            "    * [] ImageVolumeWithDigest is GAed in Kubernetes on the latest 3 versions\n"
            "* [] Post GA ()\n"
            "    * [] Once it is safe remove all noop init containers and old workaround code.\n"
            "    * remove: https://github.com/kubevirt/kubevirt/pull/18715\n"
        )
        assert parse_enumerated_impl_prs(body) == set()

    def test_stage_marker_ends_the_post_ga_section(self):
        body = (
            "* [ ] Post GA (v1.12.0)\n"
            "  * remove: https://github.com/kubevirt/kubevirt/pull/111\n"
            "* [ ] Alpha\n"
            "  * [ ] Code PRs:\n"
            "    * https://github.com/kubevirt/kubevirt/pull/222\n"
        )
        assert parse_enumerated_impl_prs(body) == {222}

    def test_bold_section_header_ends_the_post_ga_section(self):
        # Real tracker #16 shape: prose after a bold header must not inherit
        # the Post GA exclusion.
        body = (
            "* [ ] Post GA (v1.12.0)\n"
            "  * remove: https://github.com/kubevirt/kubevirt/pull/111\n"
            "**Additional context**:\n"
            "PoC: https://github.com/kubevirt/kubevirt/pull/333\n"
        )
        assert parse_enumerated_impl_prs(body) == {333}

    def test_related_work_disclaimer_scopes_the_whole_prs_section(self):
        # Real tracker #371 shape: the Beta "Code PRs" section itself says
        # inclusion "tracks related work and does not establish beta scope".
        # None of its PRs are owned by enumeration - only a PR's own
        # declaration attributes it (resolved elsewhere).
        body = (
            "* [ ] Beta v1.11.0\n"
            "  * [ ] VEP PRs:\n"
            "    * [ ] https://github.com/kubevirt/enhancements/pull/551\n"
            "  * [ ] Code PRs:\n"
            "    * Merged after v1.10.0:\n"
            "      * [x] https://github.com/kubevirt/kubevirt/pull/18728\n"
            "      * [x] https://github.com/kubevirt/kubevirt/pull/19707\n"
            "    * Open against `main`, adding integration tests or framework capabilities "
            "(checked 2026-11-25; inclusion here tracks related work and does not establish beta scope):\n"
            "      * [ ] https://github.com/kubevirt/kubevirt/pull/20064\n"
            "      * [ ] https://github.com/kubevirt/kubevirt/pull/18727\n"
            "  * [ ] Docs PRs:\n"
            "    * https://github.com/kubevirt/kubevirt/pull/27272\n"
        )
        assert parse_enumerated_impl_prs(body) == {27272}
        assert parse_enumerated_proposal_prs(body) == {551}

    def test_child_vep_pr_list_is_not_the_parents_own(self):
        # Real tracker #82 shape: the children's proposal PRs are listed under
        # a "Child VEP PRs" sub-list of the parent's Alpha VEP PRs.
        body = (
            "* [ ] Alpha\n"
            "  * [ ] VEP PRs: https://github.com/kubevirt/enhancements/pull/311\n"
            "    * Child VEP PRs: \n"
            "      *  https://github.com/kubevirt/enhancements/pull/488\n"
            "      * https://github.com/kubevirt/enhancements/pull/516\n"
            "  * [ ] Code PRs:\n"
            "    * https://github.com/kubevirt/kubevirt/pull/19060\n"
        )
        assert parse_enumerated_proposal_prs(body) == {311}
        assert parse_enumerated_impl_prs(body) == {19060}

    def test_template_example_link_is_not_a_proposal_pr(self):
        body = "[<!-- Link to any enhancement PRs. -->](https://github.com/kubevirt/enhancements/pull/2)\n"
        assert parse_enumerated_proposal_prs(body) == set()

    def test_html_comments_are_dropped(self):
        body = "x\n<!-- see https://github.com/kubevirt/kubevirt/pull/1234 -->\n"
        assert parse_enumerated_impl_prs(body) == set()

    def test_plain_url_lists_outside_any_stage_are_kept(self):
        # Trackers predate the stage template: plain "Impl PRs:" lists with no
        # stage checklists must enumerate exactly as before.
        body = (
            "Design PR: https://github.com/kubevirt/enhancements/pull/348\n"
            "Impl PRs:\n"
            "- https://github.com/kubevirt/kubevirt/pull/18726\n"
            "- https://github.com/kubevirt/kubevirt/pull/18841\n"
        )
        assert parse_enumerated_impl_prs(body) == {18726, 18841}
        assert parse_enumerated_proposal_prs(body) == {348}


class TestResolveImplPrOwnershipCandidates:
    """The candidate + known-tracker-issue resolution added by attribution v2."""

    def test_garbage_declaration_falls_through_to_the_title_candidate(self):
        # Real kubevirt/kubevirt#20041: keyword declaration points at a
        # kubevirt PR number, title carries tracker 265. With the set of real
        # tracker issues given, the self-ref is 265 and the PR is attributed.
        issue_bodies = {265: "Code PRs: https://github.com/kubevirt/kubevirt/pull/19189"}
        ownership = resolve_impl_pr_ownership(
            issue_bodies,
            pr_self_refs={20041: 17685},
            known_issues={265, 19189},
            pr_candidates={20041: [17685, 265]},
        )
        assert ownership[20041] == (265, False)

    def test_non_issue_declaration_does_not_block_enumeration(self):
        # A declaration that names no real tracker issue at all (a kubevirt PR
        # number) is not a declaration: a tracker listing may still own the PR.
        issue_bodies = {265: "https://github.com/kubevirt/kubevirt/pull/20041"}
        ownership = resolve_impl_pr_ownership(
            issue_bodies,
            pr_self_refs={20041: 17685},
            known_issues={265},
            pr_candidates={20041: [17685]},
        )
        assert ownership[20041] == (265, False)

    def test_off_board_declaration_beats_enumeration(self):
        # Real kubevirt/kubevirt#18727: declares tracker 349, a real issue that
        # is not on this board, while board tracker 371 lists it. The PR is
        # related to 371 - never owned by it.
        issue_bodies = {371: "https://github.com/kubevirt/kubevirt/pull/18727"}
        ownership = resolve_impl_pr_ownership(
            issue_bodies,
            pr_self_refs={18727: 349},
            known_issues={349, 371},
            pr_candidates={18727: [349]},
        )
        assert ownership[18727] == (None, True)

    def test_off_board_declaration_without_enumeration_stays_unlinked(self):
        ownership = resolve_impl_pr_ownership(
            {25: "no PRs here"},
            pr_self_refs={18727: 349},
            known_issues={349, 25},
            pr_candidates={18727: [349]},
        )
        assert ownership[18727] == (None, False)

    def test_without_known_set_off_scope_self_ref_is_ignored(self):
        # Legacy behavior (no known-issue set passed): an off-scope self-ref
        # is dropped and the enumeration wins.
        issue_bodies = {371: "https://github.com/kubevirt/kubevirt/pull/18727"}
        ownership = resolve_impl_pr_ownership(issue_bodies, {18727: 349})
        assert ownership[18727] == (371, False)


class TestResolveProposalPrOwnership:
    """Proposal PRs get the same reciprocity model as impl PRs."""

    def test_tracker_listing_with_nothing_competing_owns_the_pr(self):
        # Real enh#527 shape: the PR's template is unfilled (no tracking
        # declaration at all) but tracker 416 lists it under its Alpha VEP PRs.
        issue_bodies = {
            416: (
                "* [X] Alpha\n"
                "  * [X] VEP PRs:\n"
                "    * https://github.com/kubevirt/enhancements/pull/417\n"
                "    * https://github.com/kubevirt/enhancements/pull/527\n"
            )
        }
        ownership = resolve_proposal_pr_ownership(
            issue_bodies, pr_self_refs={527: None, 417: 416}, known_issues={416}
        )
        assert ownership[527] == (416, False)

    def test_prs_own_declaration_beats_foreign_tracker_listing(self):
        # The child PRs of tracker 82's "Child VEP PRs" list that do declare
        # their own tracker stay on it: the child list is a cross-reference,
        # so nothing competes with the PR's own declaration.
        issue_bodies = {
            82: (
                "* [ ] VEP PRs: https://github.com/kubevirt/enhancements/pull/311\n"
                "    * Child VEP PRs:\n"
                "      * https://github.com/kubevirt/enhancements/pull/488\n"
            ),
            487: "no PRs listed",
        }
        ownership = resolve_proposal_pr_ownership(
            issue_bodies, pr_self_refs={488: 487}, known_issues={82, 487}
        )
        assert ownership[488] == (487, False)

    def test_reciprocated_listing_wins(self):
        issue_bodies = {
            371: "* [ ] VEP PRs:\n    * [ ] https://github.com/kubevirt/enhancements/pull/551\n"
        }
        ownership = resolve_proposal_pr_ownership(
            issue_bodies, pr_self_refs={551: 371}, known_issues={371}
        )
        assert ownership[551] == (371, False)

    def test_unlinked(self):
        ownership = resolve_proposal_pr_ownership({25: "nothing"}, {123: None})
        assert ownership[123] == (None, False)


class TestResolveImplOwner:
    def test_reciprocated(self):
        # 18726 self-refs 371 and 371 lists it back -> confident.
        assert resolve_impl_owner(371, {371}) == (371, False)

    def test_unreciprocated_conflict_pr_wins_and_flags(self):
        # 18727 self-refs 349 (copy-paste), 371 lists it. Neither reciprocates;
        # trust the PR's own claim (349) but flag the conflict.
        assert resolve_impl_owner(349, {371}) == (349, True)

    def test_pr_only_claim_trusted(self):
        # 18750 self-refs 25, no issue enumerates it -> 25, no conflict.
        assert resolve_impl_owner(25, set()) == (25, False)

    def test_pr_claim_beats_competing_enumeration(self):
        # 18750 self-refs 25 even though 25.2 (416) lists it in a stray
        # checkbox -> stays with 25, flagged.
        assert resolve_impl_owner(25, {416}) == (25, True)

    def test_issue_only(self):
        assert resolve_impl_owner(None, {371}) == (371, False)

    def test_multiple_issues_no_self_ref_ambiguous(self):
        assert resolve_impl_owner(None, {371, 349}) == (None, True)

    def test_unlinked(self):
        assert resolve_impl_owner(None, set()) == (None, False)


class TestResolveImplPrOwnership:
    def test_pr_18750_goes_to_vep_25_only(self):
        # Real-world regression: PR #18750 self-refs VEP 25, but VEP 416's
        # (25.2) issue body also happens to enumerate it. Both VEP 25 and VEP
        # 416 must not claim it - only 25 (the self-ref) should.
        issue_bodies = {
            25: "no enumeration here",
            416: "https://github.com/kubevirt/kubevirt/pull/18750",
        }
        pr_self_refs = {18750: 25}
        ownership = resolve_impl_pr_ownership(issue_bodies, pr_self_refs)
        assert ownership[18750] == (25, True)

    def test_prs_18727_to_18731_go_to_349_only(self):
        # Real-world regression: issue #371 enumerates 18726-18731, but
        # 18727-18731 self-ref #349 (copy-paste from a sibling PR template).
        # Only #349 should own 18727-18731; #371 should keep 18726.
        issue_bodies = {
            349: "",
            371: (
                "https://github.com/kubevirt/kubevirt/pull/18726\n"
                "https://github.com/kubevirt/kubevirt/pull/18727\n"
                "https://github.com/kubevirt/kubevirt/pull/18728\n"
                "https://github.com/kubevirt/kubevirt/pull/18729\n"
                "https://github.com/kubevirt/kubevirt/pull/18730\n"
                "https://github.com/kubevirt/kubevirt/pull/18731\n"
            ),
        }
        pr_self_refs = {
            18726: 371,
            18727: 349,
            18728: 349,
            18729: 349,
            18730: 349,
            18731: 349,
        }
        ownership = resolve_impl_pr_ownership(issue_bodies, pr_self_refs)
        assert ownership[18726] == (371, False)
        for pr_num in (18727, 18728, 18729, 18730, 18731):
            assert ownership[pr_num] == (349, True)

    def test_global_map_built_once_each_pr_single_owner(self):
        # Global sanity check: every PR resolves to at most one owner, even
        # when several issues enumerate overlapping PR sets.
        issue_bodies = {
            1: "https://github.com/kubevirt/kubevirt/pull/100",
            2: "https://github.com/kubevirt/kubevirt/pull/100\nhttps://github.com/kubevirt/kubevirt/pull/200",
            3: "https://github.com/kubevirt/kubevirt/pull/200",
        }
        ownership = resolve_impl_pr_ownership(issue_bodies, pr_self_refs={})
        # No self-refs anywhere -> both PRs are ambiguous (2+ enumerating issues).
        assert ownership[100] == (None, True)
        assert ownership[200] == (None, True)

    def test_pr_absent_from_both_inputs_not_returned(self):
        ownership = resolve_impl_pr_ownership({1: ""}, {})
        assert 999 not in ownership

    def test_self_ref_only_pr_not_enumerated_anywhere(self):
        # A PR with a self-ref but that no issue body enumerates - trusted
        # outright, no conflict.
        ownership = resolve_impl_pr_ownership({25: "", 416: ""}, {18750: 25})
        assert ownership[18750] == (25, False)
