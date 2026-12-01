"""Unit tests for deterministic PR -> VEP attribution.

Fixtures are grounded in real kubevirt/enhancements + kubevirt/kubevirt data
(the VEP 25 / 25.1 / 25.2 family and the VEP 349 vs 371 impl-PR cluster) that
drove the WS1 attribution redesign, plus the section-aware-enumeration
shapes of the attribution v2 pass.
"""

from services.attribution import (
    extract_tracking_issue,
    parse_enumerated_impl_prs,
    resolve_impl_owner,
    resolve_impl_pr_ownership,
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
        assert parse_enumerated_impl_prs(body) == {19060}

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

