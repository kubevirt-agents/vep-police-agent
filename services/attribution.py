"""Deterministic PR -> VEP attribution.

Pure, side-effect-free helpers for mapping GitHub PRs to VEP tracking issues.
Kept separate from services.indexer so the logic stays unit-testable without the
network / MCP import cost that services.indexer carries.

Attribution rules (WS1 redesign, v2):
- One PR -> at most one VEP, keyed on the VEP's tracking-issue number.
- Every reference a PR carries is a candidate, in priority order (keyword
  declarations, then the title, then generic forms). The caller resolves the
  first candidate that names a real tracker issue, so a garbage declaration
  (e.g. a "Tracking issue" line pointing at a kubevirt PR number) falls
  through to the next candidate instead of silently winning (see
  ``extract_tracking_candidates``).
- Proposal PRs (kubevirt/enhancements) are attributed by the same reciprocity
  model as impl PRs: the PR's own reference and the tracker's enumerated PR
  list. When only one side speaks it is trusted; both sides matching wins; a
  tracker listing with nothing competing owns a PR that declares nothing (see
  ``resolve_proposal_pr_ownership``).
- A tracker timeline's PR lists only count as implementation when they are
  listings of this cycle's work: PRs under a "Post GA" cleanup stage, under a
  list the tracker itself disclaims as tracking related work, or under a
  child-VEP list are cross-references, not owned implementation (see
  ``parse_enumerated_impl_prs``).
- A "VEP N" title counts only when the body has no keyword declaration
  ("Tracking issue: ..."), and only for whole numbers: a sub-VEP title
  ("VEP 25.1") would truncate to 25 and collide siblings onto one number.
"""

import re
from typing import Any

# Literal placeholder left in unfilled PR templates - never a real reference.
PLACEHOLDER_REF = "<vep_tracking_issue_number>"
# The enhancements PR template's example tracking link, sometimes left behind
# when an author deletes only part of its comment. #2 is a PR, not a VEP.
TEMPLATE_EXAMPLE_REF = r"github\.com/kubevirt/enhancements/pull/2(?!\d)"

_KW_INLINE_PATTERNS = (
    r"tracking\s+issue[\s:]+#?(\d+)",
    r"vep\s+tracker[\s:]+#?(\d+)",
    r"tracker[\s:]+#?(\d+)",
    r"vep\s+issue[\s:]+#?(\d+)",
)
_KW_URL_PATTERN = (
    r"(?:tracking\s+issue|vep\s+tracker|tracker|vep\s+issue)[\s:]+"
    r"(?:\S*github\.com/kubevirt/enhancements/(?:issues|pull)/|(?:kubevirt/)?enhancements#)(\d+)"
)
_TITLE_PATTERN = r"VEP[- #]*0*(\d+)(?![.\d])"
_CLOSE_KW_PATTERN = r"(?:fixes|closes)[\s:]+#?(\d+)"
_ANY_ISSUE_URL_PATTERN = r"github\.com/kubevirt/enhancements/issues/(\d+)"
_SHORT_FORM_PATTERN = r"(?<![\w/])(?:kubevirt/)?enhancements#(\d+)"


def _strip_markdown(text: str) -> str:
    """Drop markdown emphasis / backtick chars that break keyword regexes.

    Real-world PR bodies write "**Tracking issue**: ..." - the surrounding
    asterisks otherwise sit between the keyword and its value and defeat the
    keyword patterns below.
    """
    return re.sub(r"[*`]", "", text or "")


def _clean_body(body: str | None, strip_emphasis: bool = True) -> str:
    """Drop HTML comments and template placeholders from a PR or tracker body.

    HTML comments are invisible on GitHub and hold the templates' instructions
    and example links; the enhancements templates put one between a keyword and
    its value. The literal placeholder and the template's example link are
    rejected as references.

    Emphasis is stripped for reference extraction (a keyword pattern cannot
    see past the asterisks of "**Tracking issue**: #5") but kept for the
    tracker-body section parser, which reads markdown structure (bold section
    headers) to tell sections apart.
    """
    body = re.sub(r"<!--.*?-->", " ", body or "", flags=re.DOTALL)
    if strip_emphasis:
        body = _strip_markdown(body)
    body = body.replace(PLACEHOLDER_REF, " ")
    return re.sub(TEMPLATE_EXAMPLE_REF, " ", body)


def extract_tracking_candidates(title: str, body: str) -> list[int]:
    """Return every tracking-issue number a PR references, priority-ordered.

    One number per pattern class, in the priority order of
    ``extract_tracking_issue`` (keyword declarations first, then the title,
    then generic forms), deduplicated. Keeping every class's number - instead
    of stopping at the first match - lets the caller fall through to the next
    candidate when an earlier one does not name a real tracker issue (e.g. a
    "VEP tracking issue" line pointing at a kubevirt PR number while the title
    carries the real tracker).
    """
    clean_title = _strip_markdown(title)
    text = _clean_body(f"{title or ''} {body}")
    candidates: list[int] = []

    def add(num: int) -> None:
        if num not in candidates:
            candidates.append(num)

    if not text.strip():
        return candidates

    # 1. Keyword declaration with an inline number (most intentional).
    for pattern in _KW_INLINE_PATTERNS:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            add(int(match.group(1)))
            break

    # 2. Keyword declaration followed by an enhancements reference. pull/ is
    #    accepted because the enhancements template's example links the
    #    tracking issue that way and authors copy it.
    match = re.search(_KW_URL_PATTERN, text, re.IGNORECASE)
    if match:
        add(int(match.group(1)))

    # 3. "VEP N" in the title - whole numbers only. The negative lookahead
    #    skips sub-VEPs ("VEP 25.1"), which would otherwise truncate to 25 and
    #    collide the sibling onto the parent VEP.
    if clean_title:
        match = re.search(_TITLE_PATTERN, clean_title, re.IGNORECASE)
        if match:
            add(int(match.group(1)))

    # 4. Generic close keywords.
    match = re.search(_CLOSE_KW_PATTERN, text, re.IGNORECASE)
    if match:
        add(int(match.group(1)))

    # 5. Any enhancements issue URL (footnotes/deps possible - last resort).
    match = re.search(_ANY_ISSUE_URL_PATTERN, text)
    if match:
        add(int(match.group(1)))

    # 6. Any short-form reference. The lookbehind skips other orgs' repos
    #    ("kubernetes/enhancements#N" is a KEP, not a VEP).
    match = re.search(_SHORT_FORM_PATTERN, text)
    if match:
        add(int(match.group(1)))

    return candidates


def extract_tracking_issue(title: str, body: str) -> int | None:
    """Return the enhancements tracking-issue number a PR references, or None.

    The highest-priority candidate (see ``extract_tracking_candidates``).
    Callers that know the set of real tracker issues should resolve the full
    candidate list instead, so a garbage first candidate can fall through.
    """
    candidates = extract_tracking_candidates(title, body)
    return candidates[0] if candidates else None


# ---- Section-aware tracker-body enumeration ----
#
# Tracker bodies list PRs under a "Timeline" of stage checklists, and not
# every linked PR is implementation work of the current cycle. The state
# machine below tracks, line by line, which parts of the body speak for the
# tracker itself:

# A "Post GA" stage checklist item or heading: PRs listed under it are
# post-release cleanup (e.g. code to remove once the feature is GA), never
# current-cycle implementation.
_POST_GA_STAGE = re.compile(
    r"^\s*(?:[-*]|\d+\.)?\s*\[[ xX]*\]\s*post[- ]?ga\b", re.IGNORECASE
)
_POST_GA_HEADING = re.compile(r"^\s*#{1,6}\s*post[- ]?ga\b", re.IGNORECASE)
# Any other stage checklist item (Alpha/Beta/GA/Stable) or a section header
# ends the Post GA section.
_OTHER_STAGE = re.compile(
    r"^\s*(?:[-*]|\d+\.)?\s*\[[ xX]*\]\s*(?:alpha|beta|ga|stable)\b", re.IGNORECASE
)
_SECTION_HEADER = re.compile(r"^\s*(?:#{1,6}\s+\S|\*\*[^*]+\*\*)")
# A "VEP PRs" / "Code PRs" / "Docs PRs" line opens a PR-list section; a
# disclaimer found inside one marks the whole section's list as not speaking
# for the tracker.
_PRS_SECTION = re.compile(r"\b(?:VEP|Code|Docs)\s+PRs\b", re.IGNORECASE)
# A list the tracker itself labels as belonging to child VEPs: the parent
# lists the children's PRs for context, it does not own them.
_CHILD_VEP_PRS = re.compile(r"child(?:ren)?\s+veps?\s+prs", re.IGNORECASE)
# A tracker's own disclaimer that a list only "tracks related work" or "does
# not establish" scope: only a PR's own declaration counts for it.
_RELATED_DISCLAIMER = re.compile(r"tracks related work|does not establish", re.IGNORECASE)

_IMPL_URL_PATTERN = re.compile(r"kubevirt/kubevirt/pull/(\d+)")
_PROP_URL_PATTERN = re.compile(r"kubevirt/enhancements/pull/(\d+)")


def _enumerate_tracker_prs(
    issue_body: str | None,
) -> tuple[set[int], set[int], set[int], set[int]]:
    """Split a tracker body's PR listings into owned and cross-referenced.

    Returns ``(impl, impl_excluded, proposal, proposal_excluded)`` where the
    plain sets are the kubevirt / enhancements PR numbers the tracker lists as
    its own work, and the ``_excluded`` sets are the numbers it lists as
    cross-references (Post GA cleanup, disclaimed related-work lists, child
    VEP PRs). Callers that surface "related" PRs want both sets; ownership
    only wants the plain ones.
    """
    text = _clean_body(issue_body, strip_emphasis=False)
    impl: set[int] = set()
    impl_excluded: set[int] = set()
    proposal: set[int] = set()
    proposal_excluded: set[int] = set()
    buckets: list[dict[str, set[int]]] = []
    current: dict[str, set[int]] | None = None
    post_ga = False
    child_list = False

    for line in text.splitlines():
        if _POST_GA_STAGE.match(line) or _POST_GA_HEADING.match(line):
            post_ga, current, child_list = True, None, False
            continue
        if _OTHER_STAGE.match(line) or _SECTION_HEADER.match(line):
            post_ga, current, child_list = False, None, False
        if _CHILD_VEP_PRS.search(line):
            child_list = True
            continue
        if _PRS_SECTION.search(line):
            current = {"impl": set(), "proposal": set()}
            buckets.append(current)
            child_list = False
        elif _RELATED_DISCLAIMER.search(line) and current is not None:
            # "Inclusion here tracks related work and does not establish
            # scope": the disclaimer annotates the PR list it sits in, so the
            # whole section's PRs are cross-references.
            current["disclaimed"] = True
            continue

        impl_nums = {int(n) for n in _IMPL_URL_PATTERN.findall(line)}
        prop_nums = {int(n) for n in _PROP_URL_PATTERN.findall(line)}
        if not (impl_nums or prop_nums):
            continue
        if post_ga or child_list:
            impl_excluded |= impl_nums
            proposal_excluded |= prop_nums
            continue
        impl |= impl_nums
        proposal |= prop_nums
        if current is not None:
            current["impl"] |= impl_nums
            current["proposal"] |= prop_nums

    for bucket in buckets:
        if bucket.get("disclaimed"):
            impl -= bucket["impl"]
            proposal -= bucket["proposal"]
            impl_excluded |= bucket["impl"]
            proposal_excluded |= bucket["proposal"]
    return impl, impl_excluded, proposal, proposal_excluded


def parse_enumerated_impl_prs(issue_body: str) -> set[int]:
    """Return kubevirt/kubevirt PR numbers a tracking issue enumerates.

    Matches full kubevirt/kubevirt pull URLs (the form issues use to list
    their implementation PRs) in the parts of the body that speak for the
    tracker itself. PRs under a Post GA cleanup stage, under a list the
    tracker disclaims as tracking related work, or under a child-VEP list are
    cross-references and are excluded - they are surfaced as "related" via
    ``_enumerate_tracker_prs`` instead. Enhancements PR URLs and bare ``#N``
    references are intentionally ignored: the former are proposal PRs, the
    latter are ambiguous within an enhancements-repo issue.
    """
    impl, _, _, _ = _enumerate_tracker_prs(issue_body)
    return impl


def parse_enumerated_proposal_prs(issue_body: str) -> set[int]:
    """Return kubevirt/enhancements PR numbers a tracking issue enumerates.

    Full enhancements pull URLs only (the "Enhancement link" section and the
    timeline's "VEP PRs" checklists), with the same cross-reference
    exclusions as ``parse_enumerated_impl_prs`` - in particular a "Child VEP
    PRs" sub-list names the children's proposal PRs, not the tracker's own.
    """
    _, _, proposal, _ = _enumerate_tracker_prs(issue_body)
    return proposal


def split_enumerated_impl_prs(issue_body: str) -> tuple[set[int], set[int]]:
    """Split a tracker's kubevirt PR listings into listed and cross-referenced.

    Returns ``(listed, cross_referenced)``: the PRs the tracker lists as its
    own work, and the ones it lists as cross-references (Post GA cleanup,
    disclaimed related-work lists, child-VEP lists). Both together are the
    PRs "related" to the tracker; only the first set can own a PR.
    """
    impl, impl_excluded, _, _ = _enumerate_tracker_prs(issue_body)
    return impl, impl_excluded


def resolve_impl_owner(
    self_ref: int | None,
    enumerating_issues: set[int],
) -> tuple[int | None, bool]:
    """Resolve the single owning VEP tracking issue for one implementation PR.

    Args:
        self_ref: the in-scope tracking issue the PR declares in its body, or
            None (caller passes None when the PR declares nothing in scope).
        enumerating_issues: the in-scope tracking issues whose body enumerates
            this PR.

    Returns:
        ``(owner_issue_number | None, conflict)``. ``owner`` is None when the PR
        cannot be attributed (unlinked). ``conflict`` is True when the two
        signals disagreed or were ambiguous and the result should be surfaced.

    Reciprocity rules:
      - self_ref reciprocated (self_ref enumerates the PR back) -> confident.
      - self_ref set, no issue enumerates it -> trust the PR's own claim.
      - self_ref set, competing issue(s) enumerate it instead -> trust the
        PR's claim but flag the conflict.
      - no self_ref, exactly one issue enumerates it -> that issue.
      - no self_ref, several issues enumerate it -> unlinked + flag.
    """
    enum = set(enumerating_issues)
    if self_ref is not None:
        if self_ref in enum:
            return self_ref, False          # reciprocated -> confident
        if not enum:
            return self_ref, False          # PR-only claim -> trust it
        # self_ref not reciprocated, but other issue(s) enumerate this PR: an
        # unreciprocated conflict. Trust the PR's own declaration (usually more
        # reliable than an issue's hand-maintained list) but flag it for review.
        return self_ref, True
    if len(enum) == 1:
        return next(iter(enum)), False      # issue-only, unambiguous
    if len(enum) >= 2:
        return None, True                   # several issues, no self-ref -> ambiguous
    return None, False                      # unlinked


def _resolve_ownership(
    issue_bodies_by_id: dict[int, str],
    pr_self_refs: dict[int, int | None],
    parse_enumerated_prs,
    known_issues: set[int] | None = None,
    pr_candidates: dict[int, list[int]] | None = None,
) -> dict[int, tuple[int | None, bool]]:
    """Shared reciprocity core behind impl and proposal ownership resolution.

    Args:
        issue_bodies_by_id: in-scope tracking-issue id -> issue body text.
        pr_self_refs: PR number -> the PR's declared tracking-issue reference
            (the highest-priority candidate), or None. PRs with no self-ref
            info at all can be omitted - they are still resolved via the
            enumerated-issues map alone.
        parse_enumerated_prs: section-aware body parser (impl or proposal).
        known_issues: the numbers of tracker issues that exist, when the
            caller knows them. Given, a PR's self-ref is the first candidate
            naming a known issue (a declaration pointing at a non-issue, e.g.
            a kubevirt PR number, is not a declaration), and a declaration
            naming a real tracker that is not on this board blocks enum-only
            ownership: the PR is related to the enumerating trackers, never
            owned by them.
        pr_candidates: PR number -> all its reference candidates, in priority
            order (see ``extract_tracking_candidates``). Falls back to the
            single stored self-ref for PRs without candidates (e.g. a cached
            index built before candidates were stored).

    Returns:
        dict mapping every PR number in ``pr_self_refs`` and/or enumerated by
        an issue body to ``(owner_issue_id | None, conflict)``.
    """
    in_scope_issues = set(issue_bodies_by_id.keys())
    if known_issues is not None and not known_issues:
        # An empty issue index means the caller does not know the tracker
        # issues (e.g. an empty test context), not that none exist: fall back
        # to the legacy resolution rather than dropping every self-ref.
        known_issues = None
    enumerated_by_pr: dict[int, set[int]] = {}
    for issue_id, body in issue_bodies_by_id.items():
        for pr_num in parse_enumerated_prs(body):
            enumerated_by_pr.setdefault(pr_num, set()).add(issue_id)

    all_pr_numbers = set(pr_self_refs.keys()) | set(enumerated_by_pr.keys())
    ownership: dict[int, tuple[int | None, bool]] = {}
    for pr_num in all_pr_numbers:
        candidates = list((pr_candidates or {}).get(pr_num) or ())
        stored = pr_self_refs.get(pr_num)
        if stored is not None and stored not in candidates:
            candidates.append(stored)
        enum = enumerated_by_pr.get(pr_num, set())

        if known_issues is None:
            self_ref = candidates[0] if candidates else None
            if self_ref is not None and self_ref not in in_scope_issues:
                self_ref = None
        else:
            self_ref = next((c for c in candidates if c in known_issues), None)
            if self_ref is not None and self_ref not in in_scope_issues:
                # The PR names a real tracker outside this release's board:
                # it is related to whatever board tracker enumerates it,
                # never owned by it.
                ownership[pr_num] = (None, bool(enum))
                continue
        ownership[pr_num] = resolve_impl_owner(self_ref, enum)
    return ownership


def resolve_impl_pr_ownership(
    issue_bodies_by_id: dict[int, str],
    pr_self_refs: dict[int, int | None],
    known_issues: set[int] | None = None,
    pr_candidates: dict[int, list[int]] | None = None,
) -> dict[int, tuple[int | None, bool]]:
    """Resolve the single owning VEP for a batch of implementation PRs.

    This is the shared reconciliation step behind both the alert/board
    summary table (``nodes.alert_formatting.build_vep_summary_table``) and
    VEP discovery (``nodes.fetch_veps``). Both need the same answer to "which
    VEP owns impl PR N" - keeping it in one place prevents the two call sites
    from drifting apart and re-introducing cross-VEP double-listing (e.g. the
    same impl PR appearing on two different tracking issues because each
    issue's body happens to link it).

    See ``_resolve_ownership`` for the arguments.
    """
    return _resolve_ownership(
        issue_bodies_by_id, pr_self_refs, parse_enumerated_impl_prs,
        known_issues=known_issues, pr_candidates=pr_candidates,
    )


def resolve_proposal_pr_ownership(
    issue_bodies_by_id: dict[int, str],
    pr_self_refs: dict[int, int | None],
    known_issues: set[int] | None = None,
    pr_candidates: dict[int, list[int]] | None = None,
) -> dict[int, tuple[int | None, bool]]:
    """Resolve the single owning VEP for a batch of proposal PRs.

    Proposal PRs follow the same reciprocity model as implementation PRs:
    the PR's own tracking-issue reference and the tracker's enumerated
    proposal-PR list. Both sides matching wins, the PR's own declaration
    beats a foreign listing, and a tracker listing with nothing competing
    owns a PR that declares nothing (an unfilled template whose only link is
    the tracker's own list).
    """
    return _resolve_ownership(
        issue_bodies_by_id, pr_self_refs, parse_enumerated_proposal_prs,
        known_issues=known_issues, pr_candidates=pr_candidates,
    )


# Board statuses that remove a tracker from this release's scope: a PR such
# a tracker enumerates is not attributed to it.
_OUT_OF_SCOPE_STATUSES = ("Removed from Milestone", "Complete")


def known_tracker_numbers(
    board_veps: dict[int | str, dict[str, Any]],
    issues_by_number: dict[int, dict[str, Any]],
) -> set[int]:
    """The tracker numbers that exist: issue index numbers plus board keys.

    Board keys may be int (in memory) or str (after a JSON cache
    round-trip), so keys that are not numeric are skipped.
    """
    numbers = set(issues_by_number)
    for key in board_veps:
        try:
            numbers.add(int(key))
        except (TypeError, ValueError):
            continue
    return numbers


def resolve_index_ownership(
    board_veps: dict[int | str, dict[str, Any]],
    issues_index: list[dict[str, Any]],
    impl_prs: list[dict[str, Any]],
    proposal_prs: list[dict[str, Any]],
) -> tuple[dict[int, tuple[int | None, bool]], dict[int, tuple[int | None, bool]]]:
    """Resolve impl and proposal PR ownership over an assembled index.

    The single assembly behind both the state build (nodes.fetch_veps) and
    the indexer's late conversation-enrichment pass, so the two cannot drift
    on what feeds the resolvers:

    - In-scope tracker bodies: the board item's body with the issue index as
      fallback (body, then body_preview), trackers whose board Status is
      Removed from Milestone / Complete skipped.
    - The tracker issues that exist: the issue index numbers plus the board
      keys. Board keys may be int (in memory) or str (after a JSON cache
      round-trip).
    - Each PR's self-reference and reference candidates (deduplicated by
      number, last entry winning, matching how the by-number lookups are
      built).

    Returns ``(impl_ownership, proposal_ownership)`` - see
    ``resolve_impl_pr_ownership`` for the resolution rules.
    """
    issues_by_number = {i.get("number"): i for i in issues_index if i.get("number")}
    issue_bodies_by_id: dict[int, str] = {}
    for issue_number_key in board_veps:
        try:
            tracker_id = int(issue_number_key)
        except (TypeError, ValueError):
            continue
        board_vep = board_veps.get(tracker_id) or board_veps.get(str(tracker_id))
        if (board_vep or {}).get("fields", {}).get("Status") in _OUT_OF_SCOPE_STATUSES:
            continue
        issue = issues_by_number.get(tracker_id)
        issue_bodies_by_id[tracker_id] = (
            (board_vep or {}).get("body")
            or (issue or {}).get("body")
            or (issue or {}).get("body_preview")
            or ""
        )
    known_issue_numbers = known_tracker_numbers(board_veps, issues_by_number)

    def _refs_and_candidates(prs: list[dict[str, Any]]) -> tuple[dict[int, int | None], dict[int, list[int]]]:
        by_number: dict[int, dict[str, Any]] = {}
        for pr in prs:
            if isinstance(pr, dict) and pr.get("number"):
                by_number[pr["number"]] = pr
        self_refs: dict[int, int | None] = {}
        candidates: dict[int, list[int]] = {}
        for pr_num, pr in by_number.items():
            self_refs[pr_num] = pr.get("vep_issue_number")
            if pr.get("vep_issue_candidates"):
                candidates[pr_num] = pr["vep_issue_candidates"]
        return self_refs, candidates

    impl_self_refs, impl_candidates = _refs_and_candidates(impl_prs)
    ownership = resolve_impl_pr_ownership(
        issue_bodies_by_id, impl_self_refs,
        known_issues=known_issue_numbers, pr_candidates=impl_candidates,
    )
    proposal_self_refs, proposal_candidates = _refs_and_candidates(proposal_prs)
    proposal_ownership = resolve_proposal_pr_ownership(
        issue_bodies_by_id, proposal_self_refs,
        known_issues=known_issue_numbers, pr_candidates=proposal_candidates,
    )
    return ownership, proposal_ownership
