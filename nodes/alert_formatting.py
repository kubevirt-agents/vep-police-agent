"""Alert formatting helpers for rich phase-aware VEP summary tables.

Provides utilities to build per-VEP summary tables with:
- VEP #, Title
- Proposal PR(s) and Impl PR(s) links
- Urgency indicators (RED/YELLOW/GREEN)
- Status comments from the VEP's attention assessment
"""

from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Any

from services.attribution import (
    resolve_impl_pr_ownership,
    resolve_proposal_pr_ownership,
    split_enumerated_impl_prs,
)
from services.comment_contract import render_comment
from services.indexer import create_indexed_context
from services.release_membership import release_boundary
from services.utils import log


def _to_merged_date(merged_at: Any) -> date | None:
    """Coerce a PR ``merged_at`` (datetime, ISO string, or None) to a date.

    Returns None when the value is missing or unparseable. Tolerates a
    trailing ``Z`` and a ``T``-separated time component.
    """
    if not merged_at:
        return None
    if isinstance(merged_at, datetime):
        return merged_at.date()
    if isinstance(merged_at, date):
        return merged_at
    try:
        text = str(merged_at).replace("Z", "+00:00")
        return datetime.fromisoformat(text).date()
    except (ValueError, TypeError):
        return None


def _public_pr_entry(p: dict[str, Any]) -> dict[str, Any]:
    """A summary-table row's PR entry: number and url for every consumer,
    plus the state metadata a board PR the VEP data lacks (widened by this
    table) carries into its fact sheet."""
    entry = {"number": p["number"], "url": p["url"]}
    state = str(p.get("_state") or "").lower()
    if state:
        entry["state"] = state
        if state == "merged":
            merged_date = _to_merged_date(p.get("_merged_at"))
            if merged_date is not None:
                entry["merged_on"] = merged_date.isoformat()
    return entry


# Attention level -> (urgency text, color). Keeps the RED/YELLOW/GREEN color
# vocabulary so email/slack/board/snapshot consumers are unaffected by the
# switch from merge-probability to the attention contract.
_ATTENTION_TO_URGENCY = {
    "needs_attention": ("RED", "red"),
    "watch": ("YELLOW", "orange"),
    "ok": ("GREEN", "green"),
}


def get_urgency_level(vep: Any) -> tuple[str, str]:
    """Determine urgency level and color for a VEP from its attention assessment.

    Returns:
        (urgency_text, color) tuple
        - RED: attention_level == "needs_attention"
        - YELLOW: attention_level == "watch"
        - GREEN: attention_level == "ok"
        - OK/green: analysis exists but no attention assessment yet
        - UNKNOWN/gray: no analysis at all
    """
    if not hasattr(vep, 'analysis') or not vep.analysis:
        return ("UNKNOWN", "gray")

    attention = vep.analysis.get("attention")
    if not attention:
        return ("OK", "green")

    level = attention.get("attention_level", "ok")
    return _ATTENTION_TO_URGENCY.get(level, ("OK", "green"))


def status_comment(vep: Any) -> str:
    """Render a board/table status comment from a VEP's attention assessment.

    Format (services.comment_contract): "<health_summary>. Next: <role> to
    <action>.", prefixed "(auto)" when code wrote it. The attention reasons
    stay in the assessment - repeating them made every comment say its fact
    twice. Falls back gracefully when analysis/attention data is missing.
    """
    if not hasattr(vep, 'analysis') or not vep.analysis:
        return "No analysis available"

    attention = vep.analysis.get("attention")
    if not attention:
        return "No attention assessment"

    return render_comment(attention.get("health_summary") or "No summary",
                          attention.get("suggested_action"),
                          auto=attention.get("comment_source") == "auto")


def row_verdict(vep: Any) -> dict[str, Any]:
    """The verdict columns of a summary-table row, from the VEP's attention."""
    urgency, urgency_color = get_urgency_level(vep)
    attention = (vep.analysis or {}).get("attention") or {} if hasattr(vep, 'analysis') else {}
    return {
        "urgency": urgency,
        "urgency_color": urgency_color,
        "status_comment": status_comment(vep),
        "escalate": attention.get("attention_level") == "needs_attention",
    }


def build_vep_summary_table(
    veps: list[Any],
    indexed_context: dict[str, Any] | None = None,
    pr_metadata_fetcher: Callable[[list[int]], dict[int, dict[str, Any]]] | None = None,
    proposal_pr_metadata_fetcher: Callable[[list[int]], dict[int, dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Build per-VEP summary table data.

    Args:
        veps: List of VEPInfo objects
        indexed_context: Optional indexed context (will be fetched if not provided)
        pr_metadata_fetcher: Optional override for fetching real metadata (state,
            merged_at, base_ref) of impl PRs enumerated in a tracking issue but
            absent from prs_index ("widened" PRs). Defaults to
            services.indexer.fetch_pr_metadata_by_number. Injectable for tests.
        proposal_pr_metadata_fetcher: Same for proposal PRs enumerated in a
            tracking issue but absent from the enhancements index. Defaults to
            fetch_pr_metadata_by_number against kubevirt/enhancements.

    Returns:
        List of dicts with table row data:
        {
            "vep_number": int,
            "vep_name": str,
            "title": str,
            "proposal_prs": [{"number": int, "url": str, "state": str,
                              "merged_on": str (merged only)}],
            "impl_prs": [{"number": int, "url": str, "state": str,
                          "merged_on": str (merged only)}],
            "related_impl_prs": [{"number": int, "url": str}] (kubevirt PRs the
                tracker links but does not own: cross-referenced or owned by
                another tracker),
            "urgency": str (RED/YELLOW/GREEN),
            "urgency_color": str,
            "status_comment": str (the board comment from the VEP's attention:
                health_summary plus the Next step),
            "escalate": bool
        }
    """
    if indexed_context is None:
        indexed_context = create_indexed_context(cache_max_age_minutes=60)

    enhancements_prs = indexed_context.get("enhancements_prs", [])
    enhancements_by_number = {pr.get("number"): pr for pr in enhancements_prs}
    issues_index = indexed_context.get("issues_index", [])
    kubevirt_prs = indexed_context.get("prs_index", [])

    # Build base_ref lookup from prs_index for filtering backport impl PRs
    prs_by_number = {}
    for pr in kubevirt_prs:
        if isinstance(pr, dict) and pr.get("number"):
            prs_by_number[pr["number"]] = pr

    # Release membership for the impl-PR cycle filter below: git ancestry
    # (previous release's branch point plus pre-GA backports), falling back to
    # the previous Code Freeze when the branch point is unknown
    # (services.release_membership). Proposal PRs stay on the Code Freeze date.
    boundary = release_boundary(indexed_context)

    # Build a lookup from issue number to issue data
    issues_by_number = {}
    for issue in issues_index:
        issue_num = issue.get("number")
        if issue_num:
            issues_by_number[issue_num] = issue

    # ---- Precompute implementation-PR ownership (one PR -> one VEP) ----
    # Attribution is reference-based, never title-based. Two signals per PR:
    # the PR's self-declared tracking issue and the tracking issue's own
    # enumerated PR list; resolve_impl_pr_ownership (shared with fetch_veps)
    # reconciles them (a reciprocated link wins on conflict). Computed once so
    # each PR lands on a single VEP. Tracker bodies come from the board query
    # (the reliable transport, same content as the issue) with the issue
    # index as fallback. Board keys may be int (in-memory) or str (after a
    # JSON cache round-trip), so look up both, as the other board readers do.
    board_veps = indexed_context.get("board_veps", {})
    issue_bodies_by_id: dict[int, str] = {}
    for vep in veps:
        board_vep = board_veps.get(vep.tracking_issue_id) or board_veps.get(str(vep.tracking_issue_id))
        board_body = (board_vep or {}).get("body")
        issue = issues_by_number.get(vep.tracking_issue_id)
        issue_body = (issue.get("body") or issue.get("body_preview") or "") if issue else ""
        issue_bodies_by_id[vep.tracking_issue_id] = board_body or issue_body

    # The tracker issues that exist, from the issue index plus the board: a
    # reference naming one of these is a declaration, anything else (e.g. a
    # kubevirt PR number) is not. Board keys may be int or str (cache
    # round-trip).
    known_issue_numbers: set[int] = set(issues_by_number.keys())
    for key in board_veps:
        try:
            known_issue_numbers.add(int(key))
        except (TypeError, ValueError):
            continue

    pr_self_refs: dict[int, int | None] = {}
    pr_candidates: dict[int, list[int]] = {}
    kubevirt_impl_prs_by_number: dict[int, dict[str, Any]] = {}
    for pr in kubevirt_prs:
        if not isinstance(pr, dict):
            continue
        pr_num = pr.get("number")
        if not pr_num:
            continue
        pr_url = pr.get("url") or pr.get("html_url") or f"https://github.com/kubevirt/kubevirt/pull/{pr_num}"
        if "enhancements" in pr_url:
            continue  # proposal PR, never an implementation PR
        pr_self_refs[pr_num] = pr.get("vep_issue_number")
        if pr.get("vep_issue_candidates"):
            pr_candidates[pr_num] = pr["vep_issue_candidates"]
        kubevirt_impl_prs_by_number[pr_num] = pr

    ownership = resolve_impl_pr_ownership(
        issue_bodies_by_id, pr_self_refs,
        known_issues=known_issue_numbers, pr_candidates=pr_candidates,
    )

    # Cross-referenced impl PRs per tracker: PRs the tracker links that the
    # ownership resolution does not place on it - listed under Post GA
    # cleanup, disclaimed as related work, in child-VEP lists, or owned by a
    # different tracker. The tracker's own previous-release PRs are NOT
    # related (they are its work, just not this cycle's): ownership, not the
    # cycle-filtered display list, decides.
    related_impl_by_vep: dict[int, set[int]] = {}
    for vep in veps:
        listed, cross_referenced = split_enumerated_impl_prs(issue_bodies_by_id.get(vep.tracking_issue_id, ""))
        related_impl_by_vep[vep.tracking_issue_id] = {
            pr_num
            for pr_num in listed | cross_referenced
            if ownership.get(pr_num, (None, False))[0] != vep.tracking_issue_id
        }

    impl_by_vep: dict[int, list[dict[str, Any]]] = {}
    for pr_num, pr in kubevirt_impl_prs_by_number.items():
        owner, conflict = ownership.get(pr_num, (None, False))
        if owner is None:
            continue
        pr_url = pr.get("url") or pr.get("html_url") or f"https://github.com/kubevirt/kubevirt/pull/{pr_num}"
        if conflict:
            log(
                f"Impl PR #{pr_num}: attribution conflict "
                f"(self-ref {pr.get('vep_issue_number')}) -> assigned VEP #{owner}",
                node="alert_formatting",
            )
        impl_by_vep.setdefault(owner, []).append({
            "number": pr_num,
            "url": pr_url,
            "_state": pr.get("state"),
            "_merged_at": pr.get("merged_at"),
        })

    # Widen: attribute issue-enumerated impl PRs that never appeared in
    # prs_index (e.g. old PRs beyond the ~1200-PR fetch window). They carry no
    # self-ref, so ownership was resolved purely from the enumerating issues
    # (unambiguous single issue -> that VEP). Real metadata is fetched below so
    # they still go through the same cycle-scoping filters as indexed PRs.
    already_placed = {p["number"] for prs in impl_by_vep.values() for p in prs}
    widened: list[tuple[int, int]] = []  # (pr_num, owner)
    for pr_num, (owner, conflict) in ownership.items():
        if pr_num in already_placed or pr_num in pr_self_refs:
            continue
        if owner is None:
            if conflict:
                log(
                    f"Impl PR #{pr_num}: enumerated by multiple in-scope issues "
                    "and absent from prs_index -> left unlinked",
                    node="alert_formatting",
                )
            continue
        widened.append((pr_num, owner))

    if widened:
        fetcher = pr_metadata_fetcher
        if fetcher is None:
            from services.indexer import fetch_pr_metadata_by_number
            fetcher = fetch_pr_metadata_by_number
        meta = fetcher(sorted({pr_num for pr_num, _ in widened}))
        for pr_num, owner in widened:
            m = meta.get(pr_num, {})
            if not m:
                log(
                    f"Impl PR #{pr_num}: could not fetch metadata for widened PR "
                    f"-> will be dropped by the cycle filter (unverifiable)",
                    node="alert_formatting",
                    level="WARNING",
                )
            impl_by_vep.setdefault(owner, []).append({
                "number": pr_num,
                "url": f"https://github.com/kubevirt/kubevirt/pull/{pr_num}",
                "_state": m.get("state"),
                "_merged_at": m.get("merged_at"),
                "_base_ref": m.get("base_ref"),
            })

    # ---- Proposal-PR ownership (same reciprocity model as impl PRs) ----
    # The PR's own tracking-issue reference and the tracker's enumerated
    # proposal-PR list reconcile exactly like impl PRs: both sides matching
    # wins, the PR's own declaration beats a foreign listing, and a tracker
    # listing with nothing competing owns a PR that declares nothing (an
    # unfilled template whose only link is the tracker's own list).
    enh_self_refs: dict[int, int | None] = {}
    enh_candidates: dict[int, list[int]] = {}
    for pr in enhancements_prs:
        if not isinstance(pr, dict) or not pr.get("number"):
            continue
        enh_self_refs[pr["number"]] = pr.get("vep_issue_number")
        if pr.get("vep_issue_candidates"):
            enh_candidates[pr["number"]] = pr["vep_issue_candidates"]
    proposal_ownership = resolve_proposal_pr_ownership(
        issue_bodies_by_id, enh_self_refs,
        known_issues=known_issue_numbers, pr_candidates=enh_candidates,
    )

    proposal_by_vep: dict[int, list[dict[str, Any]]] = {}
    for pr_num, (owner, _conflict) in proposal_ownership.items():
        if owner is None:
            continue
        enh_pr = enhancements_by_number.get(pr_num)
        if enh_pr is None:
            continue  # not indexed: widened below with fetched metadata
        proposal_by_vep.setdefault(owner, []).append({
            "number": pr_num,
            "url": f"https://github.com/kubevirt/enhancements/pull/{pr_num}",
            "_state": enh_pr.get("state"),
            "_merged_at": enh_pr.get("merged_at"),
        })

    # Widen: tracker-listed proposal PRs absent from the enhancements index
    # (a short listing) get their metadata fetched so the same cycle filter
    # applies to them.
    widened_proposals = [
        (pr_num, owner)
        for pr_num, (owner, _conflict) in proposal_ownership.items()
        if owner is not None and pr_num not in enhancements_by_number
    ]
    if widened_proposals:
        prop_fetcher = proposal_pr_metadata_fetcher
        if prop_fetcher is None:
            from services.indexer import fetch_pr_metadata_by_number

            def _fetch_proposal_meta(nums: list[int]) -> dict[int, dict[str, Any]]:
                return fetch_pr_metadata_by_number(nums, owner="kubevirt", repo="enhancements")

            prop_fetcher = _fetch_proposal_meta
        prop_meta = prop_fetcher(sorted({pr_num for pr_num, _ in widened_proposals}))
        for pr_num, owner in widened_proposals:
            m = prop_meta.get(pr_num, {})
            proposal_by_vep.setdefault(owner, []).append({
                "number": pr_num,
                "url": f"https://github.com/kubevirt/enhancements/pull/{pr_num}",
                "_state": m.get("state"),
                "_merged_at": m.get("merged_at"),
            })

    table_rows = []

    for vep in veps:
        # Proposal PRs from the precomputed one-PR-one-VEP ownership map.
        proposal_prs = [dict(p) for p in proposal_by_vep.get(vep.tracking_issue_id, [])]
        proposal_prs = sorted(proposal_prs, key=lambda p: p["number"])

        # Drop closed-unmerged proposal PRs (abandoned/superseded)
        proposal_prs = [
            p for p in proposal_prs
            if not ((p.get("_state") or "").lower() == "closed" and not p.get("_merged_at"))
        ]

        # Filter out proposal PRs merged before the current release cycle
        cycle_start_date_str = indexed_context.get("cycle_start_date")
        if cycle_start_date_str:
            cycle_start = date.fromisoformat(cycle_start_date_str)
            before_count = len(proposal_prs)
            filtered = []
            for p in proposal_prs:
                merged_date = _to_merged_date(p.get("_merged_at"))
                if merged_date is not None and merged_date <= cycle_start:
                    continue
                filtered.append(p)
            proposal_prs = filtered
            removed = before_count - len(proposal_prs)
            if removed:
                log(f"VEP {vep.name}: filtered {removed} pre-cycle proposal PR(s) (cycle start: {cycle_start_date_str})",
                    node="alert_formatting")

        # Strip internal fields, keeping the state metadata a board PR the
        # VEP data lacks carries into its fact sheet
        proposal_prs = [_public_pr_entry(p) for p in proposal_prs]

        # Implementation PRs: from the precomputed one-PR-one-VEP ownership map.
        impl_prs = [dict(p) for p in impl_by_vep.get(vep.tracking_issue_id, [])]
        impl_pr_numbers = {p["number"] for p in impl_prs}

        # Exclude impl PRs that are actually from the enhancements repo (proposal PRs)
        # Compare by URL since the same PR number can exist in both repos
        impl_prs = [p for p in impl_prs if "enhancements" not in p.get("url", "")]

        # Sort by PR number
        impl_prs = sorted(impl_prs, key=lambda x: x["number"])

        # Filter out closed-unmerged PRs (abandoned/superseded)
        before_count = len(impl_prs)
        filtered = []
        for p in impl_prs:
            state = p.get("_state", "")
            merged_at = p.get("_merged_at")
            if not state:
                pr_index_data = prs_by_number.get(p["number"])
                if pr_index_data:
                    state = pr_index_data.get("state", "")
                    merged_at = merged_at or pr_index_data.get("merged_at")
            if state == "closed" and not merged_at:
                impl_pr_numbers.discard(p["number"])
                continue
            filtered.append(p)
        impl_prs = filtered
        removed = before_count - len(impl_prs)
        if removed:
            log(f"VEP {vep.name}: filtered {removed} closed-unmerged impl PR(s)",
                node="alert_formatting")

        # Filter out backport PRs (targeting release branches, not main)
        before_count = len(impl_prs)
        filtered = []
        for p in impl_prs:
            pr_index_data = prs_by_number.get(p["number"])
            base_ref = (pr_index_data or {}).get("base_ref") or p.get("_base_ref")
            if base_ref and base_ref not in ("main", "master"):
                continue
            filtered.append(p)
        impl_prs = filtered
        removed = before_count - len(impl_prs)
        if removed:
            log(f"VEP {vep.name}: filtered {removed} backport impl PR(s)",
                node="alert_formatting")

        # Cycle-window filter. Open PRs are current-cycle candidates regardless
        # of age. A merged PR is previous-release work when it is on the
        # previous release branch by ancestry: merged to main at or before the
        # branch point, or backported to the branch before that release's GA
        # (services.release_membership.ReleaseBoundary.is_previous). A PR we
        # cannot verify as open or as merged in-window is dropped rather than
        # left stale on the board.
        if boundary is not None:
            before_count = len(impl_prs)
            filtered = []
            for p in impl_prs:
                state = p.get("_state")
                merged_at = p.get("_merged_at")
                if not state or merged_at is None:
                    idx = prs_by_number.get(p["number"])
                    if idx:
                        state = state or idx.get("state")
                        if merged_at is None:
                            merged_at = idx.get("merged_at")
                if state == "open":
                    filtered.append(p)
                    continue
                if _to_merged_date(merged_at) is not None and not boundary.is_previous(
                    p["number"], merged_at
                ):
                    filtered.append(p)
                    continue
                impl_pr_numbers.discard(p["number"])
            impl_prs = filtered
            removed = before_count - len(impl_prs)
            if removed:
                log(f"VEP {vep.name}: filtered {removed} previous-release impl PR(s) "
                    f"(boundary: {boundary.cutoff.isoformat()})",
                    node="alert_formatting")

        # Strip internal fields, keeping the state metadata a board PR the
        # VEP data lacks carries into its fact sheet
        impl_prs = [_public_pr_entry(p) for p in impl_prs]

        # Related impl PRs: PRs the tracker links but the ownership
        # resolution does not place on it (cross-referenced or owned by
        # another tracker).
        related_impl_prs = [
            {"number": pr_num, "url": f"https://github.com/kubevirt/kubevirt/pull/{pr_num}"}
            for pr_num in sorted(related_impl_by_vep.get(vep.tracking_issue_id, set()))
        ]

        table_rows.append({
            "vep_number": vep.tracking_issue_id,
            "vep_name": vep.name,
            "title": vep.title[:50] if vep.title else "",  # Truncate for readability
            "proposal_prs": proposal_prs,
            "impl_prs": impl_prs,
            "related_impl_prs": related_impl_prs,
            **row_verdict(vep),
        })

    # Log summary statistics (detailed table is logged in analyze_combined)
    red_count = sum(1 for row in table_rows if row["urgency"] == "RED")
    yellow_count = sum(1 for row in table_rows if row["urgency"] == "YELLOW")
    green_count = sum(1 for row in table_rows if row["urgency"] == "GREEN")
    log(
        f"VEP summary table built: {len(table_rows)} VEPs "
        f"(🔴 {red_count} RED, 🟡 {yellow_count} YELLOW, 🟢 {green_count} GREEN)",
        node="alert_formatting"
    )

    return table_rows


def format_pr_links_markdown(prs: list[dict[str, Any]]) -> str:
    """Format PR list as markdown links (for email alerts).

    Args:
        prs: List of {"number": int, "url": str}

    Returns:
        Comma-separated markdown links or "-" if empty
    """
    if not prs:
        return "-"

    links = [f"[#{pr['number']}]({pr['url']})" for pr in prs]
    return ", ".join(links)


def format_pr_links_slack(prs: list[dict[str, Any]]) -> str:
    """Format PR list as Slack mrkdwn links.

    Args:
        prs: List of {"number": int, "url": str}

    Returns:
        Comma-separated Slack links or "-" if empty
    """
    if not prs:
        return "-"

    links = [f"<{pr['url']}|#{pr['number']}>" for pr in prs]
    return ", ".join(links)


def format_pr_links_plain(prs: list[dict[str, Any]]) -> str:
    """Format PR list as plain text.

    Args:
        prs: List of {"number": int, "url": str}

    Returns:
        Comma-separated PR numbers or "-" if empty
    """
    if not prs:
        return "-"

    return ", ".join([f"#{pr['number']}" for pr in prs])


def format_pr_links_urls(prs: list[dict[str, Any]]) -> str:
    """Format PR list as full URLs for GitHub Projects V2 (auto-linked).

    Args:
        prs: List of {"number": int, "url": str}

    Returns:
        Comma-separated full URLs or "-" if empty
    """
    if not prs:
        return "-"

    return ", ".join(pr["url"] for pr in prs)


def board_field_values(row: dict[str, Any]) -> dict[str, str]:
    """The four agent-owned project board field values for a summary table row."""
    return {
        "Agent Urgency": row.get("urgency", ""),
        "Agent Comment": row.get("status_comment", ""),
        "Proposal PRs": format_pr_links_urls(row.get("proposal_prs", [])),
        "Impl PRs": format_pr_links_urls(row.get("impl_prs", [])),
    }


def build_markdown_table(table_rows: list[dict[str, Any]]) -> str:
    """Build markdown table from VEP summary data.

    Args:
        table_rows: Output from build_vep_summary_table()

    Returns:
        Markdown table string
    """
    if not table_rows:
        return "*No VEPs to display*"

    lines = []
    lines.append("| VEP # | Title | Proposal PR(s) | Impl PR(s) | Urgency | Status Comment |")
    lines.append("|-------|-------|----------------|------------|---------|----------------|")

    for row in table_rows:
        vep_num = row["vep_number"]
        title = row["title"]
        proposal_prs = format_pr_links_markdown(row["proposal_prs"])
        impl_prs = format_pr_links_markdown(row["impl_prs"])
        urgency = row["urgency"]
        status = row["status_comment"]

        # Add emoji for urgency
        urgency_emoji = {
            "RED": "🔴",
            "YELLOW": "🟡",
            "GREEN": "🟢",
        }.get(urgency, "⚪")

        lines.append(
            f"| {vep_num} | {title} | {proposal_prs} | {impl_prs} | {urgency_emoji} {urgency} | {status} |"
        )

    return "\n".join(lines)


def build_slack_table(table_rows: list[dict[str, Any]]) -> str:
    """Build Slack-formatted table from VEP summary data.

    Args:
        table_rows: Output from build_vep_summary_table()

    Returns:
        Slack mrkdwn formatted table string
    """
    if not table_rows:
        return "*No VEPs to display*"

    lines = []

    for row in table_rows:
        vep_num = row["vep_number"]
        vep_name = row["vep_name"]
        title = row["title"]
        proposal_prs = format_pr_links_slack(row["proposal_prs"])
        impl_prs = format_pr_links_slack(row["impl_prs"])
        urgency = row["urgency"]
        status = row["status_comment"]

        # Urgency emoji
        urgency_emoji = {
            "RED": ":red_circle:",
            "YELLOW": ":large_yellow_circle:",
            "GREEN": ":white_check_mark:",
        }.get(urgency, ":white_circle:")

        # VEP link
        vep_url = f"https://github.com/kubevirt/enhancements/issues/{vep_num}"
        vep_link = f"<{vep_url}|{vep_name}>"

        lines.append(
            f"{urgency_emoji} *{vep_link}* - {title}\n"
            f"   Proposal: {proposal_prs} | Impl: {impl_prs}\n"
            f"   Status: {status}"
        )

    return "\n\n".join(lines)


def get_phase_context_summary(indexed_context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Get phase context summary for alert subjects/headers.

    Args:
        indexed_context: Optional indexed context (will be fetched if not provided)

    Returns:
        {
            "phase": str,
            "phase_display": str (friendly name),
            "release": str,
            "days_to_ef": int or None,
            "days_to_cf": int or None,
            "days_to_ga": int or None,
            "deadline_text": str (e.g., "12 days to Code Freeze")
        }
    """
    from datetime import datetime

    if indexed_context is None:
        indexed_context = create_indexed_context(cache_max_age_minutes=60)

    phase = indexed_context.get("release_phase", "unknown")
    release = indexed_context.get("current_release", "unknown")
    deadlines = indexed_context.get("release_deadlines", {})

    # Friendly phase names
    phase_display_map = {
        "design": "Design Phase",
        "development": "Development Phase",
        "stabilization": "Stabilization Phase",
        "post_release": "Post-Release",
    }
    phase_display = phase_display_map.get(phase, phase.title())

    # Calculate days to deadlines
    now = datetime.now(UTC)
    days_to_ef = None
    days_to_cf = None
    days_to_ga = None

    if deadlines.get("enhancement_freeze"):
        try:
            ef_str = deadlines["enhancement_freeze"]
            if isinstance(ef_str, str) and ef_str.endswith('Z'):
                ef_str = ef_str[:-1] + '+00:00'
            ef_date = datetime.fromisoformat(ef_str)
            if ef_date.tzinfo is None:
                ef_date = ef_date.replace(tzinfo=UTC)
            days_to_ef = (ef_date - now).days
        except (ValueError, TypeError):
            pass

    if deadlines.get("code_freeze"):
        try:
            cf_str = deadlines["code_freeze"]
            if isinstance(cf_str, str) and cf_str.endswith('Z'):
                cf_str = cf_str[:-1] + '+00:00'
            cf_date = datetime.fromisoformat(cf_str)
            if cf_date.tzinfo is None:
                cf_date = cf_date.replace(tzinfo=UTC)
            days_to_cf = (cf_date - now).days
        except (ValueError, TypeError):
            pass

    if deadlines.get("ga"):
        try:
            ga_str = deadlines["ga"]
            if isinstance(ga_str, str) and ga_str.endswith('Z'):
                ga_str = ga_str[:-1] + '+00:00'
            ga_date = datetime.fromisoformat(ga_str)
            if ga_date.tzinfo is None:
                ga_date = ga_date.replace(tzinfo=UTC)
            days_to_ga = (ga_date - now).days
        except (ValueError, TypeError):
            pass

    # Build deadline text based on phase
    deadline_text = ""
    if phase == "design" and days_to_ef is not None:
        deadline_text = f"{days_to_ef} days to Enhancement Freeze"
    elif phase == "development" and days_to_cf is not None:
        deadline_text = f"{days_to_cf} days to Code Freeze"
    elif phase == "stabilization" and days_to_ga is not None:
        deadline_text = f"{days_to_ga} days to GA"

    return {
        "phase": phase,
        "phase_display": phase_display,
        "release": release,
        "days_to_ef": days_to_ef,
        "days_to_cf": days_to_cf,
        "days_to_ga": days_to_ga,
        "deadline_text": deadline_text,
    }
