"""VEP discovery node - fetches VEPs from indexed context.

Constructs VEPInfo objects directly from indexed data (board_veps, issues, files)
without using LLM, making it fast, reliable, and not subject to token limits.
"""

import re
from datetime import UTC, datetime
from typing import Any

from config.config import AGENT_BOARD_FIELDS, DEFAULT_RELEASE, KNOWN_SIGS
from services.attribution import resolve_impl_pr_ownership
from services.indexer import create_indexed_context
from services.utils import log
from state import PRInfo, VEPActivity, VEPCompliance, VEPInfo, VEPMilestone, VEPState


def _extract_vep_number_from_text(text: str) -> str | None:
    """Extract VEP number from text (e.g., 'VEP 176' -> 'vep-0176')."""
    if not text:
        return None
    match = re.search(r'vep[- ]?(\d+)', text, re.IGNORECASE)
    if match:
        return f"vep-{int(match.group(1)):04d}"
    return None


def _parse_owner_from_issue(issue: dict[str, Any]) -> str:
    """Extract owner from issue (assignee > author > 'unknown')."""
    # Priority: assignee > author
    assignee = issue.get("assignee")
    if assignee and isinstance(assignee, dict):
        return assignee.get("login", "unknown")

    author = issue.get("author")
    if author and isinstance(author, dict):
        return author.get("login", "unknown")

    return "unknown"


def _parse_sig_from_labels(labels: list[str]) -> str:
    """Extract SIG from labels (sig/compute, sig/network, sig/storage)."""
    for label in labels:
        if label.startswith("sig/"):
            sig = label.split("/", 1)[1]
            if sig in KNOWN_SIGS:
                return sig
    return "unknown"


def _parse_target_release_from_file(vep_file_content: str) -> str | None:
    """Extract target release from VEP file content."""
    if not vep_file_content:
        return None

    # Look for patterns like:
    # - Release: v1.8
    # - Target Release: v1.8
    # - targetRelease: v1.8
    # - This VEP targets alpha for version: 1.8 (kubevirt/enhancements#212 format)
    patterns = [
        r'targets\s+\w+\s+for\s+version:\s*v?([\d.]+)',
        r'target[- ]?release:\s*v?([\d.]+)',
        r'release:\s*v?([\d.]+)',
    ]

    for pattern in patterns:
        match = re.search(pattern, vep_file_content, re.IGNORECASE | re.MULTILINE)
        if match:
            version = match.group(1)
            # Normalize to v1.8 format
            return f"v{version}" if not version.startswith('v') else version

    return None


def _filter_veps(discovered_veps: list, vep_filter: list[str]) -> list:
    """Keep only the VEPs named by --veps tokens (debug subset).

    Tokens are tracking issue numbers ("491") or VEP names ("vep-0491",
    "VEP 491"). Returns the filtered list; logs what was kept so a subset
    run is visible in the logs.
    """
    filter_ids: set[int] = set()
    filter_names: set[str] = set()
    for token in vep_filter:
        token = token.strip()
        if not token:
            continue
        if token.isdigit():
            filter_ids.add(int(token))
            continue
        name = _extract_vep_number_from_text(token)
        if name:
            filter_names.add(name)
            filter_ids.add(int(name.removeprefix("vep-")))
        else:
            log(f"Could not parse VEP filter token: {token!r} (expected '491' or 'vep-0491')",
                node="fetch_veps", level="WARNING")

    kept = [
        vep for vep in discovered_veps
        if vep.tracking_issue_id in filter_ids or vep.name in filter_names
    ]
    log(f"VEP filter active: kept {len(kept)}/{len(discovered_veps)} VEP(s) "
        f"(filter: {', '.join(t.strip() for t in vep_filter if t.strip())})",
        node="fetch_veps", level="WARNING")
    if not kept:
        log("VEP filter matched no VEPs", node="fetch_veps", level="WARNING")
    return kept


def _create_vep_from_board_item(
    issue_number: int,
    board_vep: dict[str, Any],
    issues_by_number: dict[int, dict[str, Any]],
    vep_files_by_number: dict[str, dict[str, Any]],
    current_release: str
) -> VEPInfo | None:
    """Create VEPInfo from board item, enriching with issue and file data."""

    tracking_issue_id = int(issue_number)

    # Get corresponding issue
    issue = issues_by_number.get(tracking_issue_id)
    if not issue:
        log(f"No issue found for board VEP #{tracking_issue_id}, using board data only", node="fetch_veps", level="DEBUG")

    title = board_vep.get("title") or (issue.get("title") if issue else "Unknown VEP")
    # The VEP number is the tracking issue number. Titles can name another
    # number (tracker #525 is titled "VEP 519: ...").
    vep_number = f"vep-{tracking_issue_id:04d}"
    vep_file = vep_files_by_number.get(tracking_issue_id)

    # Parse owner (issue assignee/author > board assignee > unknown)
    owner = "unknown"
    if issue:
        owner = _parse_owner_from_issue(issue)
    elif board_vep.get("assignees"):
        assignees = board_vep.get("assignees", [])
        if assignees and len(assignees) > 0:
            owner = assignees[0] if isinstance(assignees[0], str) else assignees[0].get("login", "unknown")

    board_fields = board_vep.get("fields", {})

    # Parse SIG from labels
    labels = issue.get("labels", []) if issue else board_fields.get("Labels", [])
    owning_sig = _parse_sig_from_labels(labels)

    # Tracking issue state, "open" or "closed" (the board reports it upper-case)
    status = issue.get("state", "open") if issue else board_vep["state"].lower()

    # Parse timestamps
    created_at = datetime.fromisoformat(issue.get("created_at")) if issue and issue.get("created_at") else datetime.now(UTC)
    last_updated = datetime.fromisoformat(issue.get("updated_at")) if issue and issue.get("updated_at") else datetime.now(UTC)

    # Ensure timezone-aware (GitHub timestamps are UTC)
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=UTC)
    if last_updated.tzinfo is None:
        last_updated = last_updated.replace(tzinfo=UTC)

    # Calculate days since update
    days_since_update = (datetime.now(UTC) - last_updated).days

    # Parse target release from VEP file or use current release
    target_release = current_release
    if vep_file and vep_file.get("content"):
        parsed_release = _parse_target_release_from_file(vep_file["content"])
        if parsed_release:
            target_release = parsed_release

    # Build milestone from the human-set board fields. An empty field stays
    # "unset" / "unknown" - a guessed value would be presented as fact.
    milestone_status = board_fields.get("Status")

    # Skip VEPs that are removed from milestone or completed
    if milestone_status in ["Removed from Milestone", "Complete"]:
        log(f"Skipping VEP #{tracking_issue_id} ({title}) - status: {milestone_status}", node="fetch_veps", level="DEBUG")
        return None

    promotion_phase = board_fields.get("Promotion Phase")
    exception_phase = board_fields.get("Exception Phase", "None")
    target_stage = board_fields.get("Target Stage")

    current_milestone = VEPMilestone(
        version=current_release or "unknown",
        status=milestone_status if milestone_status in ['Proposed for consideration', 'Tracked', 'Unchanged', 'Removed from Milestone', 'Exception Required', 'At risk', 'Complete'] else 'unset',
        promotion_phase=promotion_phase if promotion_phase in ['Net New', 'Remaining', 'Graduating', 'Deprecation'] else 'unknown',
        exception_phase=exception_phase if exception_phase in ['Accepted', 'Pending', 'Rejected', 'Completed', 'None'] else 'None',
        target_stage=target_stage if target_stage in ['Alpha', 'Beta', 'Stable', 'Deprecation/Removal'] else 'unknown',
        all_code_prs_merged=False  # Will be determined by analyze_combined
    )

    compliance = VEPCompliance(
        tracker_closed=status == "closed",
        prs_linked=len(board_vep.get("impl_prs", [])) > 0,
        labels_valid=owning_sig != "unknown"
    )

    # Build activity
    activity = VEPActivity(
        last_activity=last_updated,
        days_since_update=days_since_update,
        review_lag_days=None  # Will be calculated by check_activity node
    )

    # Build implementation PRs from board data
    # Note: board_vep.impl_prs only has {number, url} from _parse_impl_prs_from_text
    # We create minimal PRInfo objects - full data will be fetched by check_activity if needed
    # IMPORTANT: Skip enhancements PRs - they are proposal PRs, not implementation PRs
    implementation_prs = []
    for pr_data in board_vep.get("impl_prs", []):
        if pr_data.get("number"):
            pr_url = pr_data.get("url", "")
            # Skip enhancements PRs (they are proposal PRs, not implementation PRs)
            if "enhancements" in pr_url:
                continue
            # Use current time as placeholder for required datetime fields
            # These will be updated when full PR data is fetched
            now = datetime.now(UTC)
            pr = PRInfo(
                number=pr_data.get("number"),
                title=f"PR #{pr_data.get('number')}",  # Placeholder title
                url=pr_url,
                state="unknown",  # Will be updated when fetched
                created_at=now,
                updated_at=now,
                author="unknown"
            )
            implementation_prs.append(pr)

    # Create VEPInfo
    vep_info = VEPInfo(
        tracking_issue_id=tracking_issue_id,
        name=vep_number,
        title=title,
        owner=owner,
        owning_sig=owning_sig,
        status=status,
        last_updated=last_updated,
        created_at=created_at,
        current_milestone=current_milestone,
        compliance=compliance,
        activity=activity,
        tracking_issue=None,  # Will be enriched by other nodes if needed
        enhancement_prs=[],  # Will be populated by other nodes
        implementation_prs=implementation_prs,
        target_release=target_release,
        board_fields={
            **board_vep,
            "fields": {k: v for k, v in board_fields.items() if k not in AGENT_BOARD_FIELDS},
        },
    )

    return vep_info


def _index_incomplete_alerts(warnings: list[str]) -> list[dict[str, Any]]:
    """Turn index-completeness signals into one general alert for the digest.

    An incomplete index silently corrupts every downstream judgment, so a
    short listing is surfaced like any other high-severity finding instead
    of living only in the log.
    """
    if not warnings:
        return []
    return [{
        "subject": "index_incomplete",
        "severity": "high",
        "vep_id": 0,
        "vep_name": "general",
        "vep_title": "",
        "title": f"GitHub index incomplete ({len(warnings)} source(s))",
        "message": ", ".join(warnings),
        "metadata": {"warnings": list(warnings)},
    }]


def fetch_veps_node(state: VEPState) -> Any:
    """Discover VEPs from indexed context.

    Constructs VEPInfo objects directly from board_veps, issues, and files
    without using LLM. Fast, reliable, and not subject to token limits.

    Process:
    1. Get indexed context (board_veps is source of truth)
    2. For each board VEP, create VEPInfo by merging:
       - board_veps: tracking_issue_id, impl_prs, board_fields
       - issues: title, owner, status, timestamps
       - vep_files: target_release from content
    3. Return all board-tracked VEPs
    """
    existing_veps = state.get("veps", [])
    existing_count = len(existing_veps)
    log(f"Fetching VEPs from indexed context | Current VEPs: {existing_count}", node="fetch_veps")

    last_check_times = state.get("last_check_times", {})
    last_check_times["fetch_veps"] = datetime.now(UTC)

    # Remove this task from queue
    next_tasks = state.get("next_tasks", [])
    if next_tasks and next_tasks[0] == "fetch_veps":
        next_tasks = next_tasks[1:]

    # Get indexed context
    log("Creating indexed context for VEP discovery", node="fetch_veps")
    index_cache_minutes = state.get("index_cache_minutes", 60)
    indexed_context = create_indexed_context(cache_max_age_minutes=index_cache_minutes)

    # A short listing (fewer items than the API's own total) must reach the
    # alert digest, not only the log: the whole cycle's judgments rest on
    # the index being complete.
    index_alerts = _index_incomplete_alerts(indexed_context.get("index_completeness") or [])
    if index_alerts:
        log(f"Index incomplete: {index_alerts[0]['message']}", node="fetch_veps", level="WARNING")

    # The indexed context is the single source of the current release: it is
    # the version the board items were read under, and a stale state value
    # (previous cycle, before a release switch) must not keep the cycle on
    # the previous release's board.
    current_release = indexed_context.get("current_release") or state.get("current_release") or DEFAULT_RELEASE

    # Get source data
    board_veps = indexed_context.get("board_veps", {})  # Dict[issue_number -> board_data]
    issues_index = indexed_context.get("issues_index", [])
    vep_files_index = indexed_context.get("vep_files_index", [])

    # Build lookups
    issues_by_number = {issue.get("number"): issue for issue in issues_index if issue.get("number")}
    vep_files_by_number = {}
    for vep_file in vep_files_index:
        vep_num = vep_file.get("vep_number")
        if vep_num:
            # Extract number from vep-0176 -> 176
            match = re.search(r'(\d+)', vep_num)
            if match:
                vep_files_by_number[int(match.group(1))] = vep_file

    # Build enhancements PR lookup by VEP issue number (for proposal PRs)
    enhancements_prs = indexed_context.get("enhancements_prs", [])
    enhancements_prs_by_vep = {}
    for pr in enhancements_prs:
        if isinstance(pr, dict) and pr.get("vep_issue_number"):
            vep_num = pr["vep_issue_number"]
            enhancements_prs_by_vep.setdefault(vep_num, []).append(pr)

    # Build kubevirt PR lookup for enriching implementation PRs with merge status
    prs_index = indexed_context.get("prs_index", [])
    kubevirt_prs_by_number = {}
    for pr in prs_index:
        if isinstance(pr, dict) and pr.get("number"):
            kubevirt_prs_by_number[pr["number"]] = pr

    log(f"Indexed context loaded: {len(board_veps)} board VEPs, {len(issues_by_number)} issues, {len(vep_files_by_number)} VEP files, {len(kubevirt_prs_by_number)} kubevirt PRs", node="fetch_veps")

    # Create VEPInfo objects from board VEPs
    discovered_veps = []
    for issue_number, board_vep in board_veps.items():
        vep_info = _create_vep_from_board_item(
            issue_number,
            board_vep,
            issues_by_number,
            vep_files_by_number,
            current_release
        )
        if vep_info:
            # Enrich implementation PRs with actual state from kubevirt prs_index
            # and filter out backport PRs (targeting non-main branches)
            enriched_impl_prs = []
            for pr in vep_info.implementation_prs:
                pr_data = kubevirt_prs_by_number.get(pr.number)
                if pr_data:
                    # Skip backport PRs (PRs targeting non-main branches like release-1.x)
                    base_ref = pr_data.get("base_ref")
                    if base_ref and base_ref not in ("main", "master"):
                        continue
                    pr.state = "merged" if pr_data.get("merged") else pr_data.get("state", pr.state)
                    pr.title = pr_data.get("title", pr.title)
                    pr.author = pr_data.get("author") or pr.author
                    if pr_data.get("url"):
                        pr.url = pr_data.get("html_url") or pr_data.get("url") or pr.url
                    if pr_data.get("created_at"):
                        try:
                            pr.created_at = datetime.fromisoformat(pr_data["created_at"])
                        except (ValueError, AttributeError):
                            pass
                    if pr_data.get("updated_at"):
                        try:
                            pr.updated_at = datetime.fromisoformat(pr_data["updated_at"])
                        except (ValueError, AttributeError):
                            pass
                    if pr_data.get("merged_at"):
                        try:
                            pr.merged_at = datetime.fromisoformat(pr_data["merged_at"])
                        except (ValueError, AttributeError):
                            pass
                    pr.labels = [l for l in (pr_data.get("labels") or []) if isinstance(l, str)]
                    pr.conversation = pr_data.get("conversation") or {}
                    enriched_impl_prs.append(pr)
                else:
                    log(f"VEP {vep_info.name}: dropping board PR #{pr.number} "
                        f"(not in prs_index, likely outside lookback window)",
                        node="fetch_veps")
            vep_info.implementation_prs = enriched_impl_prs

            # Also add implementation PRs discovered via vep_issue_number in prs_index
            existing_pr_numbers = {pr.number for pr in vep_info.implementation_prs}
            for pr_data in prs_index:
                if isinstance(pr_data, dict) and pr_data.get("vep_issue_number") == issue_number:
                    pr_num = pr_data.get("number")
                    pr_url = pr_data.get("html_url") or pr_data.get("url", "")
                    # Skip enhancements PRs (they are proposal PRs, not implementation PRs)
                    if "enhancements" in pr_url:
                        continue
                    # Skip backport PRs (PRs targeting non-main branches like release-1.x)
                    base_ref = pr_data.get("base_ref")
                    if base_ref and base_ref not in ("main", "master"):
                        continue
                    if pr_num and pr_num not in existing_pr_numbers:
                        existing_pr_numbers.add(pr_num)
                        now = datetime.now(UTC)
                        created = now
                        updated = now
                        try:
                            if pr_data.get("created_at"):
                                created = datetime.fromisoformat(pr_data["created_at"])
                            if pr_data.get("updated_at"):
                                updated = datetime.fromisoformat(pr_data["updated_at"])
                        except (ValueError, AttributeError):
                            pass
                        merged_at = None
                        if pr_data.get("merged_at"):
                            try:
                                merged_at = datetime.fromisoformat(pr_data["merged_at"])
                            except (ValueError, AttributeError):
                                pass
                        pr = PRInfo(
                            number=pr_num,
                            title=pr_data.get("title", f"PR #{pr_num}"),
                            url=pr_url or f"https://github.com/kubevirt/kubevirt/pull/{pr_num}",
                            state="merged" if pr_data.get("merged") else pr_data.get("state", "unknown"),
                            created_at=created,
                            updated_at=updated,
                            author=pr_data.get("author") or "unknown",
                            merged_at=merged_at,
                            labels=[l for l in (pr_data.get("labels") or []) if isinstance(l, str)],
                            conversation=pr_data.get("conversation") or {},
                        )
                        vep_info.implementation_prs.append(pr)

            # Also add implementation PRs from vep_to_pr_mappings (maps PRs by "vep-62" patterns in title/body)
            # Note: vep_to_pr_mappings matches VEP mentions in both title AND body.
            # Body mentions can be false positives (e.g., "depends on VEP-104" in a VEP-141 PR).
            # Skip PRs whose title clearly indicates a DIFFERENT VEP.
            vep_to_pr_mappings = indexed_context.get("vep_to_pr_mappings", {})
            vep_key = str(issue_number)
            title_vep_pattern = re.compile(r'vep[-\s#]?0*(\d+)', re.IGNORECASE)
            for pr_data in vep_to_pr_mappings.get(vep_key, []):
                pr_num = pr_data.get("number")
                pr_url = pr_data.get("url", "")
                if "enhancements" in pr_url:
                    continue
                # Skip backport PRs (PRs targeting non-main branches like release-1.x)
                # vep_to_pr_mappings may lack base_ref; fall back to prs_index
                base_ref = pr_data.get("base_ref")
                if not base_ref and pr_num:
                    idx = kubevirt_prs_by_number.get(pr_num)
                    if idx:
                        base_ref = idx.get("base_ref")
                if base_ref and base_ref not in ("main", "master"):
                    continue
                # Skip if PR title references a different VEP number
                pr_title = pr_data.get("title", "")
                title_vep_matches = title_vep_pattern.findall(pr_title)
                if title_vep_matches and str(issue_number) not in title_vep_matches:
                    continue
                if pr_num and pr_num not in existing_pr_numbers:
                    existing_pr_numbers.add(pr_num)
                    now = datetime.now(UTC)
                    created = now
                    updated = now
                    merged_at = None
                    try:
                        if pr_data.get("created_at"):
                            created = datetime.fromisoformat(pr_data["created_at"])
                        if pr_data.get("updated_at"):
                            updated = datetime.fromisoformat(pr_data["updated_at"])
                        if pr_data.get("merged_at"):
                            merged_at = datetime.fromisoformat(pr_data["merged_at"])
                    except (ValueError, AttributeError):
                        pass
                    # vep_to_pr_mappings entries lack conversation/labels; fall back to prs_index
                    conversation = pr_data.get("conversation")
                    labels = [l for l in (pr_data.get("labels") or []) if isinstance(l, str)]
                    if pr_num:
                        idx = kubevirt_prs_by_number.get(pr_num)
                        if idx:
                            conversation = conversation or idx.get("conversation")
                            labels = labels or [l for l in (idx.get("labels") or []) if isinstance(l, str)]
                    pr = PRInfo(
                        number=pr_num,
                        title=pr_data.get("title", f"PR #{pr_num}"),
                        url=pr_url or f"https://github.com/kubevirt/kubevirt/pull/{pr_num}",
                        state="merged" if pr_data.get("merged") else pr_data.get("state", "unknown"),
                        created_at=created,
                        updated_at=updated,
                        author="unknown",
                        merged_at=merged_at,
                        labels=labels,
                        conversation=conversation or {},
                    )
                    vep_info.implementation_prs.append(pr)

            # Populate enhancement PRs (proposal PRs from kubevirt/enhancements)
            try:
                issue_num_int = int(issue_number)
            except (ValueError, TypeError):
                issue_num_int = issue_number
            for pr_data in enhancements_prs_by_vep.get(issue_num_int, []):
                now = datetime.now(UTC)
                created = now
                updated = now
                merged_at = None
                try:
                    if pr_data.get("created_at"):
                        created = datetime.fromisoformat(pr_data["created_at"])
                    if pr_data.get("updated_at"):
                        updated = datetime.fromisoformat(pr_data["updated_at"])
                    if pr_data.get("merged_at"):
                        merged_at = datetime.fromisoformat(pr_data["merged_at"])
                except (ValueError, AttributeError):
                    pass
                pr_state = (pr_data.get("state") or "unknown").lower()
                pr = PRInfo(
                    number=pr_data.get("number"),
                    title=pr_data.get("title", ""),
                    url=pr_data.get("html_url") or pr_data.get("url", ""),
                    state=pr_state,
                    created_at=created,
                    updated_at=updated,
                    author="unknown",
                    merged_at=merged_at,
                    conversation=pr_data.get("conversation") or {},
                )
                vep_info.enhancement_prs.append(pr)

            # Update all_code_prs_merged based on enriched PR states
            if vep_info.implementation_prs:
                all_merged = all(pr.state == "merged" for pr in vep_info.implementation_prs)
                vep_info.current_milestone.all_code_prs_merged = all_merged
                merged_count = sum(1 for pr in vep_info.implementation_prs if pr.state == "merged")
                total_count = len(vep_info.implementation_prs)
                if merged_count > 0:
                    log(f"  VEP #{issue_number} ({vep_info.name}): {merged_count}/{total_count} impl PRs merged", node="fetch_veps", level="DEBUG")

            discovered_veps.append(vep_info)

    # ---- Cross-VEP impl-PR reconciliation (one PR -> one VEP) ----
    # Each VEP's implementation_prs above was gathered independently per VEP:
    # board data (per-issue body enumeration via board_vep["impl_prs"]),
    # prs_index self-references, and title-based vep_to_pr_mappings - with no
    # cross-VEP dedup. The same impl PR can be enumerated by more than one
    # tracking issue's body (e.g. both VEP 25's and VEP 416's issues linking
    # PR #18750), which double-lists it across VEPs. Reuse the same
    # reconciliation nodes/alert_formatting.py applies to the clean summary
    # table so the two call sites can't drift apart.
    # Tracker bodies come from the board query (the reliable transport, same
    # content as the issue) with the issue index as fallback. Board keys may
    # be int (in-memory) or str (after a JSON cache round-trip), so look up
    # both, as the other board readers do.
    issue_bodies_by_id = {}
    for vep_info in discovered_veps:
        board_vep = (board_veps.get(vep_info.tracking_issue_id)
                     or board_veps.get(str(vep_info.tracking_issue_id)))
        issue = issues_by_number.get(vep_info.tracking_issue_id)
        issue_bodies_by_id[vep_info.tracking_issue_id] = (
            (board_vep or {}).get("body")
            or (issue or {}).get("body")
            or (issue or {}).get("body_preview")
            or ""
        )
    pr_self_refs = {
        pr_num: pr_data.get("vep_issue_number")
        for pr_num, pr_data in kubevirt_prs_by_number.items()
    }
    ownership = resolve_impl_pr_ownership(issue_bodies_by_id, pr_self_refs)

    for vep_info in discovered_veps:
        reconciled_prs = []
        for pr in vep_info.implementation_prs:
            owner, conflict = ownership.get(pr.number, (None, False))
            if owner == vep_info.tracking_issue_id or (owner is None and not conflict):
                reconciled_prs.append(pr)
            else:
                reason = f"owned by VEP #{owner}" if owner is not None else "ambiguous cross-issue attribution"
                log(f"VEP {vep_info.name}: dropping impl PR #{pr.number} ({reason}, reconciliation)",
                    node="fetch_veps")
        if len(reconciled_prs) != len(vep_info.implementation_prs):
            vep_info.implementation_prs = reconciled_prs
            if reconciled_prs:
                all_merged = all(pr.state == "merged" for pr in reconciled_prs)
                vep_info.current_milestone.all_code_prs_merged = all_merged
            else:
                vep_info.current_milestone.all_code_prs_merged = False

    # ---- Debug subset filter (--veps) ----
    # Applied after reconciliation so the filtered VEPs still get fully
    # reconciled impl-PR lists. Runs on a subset never touch the board,
    # sheets, or notifications (main.py forces the skip flags).
    vep_filter = state.get("vep_filter") or []
    if vep_filter:
        discovered_veps = _filter_veps(discovered_veps, vep_filter)

    # Log summary
    log("="*80, node="fetch_veps")
    log("VEP DISCOVERY SUMMARY", node="fetch_veps")
    log("="*80, node="fetch_veps")
    log(f"Total VEPs discovered: {len(discovered_veps)}", node="fetch_veps")
    log(f"  - Source: {len(board_veps)} VEPs from project board", node="fetch_veps")
    log(f"  - Enriched with: {len(issues_by_number)} issues, {len(vep_files_by_number)} VEP files", node="fetch_veps")

    if discovered_veps:
        # Status breakdown
        open_count = sum(1 for vep in discovered_veps if vep.status == "open")
        closed_count = len(discovered_veps) - open_count
        log(f"  - Status: {open_count} open, {closed_count} closed", node="fetch_veps")

        # SIG breakdown
        sig_counts = {}
        for vep in discovered_veps:
            sig_counts[vep.owning_sig] = sig_counts.get(vep.owning_sig, 0) + 1
        sig_breakdown = ", ".join([f"{sig}: {count}" for sig, count in sorted(sig_counts.items())])
        log(f"  - SIG breakdown: {sig_breakdown}", node="fetch_veps")

        # Discovered VEP list
        vep_names = sorted([vep.name for vep in discovered_veps])
        log(f"  - Discovered VEPs: {', '.join(vep_names)}", node="fetch_veps")

    log("="*80, node="fetch_veps")

    return {
        "veps": discovered_veps,
        "current_release": current_release,
        "last_check_times": last_check_times,
        "next_tasks": next_tasks,
        "sheets_need_update": True,
        **({"alerts": index_alerts} if index_alerts else {}),
    }
