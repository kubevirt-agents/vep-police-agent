"""Compliance context fetch node - fetches compliance-related data for VEPs.

This is a FETCH node - it only gathers raw data, NO analysis.
Analysis is done by analyze_combined which has access to ALL context at once.
"""

import json
from datetime import UTC, datetime
from typing import Any

from services.llm_helper import invoke_llm_fetch
from services.response_models import FetchResponse
from services.utils import log
from state import VEPState

# The compliance facts this node fetches - the only keys of
# vep.context.compliance the analysis reads. PR facts are not among them:
# PR sets come from the attribution layer alone.
COMPLIANCE_FIELDS = (
    "sig_labels", "release_labels", "other_labels",
    "has_motivation_section", "has_design_section", "has_api_section", "has_test_plan",
)


def check_compliance_node(state: VEPState) -> Any:
    """Fetch compliance-related context for VEPs.

    This is a FETCH node using lightweight LLM. It:
    1. Fetches the tracking issue's labels from GitHub
    2. Checks VEP template completeness indicators
    3. Stores raw compliance data in vep.context.compliance

    NO analysis is done here - that's handled by analyze_combined.
    """
    veps = state.get("veps", [])
    veps_count = len(veps)
    log(f"Fetching compliance context for {veps_count} VEP(s)", node="check_compliance")

    last_check_times = state.get("last_check_times", {})
    last_check_times["check_compliance"] = datetime.now(UTC)

    if not veps:
        return {
            "last_check_times": last_check_times,
        }

    # Build system prompt - FETCH ONLY, no analysis
    system_prompt = """You are a lightweight data fetcher for VEP compliance information.

Your task is to FETCH raw data only - do NOT analyze or generate alerts.

FETCH TASKS for each VEP:
1. Check tracking issue labels:
   - sig_labels: list of SIG labels (sig/compute, sig/network, sig/storage)
   - release_labels: list of release labels (v1.8, etc.)
   - other_labels: list of other relevant labels

2. Template completeness indicators (from the proposal or issue content):
   - has_motivation_section: bool
   - has_design_section: bool
   - has_api_section: bool
   - has_test_plan: bool

IMPORTANT: Do NOT analyze, do NOT judge compliance, do NOT make recommendations.
Just fetch the raw data. Compliance analysis is done by a separate node.

Return context_updates with the raw compliance data for each VEP."""

    # Serialize minimal state for LLM
    context = {
        "veps": [{"tracking_issue_id": vep.tracking_issue_id, "name": vep.name, "title": vep.title,
                  "tracking_issue": vep.tracking_issue.model_dump() if vep.tracking_issue else None,
                  "enhancement_prs": [pr.model_dump() for pr in vep.enhancement_prs]} for vep in veps],
    }

    user_prompt = f"""Fetch compliance context for these VEPs:

{json.dumps(context, indent=2, default=str)}

For each VEP, use GitHub MCP tools to fetch the issue and proposal content and return context_updates with:
- sig_labels, release_labels, other_labels
- has_motivation_section, has_design_section, has_api_section, has_test_plan"""

    # Invoke lightweight LLM to fetch data
    result = invoke_llm_fetch("check_compliance", context, system_prompt, user_prompt, FetchResponse)

    # Store context updates for merge node to apply
    context_by_id = {cu.tracking_issue_id: cu.context_data for cu in result.context_updates}

    # Store in vep_updates_by_check for merge node
    vep_updates_by_check = state.get("vep_updates_by_check", {})
    vep_updates_by_check["check_compliance"] = {"context_field": "compliance", "updates": context_by_id}

    log(f"Fetched compliance context for {len(context_by_id)} VEP(s)", node="check_compliance")

    return {
        "last_check_times": last_check_times,
        "vep_updates_by_check": vep_updates_by_check,
    }
