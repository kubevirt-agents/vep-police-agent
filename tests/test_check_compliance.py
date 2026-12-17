"""check_compliance fetches label and template facts only.

PR facts come from the attribution layer alone: a fetch LLM listing a VEP's
PRs (or its proposal's reviewers) was a second, unattributed PR source that
the analysis read as truth.
"""

from types import SimpleNamespace
from unittest.mock import patch

from nodes.check_compliance import check_compliance_node
from services.response_models import FetchResponse


def test_fetch_prompt_asks_for_no_pr_lists():
    vep = SimpleNamespace(tracking_issue_id=4242, name="vep-4242", title="Synthetic VEP",
                          tracking_issue=None, enhancement_prs=[])

    with patch("nodes.check_compliance.invoke_llm_fetch",
               return_value=FetchResponse(context_updates=[])) as fetch:
        check_compliance_node({"veps": [vep], "last_check_times": {}})

    _node, _context, system_prompt, user_prompt, _model = fetch.call_args.args
    prompt = f"{system_prompt}\n{user_prompt}"
    for pr_field in ("implementation_prs", "docs_pr", "pr_number", "pr_state", "reviewers"):
        assert pr_field not in prompt
    for kept in ("sig_labels", "release_labels", "has_test_plan"):
        assert kept in prompt
