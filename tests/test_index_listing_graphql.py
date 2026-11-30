"""GraphQL is the primary source for the VEP index listings.

The MCP GitHub server's search results carry no pull_request.merged_at
(server 2.2.0), so every kubevirt PR found via search was marked unmerged,
and the MCP issue search is subject to REST search rate limits. The GraphQL
listings go through the same client the board query already uses, carry
labels, isDraft, mergedAt and file paths, and report their own totalCount
so a short listing is recorded as INDEX_INCOMPLETE instead of silently
shrinking the index.
"""

import re
from datetime import UTC, datetime
from typing import Any

import nodes.fetch_veps as fetch_veps_module
from services import indexer


def _gql_issue(number, state="OPEN", title=None, body="", labels=(), assignees=(), author="author-login"):
    return {
        "number": number,
        "title": title or f"VEP {number}: a proposal",
        "state": state,
        "body": body,
        "url": f"https://github.com/kubevirt/enhancements/issues/{number}",
        "createdAt": "2026-02-01T00:00:00Z",
        "updatedAt": "2026-02-02T00:00:00Z",
        "author": {"login": author},
        "assignees": {"nodes": [{"login": a} for a in assignees]},
        "labels": {"nodes": [{"name": l} for l in labels]},
    }


def _gql_pr(number, state="OPEN", merged=False, merged_at=None, is_draft=False,
            title=None, body="", labels=(), file_paths=()):
    return {
        "number": number,
        "title": title or f"VEP {number}: a proposal",
        "state": state,
        "body": body,
        "url": f"https://github.com/kubevirt/enhancements/pull/{number}",
        "isDraft": is_draft,
        "merged": merged,
        "mergedAt": merged_at,
        "createdAt": "2026-02-01T00:00:00Z",
        "updatedAt": "2026-02-02T00:00:00Z",
        "author": {"login": "author"},
        "labels": {"nodes": [{"name": l} for l in labels]},
        "files": {"nodes": [{"path": p} for p in file_paths]},
        "baseRefName": "main",
    }


def _forbid_mcp(monkeypatch):
    def _fail(*names):
        raise AssertionError("MCP tools must not be used when GraphQL succeeds")
    monkeypatch.setattr(indexer, "get_mcp_tools_by_name", _fail)


def _stub_graphql(monkeypatch, issues=None, prs=None, search=None):
    """Point the indexer's GraphQL fetchers at canned results (None = error)."""
    if issues is not None:
        monkeypatch.setattr(indexer, "fetch_repository_issues", lambda owner, repo: issues, raising=False)
    if prs is not None:
        monkeypatch.setattr(indexer, "fetch_repository_pull_requests",
                            lambda owner, repo: prs, raising=False)
    if search is not None:
        monkeypatch.setattr(indexer, "search_pull_requests", lambda query: search, raising=False)


class TestEnhancementsIssuesListing:
    def test_prefers_graphql_over_mcp(self, monkeypatch):
        _forbid_mcp(monkeypatch)
        _stub_graphql(monkeypatch, issues={"nodes": [_gql_issue(7)], "totalCount": 1})

        issues = indexer.index_enhancements_issues(days_back=None)

        assert [i["number"] for i in issues] == [7]

    def test_maps_graphql_fields(self, monkeypatch):
        _forbid_mcp(monkeypatch)
        node = _gql_issue(
            7, state="CLOSED", title="VEP 7: thing", body="issue body text",
            labels=("sig/compute", "kind/tracker"), assignees=("alice", "bob"), author="carol",
        )
        _stub_graphql(monkeypatch, issues={"nodes": [node], "totalCount": 1})

        (issue,) = indexer.index_enhancements_issues(days_back=None)

        assert issue["title"] == "VEP 7: thing"
        assert issue["state"] == "closed"
        assert issue["labels"] == ["sig/compute", "kind/tracker"]
        assert issue["assignee"] == "alice"
        assert issue["author"] == "carol"
        assert issue["body"] == "issue body text"
        assert issue["body_preview"] == "issue body text"
        assert issue["created_at"] == "2026-02-01T00:00:00Z"
        assert issue["updated_at"] == "2026-02-02T00:00:00Z"
        assert issue["url"].endswith("/issues/7")
        assert issue["is_vep_related"] is True

    def test_short_listing_is_recorded_incomplete(self, monkeypatch):
        _forbid_mcp(monkeypatch)
        _stub_graphql(monkeypatch, issues={"nodes": [_gql_issue(7)], "totalCount": 200})

        signals: list[str] = []
        indexer.index_enhancements_issues(days_back=None, completeness=signals)

        assert len(signals) == 1
        assert "1 of 200" in signals[0]


class TestEnhancementsPrsListing:
    def test_maps_labels_draft_merge_and_file_paths(self, monkeypatch):
        _forbid_mcp(monkeypatch)
        merged_pr = _gql_pr(
            531, state="MERGED", merged=True, merged_at="2026-03-01T00:00:00Z",
            labels=("lgtm", "approved"),
            body="Tracking issue: https://github.com/kubevirt/enhancements/issues/418",
            file_paths=("veps/sig-compute/418-thing/vep.md",),
        )
        draft_pr = _gql_pr(532, is_draft=True)
        _stub_graphql(monkeypatch, prs={"nodes": [merged_pr, draft_pr], "totalCount": 2})

        prs = indexer.index_enhancements_prs(days_back=None, fetch_reviews=False)

        by_number = {p["number"]: p for p in prs}
        assert by_number[531]["state"] == "merged"
        assert by_number[531]["merged"] is True
        assert by_number[531]["merged_at"] == "2026-03-01T00:00:00Z"
        assert by_number[531]["labels"] == ["lgtm", "approved"]
        assert by_number[531]["file_paths"] == ["veps/sig-compute/418-thing/vep.md"]
        assert by_number[531]["vep_issue_number"] == 418
        assert by_number[532]["is_draft"] is True
        assert by_number[532]["state"] == "open"
        assert by_number[532]["merged"] is False

    def test_short_listing_is_recorded_incomplete(self, monkeypatch):
        _forbid_mcp(monkeypatch)
        _stub_graphql(monkeypatch, prs={"nodes": [_gql_pr(531)], "totalCount": 358})

        signals: list[str] = []
        indexer.index_enhancements_prs(days_back=None, fetch_reviews=False, completeness=signals)

        assert len(signals) == 1
        assert "1 of 358" in signals[0]


class TestKubevirtPrSearch:
    def test_uses_graphql_and_carries_real_merged_at(self, monkeypatch):
        _forbid_mcp(monkeypatch)
        node = _gql_pr(
            19903, state="MERGED", merged=True, merged_at="2026-05-01T00:00:00Z",
            title="Run replicas: fix the thing",
            body="Implements https://github.com/kubevirt/enhancements/issues/489",
        )
        _stub_graphql(monkeypatch, search={"nodes": [node], "totalCount": 1})

        prs = indexer._search_kubevirt_prs_referencing_veps()

        assert [p["number"] for p in prs] == [19903]
        assert prs[0]["merged"] is True
        assert prs[0]["merged_at"] == "2026-05-01T00:00:00Z"
        assert prs[0]["state"] == "merged"
        assert prs[0]["vep_issue_number"] == 489
        assert prs[0]["base_ref"] == "main"

    def test_queries_are_date_windowed_down_to_the_floor(self):
        queries = indexer._kubevirt_pr_search_queries(now=datetime(2026, 11, 30, tzinfo=UTC))

        assert queries, "no search queries generated"
        windows = []
        for query in queries:
            m = re.search(r"created:>=(\S+) created:<(\S+)", query)
            assert m, f"query is not date-windowed: {query}"
            windows.append((m.group(1), m.group(2)))

        # Three phrase families, each tiled over the same contiguous windows.
        for i, phrase in enumerate(('"kubevirt/enhancements/issues"', '"Tracking issue:"', '"VEP Tracker:"')):
            assert phrase in queries[i]
            family = windows[i::3]
            starts = [w[0] for w in family]
            ends = [w[1] for w in family]
            # Newest window ends today, oldest starts at the floor, no gaps.
            assert ends[0] == "2026-11-30"
            assert starts[-1] == indexer.SEARCH_WINDOW_FLOOR.isoformat()
            assert all(starts[k] == ends[k + 1] for k in range(len(starts) - 1))

    def test_result_cap_is_recorded_incomplete(self, monkeypatch):
        _forbid_mcp(monkeypatch)
        monkeypatch.setattr(indexer, "_kubevirt_pr_search_queries", lambda: ['repo:kubevirt/kubevirt is:pr "x"'])
        _stub_graphql(monkeypatch, search={"nodes": [_gql_pr(1, title="A fix")], "totalCount": 1500})

        signals: list[str] = []
        indexer._search_kubevirt_prs_referencing_veps(completeness=signals)

        assert len(signals) == 1
        assert "1 of 1500" in signals[0]

    def test_query_failure_is_recorded_incomplete(self, monkeypatch):
        _forbid_mcp(monkeypatch)
        monkeypatch.setattr(indexer, "_kubevirt_pr_search_queries", lambda: ['repo:kubevirt/kubevirt is:pr "x"'])
        _stub_graphql(monkeypatch, search={"nodes": [], "totalCount": None})

        signals: list[str] = []
        indexer._search_kubevirt_prs_referencing_veps(completeness=signals)

        assert len(signals) == 1
        assert "search failed" in signals[0]


class TestIndexIncompleteAlert:
    def test_fetch_veps_emits_one_general_alert(self, monkeypatch):
        def _context() -> dict[str, Any]:
            return {
                "current_release": "v1.10",
                "board_veps": {},
                "issues_index": [],
                "vep_files_index": [],
                "enhancements_prs": [],
                "prs_index": [],
                "vep_to_pr_mappings": {},
                "index_completeness": ["kubevirt/enhancements issues: indexed 1 of 200"],
            }

        monkeypatch.setattr(fetch_veps_module, "create_indexed_context",
                            lambda cache_max_age_minutes=60: _context())

        result = fetch_veps_module.fetch_veps_node({})

        (alert,) = result["alerts"]
        assert alert["vep_id"] == 0
        assert alert["vep_name"] == "general"
        assert alert["severity"] == "high"
        assert "indexed 1 of 200" in alert["message"]
