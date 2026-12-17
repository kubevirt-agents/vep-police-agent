"""Pagination tests for the GitHub MCP listings in services.indexer.

The GitHub MCP server reads the page size from `perPage` and ignores
`per_page`, so a call passing `per_page=100` gets 30 items per page. The fake
server below always serves 30 items per page, whatever size is requested, so a
listing loop that stops on a page shorter than it asked for, or at a page cap
sized for 100 per page, drops the oldest items.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest

from services import indexer

PAGE_SIZE = 30
# kubevirt/enhancements size when the index window bug was found.
ENHANCEMENTS_PRS = 353
OPEN_ISSUES = 112
CLOSED_ISSUES = 80


@dataclass
class _FakeTool:
    name: str
    func: Callable[..., Any]


def _pr(number: int) -> dict[str, Any]:
    return {
        "number": number,
        "title": f"PR {number}",
        "state": "closed",
        "body": "",
        "html_url": f"https://github.com/kubevirt/repo/pull/{number}",
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-02T00:00:00Z",
        "merged_at": None,
    }


def _issue(number: int, state: str) -> dict[str, Any]:
    return {
        "number": number,
        "title": f"VEP {number}: tracker" if number % 2 else f"Issue {number}",
        "state": state,
        "body": "",
        "labels": [],
        "user": {"login": "author"},
        "html_url": f"https://github.com/kubevirt/enhancements/issues/{number}",
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-02T00:00:00Z",
    }


class _FakeGitHub:
    """GitHub MCP server stand-in: PAGE_SIZE items per page, every call recorded."""

    def __init__(self, enhancements_prs=ENHANCEMENTS_PRS, search_fails=False):
        self.calls: list[dict[str, Any]] = []
        self.prs = {
            "enhancements": [_pr(n) for n in range(enhancements_prs, 0, -1)],
            "kubevirt": [_pr(n) for n in range(45, 0, -1)],
        }
        self.issues = [
            _issue(n, "open" if n > CLOSED_ISSUES else "closed")
            for n in range(OPEN_ISSUES + CLOSED_ISSUES, 0, -1)
        ]
        self.search_fails = search_fails

    def tools(self) -> list[_FakeTool]:
        return [
            _FakeTool("list_pull_requests", self.list_pull_requests),
            _FakeTool("search_issues", self.search_issues),
            _FakeTool("list_issues", self.list_issues),
        ]

    @staticmethod
    def _page(items: list, kwargs: dict) -> list:
        start = (int(kwargs.get("page") or 1) - 1) * PAGE_SIZE
        return items[start:start + PAGE_SIZE]

    def list_pull_requests(self, **kwargs):
        self.calls.append(kwargs)
        return json.dumps(self._page(self.prs[kwargs["repo"]], kwargs))

    def search_issues(self, **kwargs):
        self.calls.append(kwargs)
        if self.search_fails:
            return "failed to search issues: 403 API rate limit exceeded"
        query = kwargs["query"]
        hits = [
            i for i in self.issues
            if f"is:{i['state']}" in query and ("VEP in:title" not in query or "VEP" in i["title"])
        ]
        return json.dumps({"total_count": len(hits), "incomplete_results": False, "items": self._page(hits, kwargs)})

    def list_issues(self, **kwargs):
        self.calls.append(kwargs)
        if "state" in kwargs and kwargs["state"].upper() not in ("OPEN", "CLOSED"):
            return 'validating "arguments": validating /properties/state: enum: ALL does not equal any of: [OPEN CLOSED]'
        start = int(kwargs.get("after") or 0)
        end = start + PAGE_SIZE
        return json.dumps({
            "issues": self.issues[start:end],
            "totalCount": len(self.issues),
            "pageInfo": {"hasNextPage": end < len(self.issues), "endCursor": str(end)},
        })


@pytest.fixture
def github(monkeypatch):
    """Install a _FakeGitHub as the GitHub MCP server, sized by keyword overrides."""
    def install(**overrides):
        fake = _FakeGitHub(**overrides)
        monkeypatch.setattr(indexer, "get_mcp_tools_by_name", lambda *names: fake.tools())
        # These tests target the MCP fallback paths, so the GraphQL listings
        # (the primary source) must report failure instead of hitting the
        # network.
        monkeypatch.setattr(indexer, "fetch_repository_issues",
                            lambda owner, repo: {"nodes": [], "totalCount": None}, raising=False)
        monkeypatch.setattr(indexer, "fetch_repository_pull_requests",
                            lambda owner, repo: {"nodes": [], "totalCount": None}, raising=False)
        monkeypatch.setattr(indexer, "search_pull_requests",
                            lambda query: {"nodes": [], "totalCount": None}, raising=False)
        return fake
    return install


def _enhancements_prs():
    return indexer.index_enhancements_prs(days_back=None, fetch_reviews=False)


def _kubevirt_prs():
    return indexer.index_kubevirt_prs(days_back=None, fetch_reviews=False)


def _enhancements_issues():
    return indexer.index_enhancements_issues(days_back=None)


@pytest.mark.parametrize("index_fn", [_enhancements_prs, _kubevirt_prs, _enhancements_issues])
def test_listing_sets_page_size_with_perPage(github, index_fn):
    fake = github()
    index_fn()
    assert fake.calls
    for kwargs in fake.calls:
        assert kwargs.get("perPage") == 100
        assert "per_page" not in kwargs


@pytest.mark.parametrize(
    ("overrides", "index_fn", "expected_count"),
    [
        pytest.param({}, _enhancements_prs, ENHANCEMENTS_PRS, id="enhancements-prs"),
        pytest.param({}, _enhancements_issues, OPEN_ISSUES + CLOSED_ISSUES, id="issues-via-search"),
        pytest.param({"search_fails": True}, _enhancements_issues, OPEN_ISSUES + CLOSED_ISSUES,
                     id="issues-via-list_issues-fallback"),
    ],
)
def test_listing_returns_every_item_when_pages_are_shorter_than_requested(github, overrides, index_fn, expected_count):
    github(**overrides)
    numbers = [item["number"] for item in index_fn()]
    assert sorted(numbers) == list(range(1, expected_count + 1))


@pytest.mark.parametrize(
    ("overrides", "index_fn"),
    [
        pytest.param({"enhancements_prs": 5000}, _enhancements_prs, id="enhancements-prs"),
    ],
)
def test_listing_stopped_by_page_cap_logs_warning(github, monkeypatch, overrides, index_fn):
    github(**overrides)
    logs = []
    monkeypatch.setattr(
        indexer, "log", lambda message, node="SYSTEM", level="INFO": logs.append((level, message))
    )
    index_fn()
    assert any(level == "WARNING" and "page cap" in message for level, message in logs)
