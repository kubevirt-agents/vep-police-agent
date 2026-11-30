"""Unit tests for conversation-signal enrichment on kubevirt/enhancements PRs.

WS3 originally grounded reviewer sentiment only for implementation PRs
(kubevirt/kubevirt). This extends the same enrichment to proposal PRs
(kubevirt/enhancements) since design-phase attention lives there. Heavy
MCP-tool plumbing (list_pull_requests) is stubbed with a minimal duck-typed
object exposing just `.name`/`.func`, matching what index_enhancements_prs
actually touches - the pure signal derivation itself
(derive_pr_conversation_signals) is already covered elsewhere.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from services import indexer


@dataclass
class _FakeTool:
    name: str
    func: Callable[..., Any]


def _make_list_prs_tool(prs: list[dict[str, Any]]) -> _FakeTool:
    def _func(**kwargs):
        # First page returns the fixture PRs; further pages must stop
        # pagination by returning empty (len(prs) < 30 already does this,
        # but be explicit for page > 1 to avoid infinite loops in tests).
        if kwargs.get("page", 1) > 1:
            return []
        return prs

    return _FakeTool(name="list_pull_requests", func=_func)


def _open_vep_pr(number: int = 62) -> dict[str, Any]:
    return {
        "number": number,
        "title": f"VEP {number}: Some proposal",
        "state": "open",
        "body": "Design proposal body.",
        "html_url": f"https://github.com/kubevirt/enhancements/pull/{number}",
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-02T00:00:00Z",
        "merged": False,
        "merged_at": None,
        "review_comments": 0,
        "comments": 0,
    }


class TestIndexEnhancementsPrsConversationEnrichment:
    def test_fetch_reviews_true_attaches_conversation(self, monkeypatch):
        pr = _open_vep_pr()
        monkeypatch.setattr(
            indexer, "get_mcp_tools_by_name", lambda *names: [_make_list_prs_tool([pr])]
        )
        # The MCP listing is the fallback source - keep the test hermetic by
        # making the GraphQL listing report failure.
        monkeypatch.setattr(indexer, "fetch_repository_pull_requests",
                            lambda owner, repo: {"nodes": [], "totalCount": None}, raising=False)
        monkeypatch.setattr(indexer, "API_DELAY", 0)

        conversation_payload = {
            "reviews": {"nodes": [{"author": {"login": "alice"}, "state": "APPROVED", "submittedAt": "2026-01-03T00:00:00Z"}]},
            "commits": {"nodes": []},
            "comments": {"nodes": []},
            "timelineItems": {"nodes": []},
        }
        monkeypatch.setattr(
            indexer, "fetch_pr_conversation",
            lambda owner, repo, number: conversation_payload,
        )

        result = indexer.index_enhancements_prs(days_back=None, fetch_reviews=True)

        assert len(result) == 1
        assert result[0]["vep_issue_number"] == 62
        assert "conversation" in result[0]
        assert result[0]["conversation"]["approved_count"] == 1

    def test_fetch_reviews_false_skips_conversation(self, monkeypatch):
        pr = _open_vep_pr()
        monkeypatch.setattr(
            indexer, "get_mcp_tools_by_name", lambda *names: [_make_list_prs_tool([pr])]
        )
        monkeypatch.setattr(indexer, "fetch_repository_pull_requests",
                            lambda owner, repo: {"nodes": [], "totalCount": None}, raising=False)

        def _fail_if_called(*args, **kwargs):
            raise AssertionError("fetch_pr_conversation should not be called when fetch_reviews=False")

        monkeypatch.setattr(indexer, "fetch_pr_conversation", _fail_if_called)

        result = indexer.index_enhancements_prs(days_back=None, fetch_reviews=False)

        assert len(result) == 1
        assert "conversation" not in result[0]


class TestWidenedPrConversationEnrichment:
    """fetch_pr_metadata_by_number gives open widened impl PRs (enumerated in
    a tracker but absent from prs_index) the same conversation-derived state
    as indexed PRs - merged ones only feed the cycle filter."""

    def _make_pr_read_tool(self, prs_by_number):
        def _func(**kwargs):
            return prs_by_number.get(kwargs.get("pullNumber"))
        return _FakeTool(name="pull_request_read", func=_func)

    def _conversation_payload(self):
        return {
            "isDraft": True,
            "author": {"login": "someone"},
            "labels": {"nodes": [{"name": "do-not-merge/hold"}]},
            "reviews": {"nodes": [
                {"author": {"login": "alice"}, "state": "APPROVED",
                 "submittedAt": "2026-01-03T00:00:00Z", "body": ""},
            ]},
            "commits": {
                "totalCount": 3,
                "nodes": [{"commit": {"committedDate": "2026-01-02T00:00:00Z",
                                      "pushedDate": "2026-01-02T00:00:00Z"}}],
            },
            "comments": {"nodes": []},
            "timelineItems": {"nodes": [
                {"__typename": "LabeledEvent", "label": {"name": "do-not-merge/hold"},
                 "actor": {"login": "kubevirt-prow[bot]"},
                 "createdAt": "2026-01-02T00:00:30Z"},
            ]},
        }

    def test_open_widened_pr_gains_conversation_state(self, monkeypatch):
        tool = self._make_pr_read_tool({
            4242: {"merged": False, "state": "open", "merged_at": None,
                   "base": {"ref": "main"}},
            4243: {"merged": True, "state": "closed", "merged_at": "2026-01-01T00:00:00Z",
                   "base": {"ref": "main"}},
        })
        monkeypatch.setattr(indexer, "get_mcp_tools_by_name", lambda *names: [tool])
        monkeypatch.setattr(indexer, "API_DELAY", 0)
        monkeypatch.setattr(indexer, "fetch_pr_conversation",
                            lambda owner, repo, number: self._conversation_payload())

        result = indexer.fetch_pr_metadata_by_number([4242, 4243])

        open_entry = result[4242]
        assert open_entry["state"] == "open"
        assert open_entry["conversation"]["is_draft"] is True
        assert open_entry["labels"] == ["do-not-merge/hold"]
        assert open_entry["is_draft"] is True
        assert open_entry["conversation"]["waiting_on"] == "author"
        assert open_entry["conversation"]["approved_count"] == 1
        # Merged widened PRs only feed the cycle filter.
        assert "conversation" not in result[4243]
        assert result[4243]["state"] == "merged"

    def test_conversation_fetch_failure_keeps_the_metadata_entry(self, monkeypatch):
        tool = self._make_pr_read_tool({
            4242: {"merged": False, "state": "open", "merged_at": None,
                   "base": {"ref": "main"}},
        })
        monkeypatch.setattr(indexer, "get_mcp_tools_by_name", lambda *names: [tool])
        monkeypatch.setattr(indexer, "API_DELAY", 0)

        def _fail(*args, **kwargs):
            raise RuntimeError("graphql down")

        monkeypatch.setattr(indexer, "fetch_pr_conversation", _fail)

        result = indexer.fetch_pr_metadata_by_number([4242])

        assert result[4242]["state"] == "open"
        assert result[4242]["base_ref"] == "main"
        assert "conversation" not in result[4242]


class TestLateAttributedPrEnrichment:
    """Open PRs that only become attributable after their index's enrichment
    pass ran - kubevirt PRs added by the search merge, or a proposal PR
    attributed purely by tracker reciprocity with no self-reference - must
    still get conversation facts, exactly once and without re-fetching PRs
    the earlier pass already grounded."""

    TRACKER = 4242

    def _board(self, body: str = "") -> dict:
        return {self.TRACKER: {
            "title": "VEP 4242: Foo", "state": "open", "body": body,
            "impl_prs": [], "fields": {"Status": "Tracked"},
            "assignees": [], "labels": [],
        }}

    def _issues(self) -> list[dict]:
        return [{
            "number": self.TRACKER, "title": "VEP 4242: Foo", "state": "open",
            "body": "", "labels": [], "assignee": None,
            "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-02T00:00:00Z",
        }]

    def _record_fetches(self, monkeypatch) -> list[tuple[str, str, int]]:
        fetched = []

        def _fetch(owner, repo, number):
            fetched.append((owner, repo, number))
            return {
                "isDraft": False,
                "author": {"login": "someone"},
                "labels": {"nodes": []},
                "reviews": {"nodes": [
                    {"author": {"login": "alice"}, "state": "APPROVED",
                     "submittedAt": "2026-01-03T00:00:00Z", "body": ""},
                ]},
                "commits": {"totalCount": 1, "nodes": []},
                "comments": {"nodes": []},
                "timelineItems": {"nodes": []},
            }

        monkeypatch.setattr(indexer, "fetch_pr_conversation", _fetch)
        monkeypatch.setattr(indexer, "API_DELAY", 0)
        return fetched

    def test_search_merged_pr_gains_conversation(self, monkeypatch):
        """A kubevirt PR that entered prs_index via the search merge after
        index_kubevirt_prs enriched its window (the shape of kubevirt#17638
        and the six other W2 gap PRs)."""
        fetched = self._record_fetches(monkeypatch)
        pr = {"number": 4243, "state": "open", "merged": False,
              "vep_issue_number": self.TRACKER,
              "vep_issue_candidates": [self.TRACKER]}

        indexer._enrich_attributed_prs([pr], [], self._board(), self._issues())

        assert fetched == [("kubevirt", "kubevirt", 4243)]
        assert pr["conversation"]["approved_count"] == 1

    def test_reciprocity_attributed_pr_gains_conversation(self, monkeypatch):
        """A proposal PR with no self-reference, owned only because the
        tracker's body enumerates it (the shape of enhancements#527)."""
        fetched = self._record_fetches(monkeypatch)
        board = self._board(
            "Timeline:\n- [ ] Alpha\n"
            "  - https://github.com/kubevirt/enhancements/pull/4247\n"
        )
        pr = {"number": 4247, "state": "open", "merged": False,
              "vep_issue_number": None}

        indexer._enrich_attributed_prs([], [pr], board, self._issues())

        assert fetched == [("kubevirt", "enhancements", 4247)]
        assert pr["conversation"]["approved_count"] == 1

    def test_already_enriched_pr_is_not_refetched(self, monkeypatch):
        fetched = self._record_fetches(monkeypatch)
        pr = {"number": 4243, "state": "open", "merged": False,
              "vep_issue_number": self.TRACKER,
              "vep_issue_candidates": [self.TRACKER],
              "conversation": {"approved_count": 0}}

        indexer._enrich_attributed_prs([pr], [], self._board(), self._issues())

        assert fetched == []
        assert pr["conversation"] == {"approved_count": 0}

    def test_unattributed_and_merged_prs_are_skipped(self, monkeypatch):
        fetched = self._record_fetches(monkeypatch)
        unattributed = {"number": 4245, "state": "open", "merged": False,
                        "vep_issue_number": None}
        merged = {"number": 4243, "state": "merged", "merged": True,
                  "vep_issue_number": self.TRACKER,
                  "vep_issue_candidates": [self.TRACKER]}

        indexer._enrich_attributed_prs([unattributed, merged], [],
                                       self._board(), self._issues())

        assert fetched == []
        assert "conversation" not in unattributed
        assert "conversation" not in merged

    def test_failed_fetch_records_empty_conversation_and_is_not_retried(self, monkeypatch):
        """A failed conversation fetch records {} (the attempt is visible, so
        a later pass does not re-fetch), leaving the PR without turn facts
        for the cycle."""
        calls = []

        def _fail(owner, repo, number):
            calls.append((owner, repo, number))
            raise RuntimeError("graphql down")

        monkeypatch.setattr(indexer, "fetch_pr_conversation", _fail)
        monkeypatch.setattr(indexer, "API_DELAY", 0)
        pr = {"number": 4243, "state": "open", "merged": False,
              "vep_issue_number": self.TRACKER,
              "vep_issue_candidates": [self.TRACKER]}

        indexer._enrich_attributed_prs([pr], [], self._board(), self._issues())

        assert calls == [("kubevirt", "kubevirt", 4243)]
        assert pr["conversation"] == {}

        indexer._enrich_attributed_prs([pr], [], self._board(), self._issues())

        assert calls == [("kubevirt", "kubevirt", 4243)]
