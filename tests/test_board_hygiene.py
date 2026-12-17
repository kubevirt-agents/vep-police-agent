"""Board hygiene digest: human-field findings reach the Slack/email summary.

The v1.11 board audit found the human-owned board fields out of step with
facts the agent already computes: closed or declined trackers still on the
board, owners who committed while Status stayed empty, Tracked items without
a VEP reviewer, titles naming another VEP number. Each finding becomes one
role-form digest line computed in fetch_veps, rendered by alert_summary into
the summary text, and carried whole by the Slack message. The agent writes
none of these fields. Synthetic issue numbers throughout.
"""

from datetime import UTC, datetime

import pytest

import nodes.alert_summary as alert_summary_module
import nodes.fetch_veps as fetch_veps_module
import nodes.send_slack as send_slack_module

NOW = datetime(2026, 11, 30, 0, 0, tzinfo=UTC)
CLEAN = {"Status": "Tracked", "SIG": "sig-compute", "Target Stage": "Beta",
         "VEP reviewer": "reviewer1"}
OWNER_COMMITS = {"author": "owner1", "created_at": "2026-11-20T10:00:00Z",
                 "body": "We will graduate to Beta in v1.11."}
OWNER_DECLINES = {"author": "owner1", "created_at": "2026-11-20T10:00:00Z",
                  "body": "No plans for v1.11 right now."}
RELEASE_TEAM_ASKS = {"author": "iholder101", "created_at": "2026-11-19T10:00:00Z",
                     "body": "Hey @owner1, any plans for v1.11?"}
ALPHA_BODY = "* Alpha release target (x.y): v1.11"


class _FrozenClock(datetime):
    """Pins ask ages, which the confirm lines quote, to NOW."""

    @classmethod
    def now(cls, tz=None):
        return NOW


def _item(number, title=None, state="OPEN", fields=None, body="", comments=()):
    return {
        "item_id": f"PVTI_{number}",
        "title": title if title is not None else f"VEP {number}: Synthetic feature",
        "url": f"https://github.com/kubevirt/enhancements/issues/{number}",
        "state": state,
        "body": body,
        "fields": dict(fields or {}),
        "assignees": ["owner1"],
        "author": "owner1",
        "labels": ["kind/tracker", "sig/compute"],
        "comments": list(comments),
    }


def _proposal(number, vep, title, state="open", merged_at=None):
    return {
        "number": number,
        "title": title,
        "state": state,
        "merged": state == "merged",
        "merged_at": merged_at,
        "body": f"Tracking issue: #{vep}",
        "url": f"https://github.com/kubevirt/enhancements/pull/{number}",
        "html_url": f"https://github.com/kubevirt/enhancements/pull/{number}",
        "created_at": "2026-11-01T00:00:00Z",
        "updated_at": "2026-11-26T00:00:00Z",
        "vep_issue_number": vep,
        "vep_issue_candidates": [vep],
        "labels": [],
        "is_draft": False,
    }


def _fetch(monkeypatch, items, enhancements_prs=(), completeness=(), release_phase=None):
    context = {
        "current_release": "v1.11",
        "board_veps": {int(item["url"].rsplit("/", 1)[1]): item for item in items},
        "issues_index": [],
        "vep_files_index": [],
        "enhancements_prs": list(enhancements_prs),
        "prs_index": [],
        "release_deadlines": {},
        "cycle_start_date": "2026-10-21",
        "index_completeness": list(completeness),
        "release_phase": release_phase,
    }
    monkeypatch.setattr(fetch_veps_module, "create_indexed_context",
                        lambda cache_max_age_minutes=60: context)
    monkeypatch.setattr(fetch_veps_module, "datetime", _FrozenClock)
    return fetch_veps_module.fetch_veps_node({})


@pytest.mark.parametrize("items, enhancements_prs, expected", [
    pytest.param(
        [_item(424201, state="CLOSED")], [],
        [("VEP 424201: release team to set Status to Removed from Milestone "
          "(tracking issue is closed)")],
        id="closed tracker"),
    pytest.param(
        [_item(424202, fields={"Status": "Tracked"}, comments=[OWNER_DECLINES])], [],
        [("VEP 424202: release team to set Status to Removed from Milestone "
          "(owner said not this release (2026-11-20))")],
        id="owner declined, nothing else asked of an item leaving the board"),
    pytest.param(
        [_item(424203)], [],
        [("VEP 424203: owner to confirm v1.11 or drop it (no owner statement, "
          "committed Status or body target names this release)")],
        id="nothing declares the release"),
    pytest.param(
        [_item(424204, body=ALPHA_BODY, comments=[RELEASE_TEAM_ASKS])], [],
        [("VEP 424204: owner to confirm v1.11 or drop it (tracker body targets "
          "Alpha for this release, ask to the owner unanswered for 10 days)")],
        id="body-only target with the release team's ask unanswered"),
    pytest.param(
        [_item(424205, body=ALPHA_BODY)], [],
        [("VEP 424205: release team to set Status to Proposed for consideration "
          "(tracker body targets Alpha for this release)")],
        id="body target, Status empty"),
    pytest.param(
        [_item(424206, comments=[OWNER_COMMITS])], [],
        [("VEP 424206: release team to set Status to Proposed for consideration "
          "(owner committed in a comment (2026-11-20))"),
         ("VEP 424206: release team to fill SIG (labels: sig/compute), Target Stage "
          "and VEP reviewer")],
        id="owner committed, Status and fields empty"),
    pytest.param(
        [_item(424207, fields={**CLEAN, "Status": "Unchanged"}, body=ALPHA_BODY)], [],
        [("VEP 424207: release team to replace Status Unchanged with a Status the "
          "release workflow defines")],
        id="Unchanged Status"),
    pytest.param(
        [_item(424208, fields={**CLEAN, "Status": "Proposed for consideration"})],
        [_proposal(424308, 424208, "VEP 424208: target beta for v1.11",
                   state="merged", merged_at="2026-11-26T10:00:00Z")],
        [("VEP 424208: release team to consider Status Tracked (design merged in "
          "enhancements#424308, VEP reviewer assigned)")],
        id="design merged with a reviewer, still Proposed"),
    pytest.param(
        [_item(424209, fields={**CLEAN, "VEP reviewer": ""})], [],
        ["VEP 424209: release team to assign a VEP reviewer (Tracked requires one)"],
        id="Tracked without a VEP reviewer"),
    pytest.param(
        [_item(424210, title="VEP 424299: Synthetic feature", fields=CLEAN)], [],
        [('VEP 424210: owner to put "VEP 424210" in the tracker title '
          "(it names VEP 424299)")],
        id="tracker title names another VEP"),
    pytest.param(
        [_item(424211, title="VEP NNNN: Synthetic feature", fields=CLEAN)], [],
        [('VEP 424211: owner to put "VEP 424211" in the tracker title '
          "(it names no VEP number)")],
        id="tracker title placeholder"),
    pytest.param(
        [_item(424212, fields=CLEAN)],
        [_proposal(424312, 424212, "VEP-424299: Synthetic feature")],
        [("VEP 424212: author to correct the VEP number in the enhancements#424312 "
          "title (it names VEP 424299)")],
        id="open proposal titled with another VEP"),
    pytest.param(
        [_item(424213, fields=CLEAN)],
        [_proposal(424313, 424213, "VEP 424213: Synthetic feature")],
        [],
        id="clean item"),
])
def test_each_finding_is_one_role_form_digest_line(monkeypatch, items, enhancements_prs, expected):
    result = _fetch(monkeypatch, items, enhancements_prs)
    assert result.get("board_hygiene") == expected


@pytest.mark.parametrize("release_phase, enhancements_prs, expected", [
    pytest.param(
        "design",
        [_proposal(424314, 424214, "VEP 424214: target beta for v1.11")],
        [("VEP 424214: release team to check Status Tracked (no VEP PR merged "
          "this cycle, enhancements#424314 open)")],
        id="Tracked, nothing merged, design phase"),
    pytest.param(
        "design",
        [],
        [("VEP 424214: release team to check Status Tracked (no VEP PR merged this cycle)")],
        id="Tracked, no enhancement PRs at all, design phase"),
    pytest.param(
        "design",
        [_proposal(424314, 424214, "VEP 424214: target beta for v1.11",
                   state="merged", merged_at="2026-11-26T10:00:00Z")],
        [],
        id="Tracked, design merged this cycle"),
    pytest.param(
        "development",
        [_proposal(424314, 424214, "VEP 424214: target beta for v1.11")],
        [],
        id="Tracked, nothing merged, outside design"),
])
def test_tracked_without_a_merged_design_is_asked_only_in_design(
        monkeypatch, release_phase, enhancements_prs, expected):
    result = _fetch(monkeypatch, [_item(424214, fields=CLEAN)],
                    enhancements_prs, release_phase=release_phase)
    assert result.get("board_hygiene") == expected


def test_incomplete_index_skips_the_checks(monkeypatch):
    result = _fetch(monkeypatch, [_item(424201, state="CLOSED")],
                    completeness=["kubevirt/enhancements PRs: 300 of 359"])
    assert result.get("board_hygiene") == [
        ("Skipped this cycle: the GitHub index is incomplete (see the index alert), "
         "so board facts may be wrong.")]


@pytest.mark.parametrize("items, expected_section", [
    pytest.param(
        [_item(424201, state="CLOSED"), _item(424213, fields=CLEAN)],
        "\n\nBOARD HYGIENE\n- VEP 424201: release team to set Status to Removed from "
        "Milestone (tracking issue is closed)",
        id="findings"),
    pytest.param([_item(424213, fields=CLEAN)], None, id="clean board"),
])
def test_summary_text_carries_the_board_hygiene_section(monkeypatch, items, expected_section):
    monkeypatch.setattr(alert_summary_module, "ALERT_SUMMARY_USE_LLM", False)
    fetched = _fetch(monkeypatch, items)
    state = {
        "veps": fetched["veps"],
        "board_hygiene": fetched.get("board_hygiene"),
        "alerts": [],
        "general_insights": [],
        "last_check_times": {},
    }
    text = alert_summary_module.alert_summary_node(state)["alert_summary_text"]
    if expected_section is None:
        assert "BOARD HYGIENE" not in text
    else:
        assert text.endswith(expected_section)


def test_slack_message_carries_the_whole_summary(monkeypatch):
    monkeypatch.setattr(send_slack_module, "create_indexed_context",
                        lambda cache_max_age_minutes=60: {})
    monkeypatch.setattr(send_slack_module, "get_phase_context_summary", lambda ctx: {
        "release": "v1.11", "phase_display": "Design", "deadline_text": ""})
    lines = [f"- VEP {424200 + i}: release team to set Status to Proposed for "
             f"consideration (owner committed in a comment (2026-11-20))" for i in range(80)]
    summary = "VEP Police Report\n\nBOARD HYGIENE\n" + "\n".join(lines)

    message = send_slack_module._format_slack_message([], summary, [])

    texts = [block["text"]["text"] for block in message["attachments"][0]["blocks"]
             if block.get("type") == "section"]
    assert all(len(text) <= 3000 for text in texts)
    delivered = "\n".join(texts)
    assert all(line in delivered for line in lines)
