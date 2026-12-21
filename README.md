# VEP Police Agent

AI-powered governance agent for monitoring KubeVirt [Virtualization Enhancement Proposals](https://github.com/kubevirt/enhancements) (VEPs).

**What it does:**
- Maintains a [Google Sheet dashboard](https://docs.google.com/spreadsheets/d/12evICwzi3Hpkbc3vWLp6pKEQNz7G3yFblWP2b764et4) and a [GitHub Project board](https://github.com/orgs/kubevirt/projects/23) with real-time VEP status.
- Sends Slack alerts ([#kubevirt-vep-agent-alerts](https://cloud-native.slack.com/archives/C0A99UAFW1M) channel on the CNCF Slack)
- Send email summaries.
  - currently only to iholder101. Will resolve this limitation moving forward.
- Uses Gemini LLMs to analyze VEP data, check compliance, track deadlines, and flag risks.

**Key capabilities:**
- Discovers VEPs from GitHub issues, PRs, and docs.
- Monitors compliance (SIG labels, template completeness).
- Tracks Enhancement Freeze (EF) and Code Freeze (CF) deadlines.
- Flags inactive VEPs and escalates persistent issues.
- Runs continuously or as one-shot (for cron jobs).

## Architecture

The agent is built using **LangGraph** for orchestration and follows a node-based architecture:

### Node Graph

The agent's execution flow is orchestrated by a central scheduler that routes to different nodes:

```mermaid
graph TD
    Start([Start]) --> Scheduler[scheduler]

    Scheduler -->|Periodic| FetchVEPs[fetch_veps]
    Scheduler -->|Need analysis| RunMonitoring[run_monitoring]
    Scheduler -->|Sheets due| UpdateSheets[update_sheets]
    Scheduler -->|Board due| UpdateBoard[update_project_board]
    Scheduler -->|Alerts due| AlertSummary[alert_summary]
    Scheduler -->|No tasks| Wait[wait]
    Scheduler -->|one-cycle done| End([END])

    FetchVEPs --> Scheduler

    RunMonitoring --> CheckDeadlines[check_deadlines]
    RunMonitoring --> CheckActivity[check_activity]
    RunMonitoring --> CheckCompliance[check_compliance]
    RunMonitoring --> CheckExceptions[check_exceptions]
    RunMonitoring --> CheckPhaseRisks[check_phase_risks]

    CheckDeadlines --> MergeUpdates[merge_vep_updates]
    CheckActivity --> MergeUpdates
    CheckCompliance --> MergeUpdates
    CheckExceptions --> MergeUpdates
    CheckPhaseRisks --> MergeUpdates

    MergeUpdates --> AnalyzeCombined[analyze_combined]
    AnalyzeCombined --> DetectChanges[detect_changes]
    DetectChanges --> SaveStateCache[save_state_cache]
    SaveStateCache --> Snapshot[snapshot]
    Snapshot --> Scheduler

    AlertSummary -->|Alerts| SendNotifications[send_notifications]
    AlertSummary -->|No alerts| Scheduler

    SendNotifications --> SendEmail[send_email]
    SendNotifications --> SendSlack[send_slack]

    UpdateSheets --> Scheduler
    UpdateBoard --> Scheduler
    SendEmail --> Scheduler
    SendSlack --> Scheduler
    Wait --> Scheduler

    Scheduler -.->|Loop| Scheduler

    style Scheduler fill:#2196F3,stroke:#1976D2,stroke-width:2px,color:#fff
    style RunMonitoring fill:#FF9800,stroke:#F57C00,stroke-width:2px,color:#fff
    style MergeUpdates fill:#4CAF50,stroke:#388E3C,stroke-width:2px,color:#fff
    style AnalyzeCombined fill:#9C27B0,stroke:#7B1FA2,stroke-width:2px,color:#fff
    style DetectChanges fill:#8BC34A,stroke:#689F38,stroke-width:2px,color:#fff
    style SaveStateCache fill:#673AB7,stroke:#512DA8,stroke-width:2px,color:#fff
    style UpdateSheets fill:#F44336,stroke:#D32F2F,stroke-width:2px,color:#fff
    style UpdateBoard fill:#F44336,stroke:#D32F2F,stroke-width:2px,color:#fff
    style FetchVEPs fill:#00BCD4,stroke:#0097A7,stroke-width:2px,color:#fff
    style CheckDeadlines fill:#795548,stroke:#5D4037,stroke-width:2px,color:#fff
    style CheckActivity fill:#607D8B,stroke:#455A64,stroke-width:2px,color:#fff
    style CheckCompliance fill:#9E9E9E,stroke:#616161,stroke-width:2px,color:#fff
    style CheckExceptions fill:#FFC107,stroke:#F57C00,stroke-width:2px,color:#000
    style CheckPhaseRisks fill:#795548,stroke:#5D4037,stroke-width:2px,color:#fff
    style AlertSummary fill:#E91E63,stroke:#C2185B,stroke-width:2px,color:#fff
    style SendNotifications fill:#FF5722,stroke:#E64A19,stroke-width:2px,color:#fff
    style SendEmail fill:#FF5722,stroke:#E64A19,stroke-width:2px,color:#fff
    style SendSlack fill:#4A154B,stroke:#3C1042,stroke-width:2px,color:#fff
    style Wait fill:#9E9E9E,stroke:#616161,stroke-width:2px,color:#fff
```

**Flow Summary:**
1. `scheduler` coordinates all operations on configurable intervals.
2. `fetch_veps` discovers VEPs from GitHub and returns to scheduler.
   - VEPs are named by tracking issue number (`vep-0525` for tracker #525, even if its title names another number).
   - Human-set board fields pass through as set: an empty Status stays `unset`, an empty Target Stage or Promotion Phase stays `unknown`.
   - Board items with no Status and no current-cycle VEP PR are dropped from the agent's state after the hygiene digest is computed (their triage asks still reach the digest), so batches, table, sheets, board writes and alerts carry only items this cycle owns.
   - The four agent-owned board fields (Agent Urgency, Agent Comment, Proposal PRs, Impl PRs) hold the agent's own previous output and are never read back as input.
   - PR attribution is candidate-based with reciprocity: a PR's references are collected in priority order (keyword declarations, title, generic forms) and the first one naming a real tracker issue wins, so a declaration pointing at a PR number falls through to the title. A PR belongs to the tracker it declares; a tracker's own PR list owns a PR only when nothing competing declares it. PRs the tracker links but does not own - post-GA cleanup, lists the tracker disclaims as related work, child-VEP lists, or another tracker's PRs - are tracked as "related" impl PRs, never as implementation (the tracker's own previous-release PRs are simply dropped by the cycle filter). The same rules attribute proposal PRs (a tracker listing with nothing competing owns a PR that declares nothing), and tracker-listed PRs missing from an index are fetched ("widened") so the same cycle filters apply to them.
   - The index is built from GitHub GraphQL listings (tracking issues, proposal PRs, and the kubevirt PR search), which carry labels, draft state, merge dates and file paths. The issue and proposal-PR listings fall back to the MCP tools when GraphQL is unavailable, and a listing that comes back short of the API's own total raises a high-severity index-incomplete alert in the digest.
   - Open PRs attributed to a VEP (proposal and implementation alike) are enriched with per-PR state from a GraphQL conversation fetch: each reviewer's latest non-comment-only review (a change request stands until that reviewer approves or it is dismissed), draft state, blocking labels (do-not-merge holds, failing DCO, needs-rebase, lifecycle labels), lgtm/approved label presence, and whose turn the PR is on (author, reviewers, approver, or nobody once both lgtm and approved are present - Prow merges on labels) with how long that turn has lasted. PRs that only become attributable after their listing's enrichment pass ran (search-merged kubevirt PRs, PRs attributed purely by tracker reciprocity) are enriched in a second pass over the finished index; a PR whose conversation fetch failed keeps no turn facts for that cycle (the failed attempt is recorded and not retried). The awaiting-review and re-review clocks count from the author's first push after the latest maintainer engagement, or from ready-for-review when no maintainer ever engaged; a rebase does not restart the clock unless a maintainer engaged after the answering push - then the next push starts it. Slash-command-only comments and bot comments never count as human activity, so a month-old `/remove-lifecycle` cannot hide dormancy.
   - The current release is the lowest version whose GA is still ahead, parsed from the kubevirt/sig-release schedules, so a new schedule directory does not switch releases before the previous release ships. Board reads and writes resolve the same version.
   - The board query also fetches each tracker's labels, assignees, author and last comments. From those, `fetch_veps` computes in code the VEP's scope class (out / committed / declared / undeclared - owner statement beats board Status beats tracker body), the resolved target stage, and any pending ask to the owner (a release-team or enhancements-approver comment @-mentioning them that no later human comment on the owner side answers, or a standing change request on an open PR that no later push answers, with a freeze-aware silence threshold). The human comments reach the analysis LLM as quoted owner statements.
   - The Code-Freeze merge policy is computed in code too: kubevirt's freeze is selective and bounded (Code Freeze to the schedule's Code Thaw, when merging rules return to normal), so during the window only impl PRs on a merge route may merge - `approved-vep`, or a critical bugfix (`kind/bug` or `kind/flake` with `priority/critical-urgent`). Each VEP carries the schedule-derived window state plus which of its open impl PRs are merge-eligible (on a route, awaiting merge) or merge-blocked (need an exception or the thaw), and each enriched PR conversation carries when the approved-vep label was last applied - the analysis reads these facts instead of guessing freeze violations.
   - Related VEPs are found in code too (`services/related_veps.py`): a GitHub sub-issue link (read with the issue listing), a tracker body naming another VEP or linking its proposal PR, an open proposal PR naming another VEP or linking its proposal, or a proposal PR editing another VEP's design directory. A wrong relation would put a false fact in a public comment, so precision wins over recall: titles (a different number there is a typo), HTML comments, merged proposals' text (history, sometimes naming a VEP only to drop it), texts naming more than five VEPs (lists), bulk directory sweeps and non-VEP issues relate nothing, a bare `#N` only names a VEP tracker, and a directory belongs to a VEP only when that VEP's own proposals edit it. Each relation keeps its evidence plus a snapshot of the related VEP's facts (board Status, scope, target stage, tracker state), taken before the `--veps` filter.
3. Scheduler routes to `run_monitoring`, which fans out to five parallel check nodes (deadlines, activity, compliance, exceptions, phase risks). The deadline context is date math on the indexed schedule (no LLM); the other four use the fast model.
4. `merge_vep_updates` combines context data (deterministic, no LLM).
5. `analyze_combined` (heavy model) does cross-domain reasoning and generates alerts, anchored to `docs/governance-model.md` (phase playbook, graduated-work rule, scope table, urgency bands, and policy rules) and a temporal-context object (cycle phase, days into/left in phase, next freeze) that calibrates urgency to where the cycle stands. The attention LEVEL is computed in code first (`services/urgency.py`: scope caps, owner silence, per-PR turn state, maintainer-response bands, phase position - a pure function of the measured facts, never a per-VEP table). The LLM writes the verdict around that anchor: it may keep the computed level or move it exactly one step with a reason code (CONTESTED, STAGE_GAP, IMPL_BLOCKED, UNRESOLVED to escalate, PROGRESSING, SETTLED to de-escalate). Moves are clamped, must carry a code, are counted per run, and a move only sticks when it repeats across runs on an unchanged computed level (hysteresis), so LLM flip-flopping never reaches the board. The previous run's analysis (including its urgency) is stripped from the LLM input - prior levels are change-detection state for the code, not prompt context; VEPs the LLM drops keep the computed verdict. Each related VEP reaches the model as one line - how the two are linked, then the related VEP's state this cycle with its computed level, taken before any LLM verdict - so a child held back by a stalled parent can say so by VEP number. Each PR's code-computed turn state (whose turn, since when, silence on each side) reaches the model as facts; drafts and blocked PRs are visible on proposal PRs too, and the fixed 7-day staleness flag is gone - whether silence is alarming is judged against the turn and the phase, not a constant. Distinguishes current-release from previous-release impl PRs by git ancestry: a PR merged to main at or before the previous release's branch point (the merge base of main and the release branch), or backported to that branch before its GA, shipped in the previous release. Proposal PRs follow the previous Code Freeze date, which is also the fallback boundary for impl PRs and the phase clock. VEPs with only previous-release PRs are flagged instead of shown as complete, except while a current-cycle VEP PR is open or already merged - a VEP PR (new VEP, graduation update, or retarget update) must merge by VEP Freeze, and implementation PRs never affect this judgment during design. The comment is written only from a code-built fact sheet - the PRs the board's Proposal PRs and Impl PRs fields show, each with its state and whose turn it is, plus the VEPs the index links to it - and is validated in code (`services/comment_contract.py`): a cited PR must be in the fact sheet, a named VEP must be its own tracker or one the index links to it, no person's name or handle (roles only), no code identifiers, "Tracked" only when the board Status says so, at most 280 characters, ending "Next: <role> to <action>". A failing comment goes back to the LLM once, in one batched rewrite carrying the violations; whatever still fails - or was written by code (a dropped VEP, a held or rejected level move, the landed shortcut) - is replaced by a code-built template marked "(auto)". PR facts reach the analysis only through the attribution layer: the compliance check fetches labels and template completeness only, and a PR that merely mentions a VEP in its title or body is never attributed to it.
6. `detect_changes` compares to previous run for accurate change reporting.
7. `update_sheets`, `update_project_board`, and `alert_summary` run on schedule; alerts fan out to email and Slack.
   - The summary ends with a BOARD HYGIENE section that `fetch_veps` computes from the facts above: one line per mismatch with a human-owned board field, naming the role that should act (release team, owner, author) and the evidence. It covers membership (closed, declined or already-shipped items still on the board, items whose release target nobody declared), Status (empty while the owner committed or the tracker body targets the release, the undefined Unchanged, Proposed items whose design merged and that have a VEP reviewer), Tracked items without a VEP reviewer, Tracked items during design with no VEP PR merged this cycle, tracker or open proposal titles naming another VEP number, and empty SIG / Target Stage / VEP reviewer on committed items. The agent never writes those fields, the section is replaced by a skip note when the index is incomplete, and Slack splits the summary across sections so the section is not cut.

## Requirements

- Python 3.11+ (or Podman/Docker).
- Google Gemini API key.
- Google Service Account credentials (for Sheets).
- GitHub PAT (optional, recommended for rate limits).
- Resend API key (optional, for email).
- Slack Webhook URL (optional, for Slack).

## Installation

```bash
git clone <repository-url>
cd vep-police-agent
pip install -r requirements.txt
```

**Credentials** - create these files in the project root:

| File | Content |
|------|---------|
| `API_KEY` | Gemini API key |
| `GOOGLE_TOKEN` | Service account JSON |
| `GITHUB_TOKEN` | GitHub PAT (optional) |
| `RESEND_API_KEY` | Resend API key (optional) |
| `SLACK_WEBHOOK_URL` | Slack webhook URL (optional) |

**Container build** (optional): `cd container && ./build-and-push.sh`

## Usage

### Running Locally

```bash
python main.py \
    --api-key API_KEY \
    --google-token GOOGLE_TOKEN \
    --github-token GITHUB_TOKEN \
    --sheet-id YOUR_SHEET_ID
```

### Running in Container

The easiest way is to use the provided scripts:

```bash
# Run one cycle and exit (useful for cron jobs)
./scripts/run-one-cycle.sh

# Run continuously
./scripts/run-latest-agent.sh

# Create systemd unit for running as a service
sudo ./scripts/create-systemd-unit.sh

# After creating the unit:
sudo systemctl start vep-police-agent
sudo systemctl enable vep-police-agent  # Auto-start on boot
journalctl -u vep-police-agent -f      # View logs

# Delete the systemd unit
sudo ./scripts/create-systemd-unit.sh --delete
```

**Raw Container Run** (using podman/docker directly):

```bash
# From the project root directory
podman run --rm --pull=newer \
    -v "$(pwd):/workspace:ro" \
    -v "$(pwd)/cache:/workspace/cache:rw" \
    -v "$(pwd)/output:/workspace/output:rw" \
    -w /workspace \
    quay.io/mabekitzur/vep-police-agent:latest \
    --api-key /workspace/API_KEY \
    --google-token /workspace/GOOGLE_TOKEN \
    --github-token /workspace/GITHUB_TOKEN \
    --sheet-id YOUR_SHEET_ID \
    --one-cycle
```

**Note**:
- `-v "$(pwd):/workspace:ro"` mounts your project directory as read-only (credentials stay secure)
- `-v "$(pwd)/cache:/workspace/cache:rw"` mounts cache directory as read-write for persistence
- `-v "$(pwd)/output:/workspace/output:rw"` mounts output directory for status snapshots
- `-w /workspace` sets the working directory so `/workspace/API_KEY` paths work correctly
- Run this from the project root directory where your credential files are located

### Command Line Options

**Credentials:**
| Flag | Description |
|------|-------------|
| `--api-key PATH` | Gemini API key file |
| `--google-token PATH` | Google Service Account JSON file |
| `--github-token PATH` | GitHub PAT file (optional, recommended) |
| `--resend-api-key PATH` | Resend API key for email |
| `--slack-webhook-url PATH` | Slack webhook URL file |
| `--sheet-id ID` | Google Sheets ID (from URL) |

**Execution modes:**
| Flag | Description |
|------|-------------|
| `--one-cycle` | Run once and exit |
| `--immediate-start` | Start immediately (don't wait for round hour) |
| `--debug MODE` | Debug mode: `discover-veps` or `test-sheets` |

**Skip flags** (for testing/debugging):
| Flag | Description |
|------|-------------|
| `--skip-monitoring` | Skip all monitoring checks |
| `--skip-sheets` | Skip Google Sheets updates |
| `--skip-send-email` | Skip email alerts |
| `--skip-send-slack` | Skip Slack alerts |

**Mock/test flags:**
| Flag | Description |
|------|-------------|
| `--fastest-model` | Use fast model for all nodes |
| `--mock-veps` | Use mock VEPs (no GitHub fetch) |
| `--mock-analyzed-combined` | Skip LLM in analyze node |
| `--mock-alert-summary` | Skip LLM in alert node |
| `--use-state-cache` | Use cached state from previous run |
| `--veps 491,vep-0465` | Debug subset: only these VEPs. Force-skips board/sheets/email/Slack writes, detect_changes and snapshots (`output/board_fields.json` is still written), and writes the state cache to `cache/state_cache_subset.json` |

**Cache control:**
| Flag | Description |
|------|-------------|
| `--index-cache-minutes N` | Cache age in minutes (default: 60) |
| `--no-index-cache` | Disable index caching |
| `--clear-history` | Clear all caches and exit |

### Debug Modes

**Discover VEPs** (indexes and prints VEP data, then exits):
```bash
./scripts/debug/debug-vep-index.sh
```

**Test Sheets** (tests Google Sheets integration with mock data):
```bash
./scripts/debug/debug-test-sheets.sh
```

**Test Email** (tests email alert functionality with mock data):
```bash
./scripts/debug/debug-test-email.sh
```

**Test Slack** (tests Slack alert functionality with mock data):
```bash
./scripts/debug/debug-test-slack.sh
```

## Configuration

### Models

Two-tier approach configured in `config.py`:
- **Fast model**: Fetch nodes (`fetch_veps`, `check_*`).
- **Powerful model**: Analysis nodes (`analyze_combined`, `update_sheets`, `alert_summary`).

Override models via environment variables:
- `FAST_MODEL` (default: `gemini-4-hydrogen`)
- `HEAVY_MODEL` (default: `gemini-4-neon`)
- `DEFAULT_MODEL` (default: same as `FAST_MODEL`)
- `FAST_THINKING_LEVEL` (default: `low`) - thinking level for fast-tier nodes; empty string for model default
- `HEAVY_THINKING_LEVEL` (default: `high`) - thinking level for heavy-tier nodes; empty string for model default

The tier is resolved by node name (heavy: `analyze_combined`, `update_sheets`, `alert_summary`; everything else fast), not by model name, so single-model setups work.

Other LLM settings (all env-overridable):
- `LLM_TIMEOUT_FAST` (default: `300`) / `LLM_TIMEOUT_HEAVY` (default: `900`) - per-call timeout in seconds; the SDK aborts the HTTP call itself (surfacing as 504 DEADLINE_EXCEEDED) and the wrapper retries a timeout at most once, client-side or server-side alike
- `LLM_MAX_OUTPUT_TOKENS` (default: `65536`) - output token cap per call (thinking tokens count against it)
- `LLM_SDK_MAX_RETRIES` (default: `1`) - SDK-level retries per call, kept low so they don't multiply with wrapper retries
- `FETCH_TOOL_RESULT_MAX_CHARS` (default: `20000`) - per-tool-result cap fed back into the conversation (head-biased truncation)
- `FETCH_INPUT_TOKEN_BUDGET` (default: `650000`) - past this projected input size the fetch tool loop stops and the node answers with the data gathered so far
- `FETCH_INPUT_TOKEN_HARD_CAP` (default: `900000`) - past this the newest tool results are also shrunk so the final call fits the context window
- `ANALYZE_USE_TOOLS` (default: `false`) - when false, analyze_combined makes a direct structured-output call with no GitHub tools and no MCP server
- `ALERT_SUMMARY_USE_LLM` (default: `false`) - when false, alert_summary uses the deterministic fallback summary instead of an LLM call

Use `--fastest-model` to force the fast model everywhere for testing.

### Google Sheets

1. Share your sheet with the service account email (from `GOOGLE_TOKEN`).
2. Grant **Editor** access.
3. Pass sheet ID via `--sheet-id` (from URL: `docs.google.com/spreadsheets/d/{ID}/edit`).

### Email (Resend)

1. Get free API key from https://resend.com/api-keys.
2. Save to `RESEND_API_KEY` file.
3. Configure recipients in `config.py` or via `EMAIL_RECIPIENTS` env var.

### Slack

1. Create webhook at https://api.slack.com/apps → Incoming Webhooks.
2. Save URL to `SLACK_WEBHOOK_URL` file.

Alerts are color-coded by severity (Critical=red, High=orange, Medium=yellow, Low=green).

### Scheduling

All operations run every 12 hours on round hours by default. Configure intervals in `config.py` (`FETCH_VEPS_INTERVAL_SECONDS`, etc.). Use `--immediate-start` to skip waiting for round hour.

### Caching

Cache files in `cache/` directory:
- `index_cache.json`: VEP data from GitHub (default: 60 min).
- `state_cache.json`: State snapshot for `--use-state-cache`.
- `state_cache_subset.json`: Same, but written by `--veps` subset runs so prod's cache is not polluted.
- `history/`: Snapshots for change detection (keeps last 24).
- `alert_persistence.json`: Tracks escalation logic.

Use `--clear-history` for a fresh start.

## Status Snapshots & Diff-Based Testing

Each agent cycle produces deterministic output files in `output/`:

| File | Description |
|------|-------------|
| `vep_snapshot_YYYYMMDD_HHMM.yaml` | Timestamped VEP status (sorted, fixed field order). Last 10 kept. |
| `realizations.txt` | Changes vs previous run + anomaly flags |
| `board_fields.json` | Per VEP, the exact Agent Urgency / Agent Comment / Proposal PRs / Impl PRs text the board update writes, plus the board Status. Also written with `--skip-update-board` and `--veps`, so any run can be graded with `eval/grade.py` |

**Diff-based review workflow:**

```bash
# Diff the two most recent snapshots
diff output/vep_snapshot_20260330_1400.yaml output/vep_snapshot_20260331_1400.yaml

# Or read the realizations file directly (auto-diffs the last two snapshots)
cat output/realizations.txt
```

The realizations file flags anomalies automatically (VEPs disappearing, PR counts
decreasing, compliance regressions, attention level regressing e.g. ok -> needs_attention)
- no LLM involved, purely deterministic checks.

**Snapshot validation** (integration test equivalent):

```bash
# Run a full cycle with output-only flags
python main.py --one-cycle \
  --api-key API_KEY --google-token GOOGLE_TOKEN \
  --github-token GITHUB_TOKEN --skip-sheets --skip-send-email \
  --skip-send-slack --skip-update-board

# Verify output files exist and look correct
ls output/vep_snapshot_*.yaml
cat output/realizations.txt
```

### Replaying analysis on a cached state

`scripts/replay_analyze.py` re-runs analyze_combined on a saved state cache -
no graph, no scheduler, no external writes. Useful for tuning the heavy
model / thinking level / timeout against real batch shapes:

```bash
# Inside the container, from /workspace
python3 scripts/replay_analyze.py \
  --state-cache cache/state_cache_subset.json \
  --out output/replay_analyze.json

# Optional: replay only some VEPs
python3 scripts/replay_analyze.py --veps 491,465

# Frozen: replay a fixed state/index pair whatever its age, no live GitHub
python3 scripts/replay_analyze.py --state-cache cache/state_cache_subset.json \
  --frozen cache/index_cache.json
```

Without `--frozen`, an index cache older than 240 minutes is rebuilt from live
GitHub. `--frozen [INDEX_CACHE]` (default `cache/index_cache.json`) uses the
cache at any age, exits if it cannot be loaded, and skips the live state lookup
for impl PRs a tracker lists but the index lacks (they are dropped).

The analysis clock is pinned to the state cache's saved timestamp, so replaying
the same frozen state/index pair computes the same urgency levels before the
LLM step on any day (the LLM's adjustments and comments still vary run to
run). `--now TIMESTAMP` overrides the clock (ISO 8601, a date-only value means
00:00 UTC). Reproducibility holds with `--frozen` - without it a stale index
cache is rebuilt from live GitHub and impl PRs the index lacks get a live
state lookup, mixing today's data into the pinned clock.

Prints a per-VEP table (number, urgency, comment) plus wall time per batch,
writes `{number: {urgency, comment, attention_level, ...}}` to `--out`, and
the would-be board fields to `--board-fields` (default `output/board_fields.json`).
Model/thinking/timeout come from the usual env vars (`HEAVY_MODEL`,
`HEAVY_THINKING_LEVEL`, `LLM_TIMEOUT_HEAVY`).

## Evaluation

`eval/` grades the agent's board fields against hand-audited labels, offline
(no network, no LLM). Every run writes its would-be board fields to
`output/board_fields.json`, so any run - normal, skip-flagged, or a frozen
replay - can be graded:

```bash
python3 eval/grade.py output/board_fields.json
```

CI runs the tests on every PR, pins the dev-set baseline numbers, and
enforces the eval rules: labels change only in label PRs, and no eval
VEP or PR number may appear anywhere the agent reads. See `eval/README.md`
for metrics, the frozen-replay workflow, and the label discipline.

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Sheets "entity not found" | Share sheet with service account email, grant Editor access |
| GitHub rate limits | Add `GITHUB_TOKEN` (5000 req/hr vs 60 without) |
| Stale VEP data | Use `--no-index-cache` or delete `cache/index_cache.json` |

## Credits

Developed with **Cursor** and **Claude Code**. PR tracking patterns inspired by [vladikr/vepMonitoring](https://github.com/vladikr/vepMonitoring).

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]
