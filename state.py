from datetime import datetime
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langchain_core.messages import BaseMessage
from pydantic import AliasChoices, BaseModel, Field


def merge_dict_reducer(x: dict[str, Any], y: dict[str, Any]) -> dict[str, Any]:
    """Reducer function to merge two dictionaries."""
    if not x:
        return y or {}
    if not y:
        return x or {}
    return {**x, **y}


def concat_list_reducer(x: list[Any], y: list[Any]) -> list[Any]:
    """Reducer function to concatenate two lists."""
    if not x:
        return y or []
    if not y:
        return x or []
    return x + y

class ReleaseScheduleDelay(BaseModel):
    """Represents a delay in the release schedule for a specific milestone."""
    topic: Literal['enhancement_freeze', 'code_freeze', 'kubevirt_release']
    original_date: datetime
    delay_date: datetime
    is_current_release: bool
    reasons: list[str]
    notes: str

class ReleaseSchedule(BaseModel):
    """Parsed release schedule from kubevirt/sig-release.
    
    Contains all key dates for a release cycle including Enhancement Freeze (EF),
    Code Freeze (CF), and General Availability (GA) dates.
    """
    version: str  # e.g., "v1.8"
    enhancement_freeze: datetime  # EF - deadline for VEP acceptance
    code_freeze: datetime  # CF - deadline for code implementation
    kubevirt_release: datetime  # GA - general availability date
    freeze_delays: list[ReleaseScheduleDelay]  # Any delays to the original schedule

class VEPMilestone(BaseModel):
    """VEP milestone tracking information for a specific release.
    
    Tracks the VEP's status in the release cycle, promotion phase, exception status,
    and whether all code PRs have been merged. Status, promotion phase and target
    stage come from the human-set board fields - "unset" / "unknown" mean the
    field is empty on the board.
    """
    version: str  # Release version this milestone is for (e.g., "v1.8")
    status: Literal['Proposed for consideration', 'Tracked', 'Unchanged', 'Removed from Milestone', 'Exception Required', 'At risk', 'Complete', 'unset']
    promotion_phase: Literal['Net New','Remaining','Graduating','Deprecation', 'unknown']
    exception_phase: Literal['Accepted', 'Pending', 'Rejected', 'Completed', 'None']
    target_stage: Literal['Alpha', 'Beta', 'Stable', 'Deprecation/Removal', 'unknown']
    all_code_prs_merged: bool  # Whether all implementation PRs are merged

class VEPCompliance(BaseModel):
    """Compliance facts measured for a VEP at discovery time."""
    # State caches written before the tracker_closed rename store the same
    # fact as "vep_merged" - accept both so old caches still load.
    tracker_closed: bool = Field(validation_alias=AliasChoices("tracker_closed", "vep_merged"))  # Tracking issue is closed
    prs_linked: bool  # Tracking issue body or a human board field links an impl PR
    labels_valid: bool  # Tracking issue has a known SIG label

class VEPActivity(BaseModel):
    """Activity metrics for monitoring VEP progress.
    
    Used to detect inactive VEPs and review lag times.
    """
    last_activity: datetime  # Last update time (from issue/PR updates)
    days_since_update: int  # Days since last activity
    review_lag_days: int | None = None  # Days since last review (None if no reviews)

class VEPComment(BaseModel):
    """A human comment on a VEP tracking issue.

    Owner intent (committing to or declining a release, naming a target
    stage) often lives only in these comments, so they are kept as quoted
    facts for the analysis. Bots and slash-command-only comments are
    filtered out before they get here.
    """
    author: str | None  # Login of the commenter; None for deleted accounts
    created_at: datetime
    body: str

class VEPPing(BaseModel):
    """A pending ask to the VEP owner on the tracking issue.

    A comment by a release-team member or enhancements approver that
    @-mentions the owner (an assignee or the issue author), with no later
    human comment by anyone the ask mentions or any assignee. Slash
    commands, bot comments and label changes do not answer it. Proposal-PR
    authors are not matched yet: the PR index carries no author field.
    """
    asked_by: str  # Login of the asker
    asked_at: datetime
    days_unanswered: int
    mentions: list[str] = []  # Owner logins the ask @-mentions

class PRInfo(BaseModel):
    """Structured PR information with core fields we monitor.
    
    Contains essential PR data for compliance checking and activity monitoring.
    The full GitHub API response is preserved in github_data for reference.
    """
    number: int
    title: str
    url: str
    state: str  # "open", "closed", "merged"
    created_at: datetime
    updated_at: datetime
    author: str
    merged_at: datetime | None = None

    # GitHub label names (e.g. "do-not-merge/hold", "lifecycle/rotten",
    # "needs-rebase"). Populated for implementation PRs from the PRs index -
    # blocking labels feed the "implementation is demonstrably blocked" guard.
    labels: list[str] = []

    # Draft PRs are the author's unfinished work: never "awaiting review".
    # From the PR listings (both repos) and the conversation fetch.
    is_draft: bool = False

    # Grounded conversation signals (see services.indexer.derive_pr_conversation_signals):
    # author, reviews, approved_count, changes_requested_count, changes_requested_unaddressed,
    # unaddressed_by, last_comment_author, last_comment_date,
    # days_since_last_human_activity, last_commit_pushed_at, is_draft, labels,
    # blocking_labels, has_lgtm, has_approved, approved_vep_labeled_at,
    # commit_count, waiting_on, waiting_reason, waiting_days,
    # days_since_author_activity, recent_comments. Empty dict if not enriched.
    conversation: dict[str, Any] = Field(default_factory=dict)

    # Full GitHub API response stored here for reference
    # Allows access to any field not explicitly defined above
    github_data: dict[str, Any] = Field(default_factory=dict)

    class Config:
        extra = "allow"  # Allow extra fields from GitHub API that aren't defined above

class IssueInfo(BaseModel):
    """Structured issue information with core fields we monitor.
    
    Used for tracking issues, especially the main VEP tracking issue.
    Full GitHub API response preserved in github_data for reference.
    """
    number: int
    title: str
    url: str
    state: str  # "open", "closed"
    created_at: datetime
    updated_at: datetime
    author: str
    labels: list[str] = []  # GitHub labels (SIG labels, target release, etc.)

    # Full GitHub API response stored here for reference
    github_data: dict[str, Any] = Field(default_factory=dict)

    class Config:
        extra = "allow"  # Allow extra fields from GitHub API

class VEPPostFreeze(BaseModel):
    """The Code-Freeze merge policy for a VEP's implementation PRs.

    kubevirt's freeze is selective and bounded: during the Code Freeze
    window (Code Freeze to Code Thaw, when merging rules return to normal)
    only impl PRs on a merge route - approved-vep, a critical bugfix
    (kind/bug or kind/flake with priority/critical-urgent) or a granted
    freeze exception - may merge, so an open impl PR on a route is awaiting
    merge - not incomplete and not lacking an exception. Computed in code
    from the release schedule and PR labels, never guessed by the LLM. None
    on a VEP restored from an older state cache means the fact was not
    computed.
    """
    in_code_freeze: bool = False  # Inside the [Code Freeze, Code Thaw) window (False when unknown)
    merge_eligible_impl_prs: list[int] = []  # Open impl PRs on a freeze merge route
    merge_blocked_impl_prs: list[int] = []  # Open impl PRs without one, not mergeable while frozen


class RelatedVEP(BaseModel):
    """Another VEP linked to this one, found in code at discovery time.

    The evidence lines say how the index links the two (see
    services.related_veps). The other fields snapshot the related VEP's own
    code-computed facts at discovery time, so a related VEP outside the
    analyzed set (off this release's board, or left out of a --veps subset)
    still has a state line.
    """
    tracking_issue_id: int
    title: str
    evidence: list[str] = []
    on_board: bool = False  # On this release's board
    tracker_state: str = "open"  # Tracking issue state, "open" or "closed"
    status: str | None = None  # Board Status ("unset" when empty), None off the board
    scope: str | None = None  # Code-computed scope, None when not computed
    target_stage: str | None = None  # Resolved target stage, None when not computed


class VEPContext(BaseModel):
    """Raw context data fetched by monitoring nodes.

    This stores raw data fetched by the lightweight fetch nodes (check_deadlines,
    check_activity, check_compliance, check_exceptions, check_phase_risks). The data here is NOT analyzed -
    analysis is done by analyze_combined which has access to ALL context at once.

    Each field corresponds to data fetched by a specific check node.
    """
    # From check_deadlines - deadline-related raw data
    deadline: dict[str, Any] = Field(default_factory=dict)
    # From check_activity - activity-related raw data
    activity: dict[str, Any] = Field(default_factory=dict)
    # From check_compliance - compliance-related raw data
    compliance: dict[str, Any] = Field(default_factory=dict)
    # From check_exceptions - exception-related raw data
    exceptions: dict[str, Any] = Field(default_factory=dict)
    # From check_phase_risks - phase-specific risk data
    phase_risks: dict[str, Any] = Field(default_factory=dict)


class VEPInfo(BaseModel):
    """Core VEP data structure with all tracking information.

    This represents a single Virtualization Enhancement Proposal (VEP) with all
    its metadata, compliance status, activity metrics, and related PRs/issues.
    Used throughout the agent for monitoring, compliance checking, and notifications.
    """
    # Required core fields
    tracking_issue_id: int  # GitHub issue number that tracks this VEP
    name: str  # "vep-" + zero-padded tracking issue number (e.g., "vep-0525")
    title: str  # VEP title
    owner: str  # GitHub username of VEP owner
    owning_sig: str  # Primary SIG: "compute", "network", or "storage"
    status: str  # Current status from tracking issue
    last_updated: datetime  # Last update timestamp
    created_at: datetime  # Creation timestamp

    # Structured nested models - validated and type-safe
    current_milestone: VEPMilestone  # Current release milestone status
    compliance: VEPCompliance  # Compliance check results
    activity: VEPActivity  # Activity metrics for monitoring

    # Related GitHub resources
    tracking_issue: IssueInfo | None  # Full tracking issue data from GitHub
    enhancement_prs: list[PRInfo] = []  # PRs in kubevirt/enhancements repo (VEP creation/updates)
    implementation_prs: list[PRInfo] = []  # PRs in kubevirt/kubevirt repo (actual code implementation)

    # Raw context data fetched by monitoring nodes (NOT analyzed - just raw data)
    context: VEPContext = Field(default_factory=VEPContext)

    # Tracker-scope signals, computed in code at discovery time (owner
    # statement beats board Status beats tracker body). "unset" scope /
    # None target stage mean the signals were not computed (e.g. a VEP
    # restored from an older state cache).
    scope: Literal['out', 'committed', 'declared', 'undeclared', 'unset'] = 'unset'
    scope_evidence: str | None = None  # Why the scope was derived, one line
    resolved_target_stage: Literal['Alpha', 'Beta', 'Stable', 'Deprecation/Removal', 'unknown'] | None = None
    owner_statements: list[VEPComment] = []  # Human comments on the tracking issue
    pending_ping: VEPPing | None = None  # Unanswered ask to the owner, if any
    owner_silent: bool = False  # Pending ask unanswered past the silence threshold
    # Attention ceiling for a silent owner: "needs_attention" only inside the
    # three-weeks-before-a-freeze window, else "watch". None when not silent.
    owner_silent_band: Literal['watch', 'needs_attention'] | None = None

    # Code-Freeze merge policy for the implementation PRs (see
    # VEPPostFreeze), computed in code at discovery time.
    post_freeze: VEPPostFreeze | None = None

    # Other VEPs the index links to this one (sub-issue links, trackers or
    # proposals naming each other, proposals editing each other's design
    # directory), computed in code at discovery time.
    related_veps: list[RelatedVEP] = []


    # Flexible extensions - structure varies, so Dict allows flexibility
    target_release: str | None = None  # Target release version (e.g., "v1.8")
    exceptions: dict[str, Any] = {}  # Exception requests and status - structure varies by VEP
    analysis: dict[str, Any] = {}  # LLM-generated insights and analysis from analyze_combined
    notes: str | None = None  # Free-form notes for human review

    # Project board metadata from GitHub Project V2
    board_fields: dict[str, Any] | None = None  # All project board field values (Status, Priority, dates, etc.)

class VEPState(TypedDict):
    """LangGraph state schema - the entire state of the VEP governance agent.
    
    This is the top-level state that flows through the LangGraph state machine.
    All nodes read from and write to this state. TypedDict is used (not Pydantic)
    for performance - state updates are frequent and TypedDict is lightweight.
    """
    # Required by LangGraph for LLM interactions
    messages: list[BaseMessage]

    # Release tracking
    current_release: str | None  # Active release version (e.g., "v1.8")
    release_schedule: ReleaseSchedule | None  # Parsed schedule with EF/CF dates

    # VEP data
    veps: list[VEPInfo]  # All VEPs being tracked

    # Task scheduling and tracking
    last_check_times: Annotated[dict[str, datetime], merge_dict_reducer]  # Last execution time per node/task (merged from parallel nodes)
    next_tasks: list[str]  # Tasks the scheduler should run next

    # State management
    alerts: Annotated[list[dict[str, Any]], concat_list_reducer]  # Alerts queued for notification (deadline warnings, compliance issues, etc.) - reset by fetch_veps at the start of each cycle, analyze_combined appends the cycle's findings
    alert_summary_text: str | None  # Human-readable summary text for email alerts
    board_hygiene: list[str]  # Board hygiene digest lines from fetch_veps (human fields, release team)
    general_insights: list[str]  # General insights and patterns across all VEPs (overall release health, trends, cross-VEP patterns) - each insight as a separate string
    vep_summary_table: list[dict[str, Any]]  # Per-VEP summary table (urgency, status, PR links) built by analyze_combined
    detected_changes: dict[str, Any] | None  # Changes detected vs previous run (from detect_changes node)
    sheets_need_update: bool  # Flag indicating Google Sheets needs syncing
    errors: list[dict[str, Any]]  # Errors encountered during processing
    config_cache: dict[str, Any]  # Cached configuration (VEP template, process docs, etc.)
    vep_updates_by_check: Annotated[dict[str, list[VEPInfo]], merge_dict_reducer]  # Temporary storage for VEP updates from parallel checks (merged from parallel nodes)
    
    # Google Sheets configuration
    sheet_config: dict[str, Any]  # Sheet configuration: sheet_id, create_new, sheet_name, etc.
    
    # Configuration flags
    analysis_now: NotRequired[datetime | None]  # Clock analyze_combined measures ages and urgency against (tz-aware UTC). Replay pins it, unset means wall clock
    index_cache_minutes: int  # Maximum age of index cache in minutes
    one_cycle: bool  # Flag to indicate if the agent should run only one cycle
    _exit_after_sheets: bool | None  # Internal flag to signal exit after sheets update
    skip_monitoring: bool  # Flag to skip monitoring checks for faster debugging
    skip_sheets: bool  # Flag to skip sheet updates for faster debugging
    skip_update_board: bool  # Flag to skip writing to GitHub project board
    skip_send_email: bool  # Flag to skip sending email alerts
    skip_send_slack: bool  # Flag to skip sending Slack alerts
    mock_veps: bool  # Flag to use mock VEPs instead of fetching from GitHub
    mock_analyzed_combined: bool  # Flag to skip LLM in analyze_combined node
    mock_alert_summary: bool  # Flag to skip LLM in alert_summary node
    immediate_start: bool  # Flag to start immediately without waiting for round hour
    use_state_cache: bool  # Flag to use cached state from previous run on first cycle
    vep_filter: list[str]  # Debug subset: --veps tokens; non-empty filters fetch_veps to these VEPs only
    _state_cache_used: bool  # Internal flag tracking if state cache was used this run
    _force_sheets_update: bool  # Internal flag to force sheets update on first cache cycle