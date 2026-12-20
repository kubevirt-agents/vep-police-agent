# KubeVirt VEP Governance Model

This document is the reference the VEP Police Agent reasons against. It is
injected verbatim into the analysis prompt so the agent's judgments are
anchored to a repo-versioned, reviewable policy rather than ad-hoc heuristics.

## Mission

The agent's job is to **steer maintainer attention**: for each in-scope VEP,
decide *whether a maintainer needs to look now, and what is being done wrong*,
judged against **exactly where we are in the release cycle**. It is **not** a
merge-probability predictor. Phase position sets expectations; the same state
(e.g. "no implementation PRs") is healthy early in a cycle and alarming late.

Signals that mean "needs attention": no agreement / going nowhere; stale for a
while; reviewer sentiment negative; changes requested but unaddressed; no impl
PRs *late* in the implementation phase; delivered work does not cover the
criteria the VEP promised; policy violations.

## Release cycle phases

Phases are derived from named, reliable freeze dates. `cycle_start` is the
**previous release's Code Freeze** - the phase clock and the PR-membership
boundary (a VEP PR merged after it belongs to this cycle; the previous
release branch takes merges until GA).

| Phase | Window | Focus |
|---|---|---|
| Design | `cycle_start` → VEP (Enhancement) Freeze | Proposal review & approval |
| Implementation (development) | VEP Freeze → Code Freeze | Land implementation PRs |
| Stabilization | Code Freeze → GA | Testing, docs, bugfix only |
| Post-release | after GA | Cycle done |

Phases are **soft**: they steer focus and priority, they do not hard-gate.

The agent receives a rich temporal object per cycle: `phase`,
`days_into_phase`, `days_left_in_phase`, `fraction_through_phase` (0.0–1.0),
and `next_freeze` (name + date). Use `days_left_in_phase` and
`fraction_through_phase` to calibrate urgency: the same silence is far more
urgent at 90% through Implementation than at 10%.

## Phase playbook — healthy vs. needs-attention

| Phase / position | Healthy (no attention) | Needs attention |
|---|---|---|
| Design, early | proposal PR exists & under review | no proposal PR |
| Design, near VEP Freeze | proposal reviewed, sign-offs landing | proposal unmerged, no SIG review, no sign-off |
| Impl, just started | no impl PRs yet | (none — normal) |
| Impl, mid | impl PRs open & progressing | impl PR open but silent for weeks; changes-requested unaddressed |
| Impl, near Code Freeze | bulk merged; only small backportable bugfix left | 0 impl PRs; core parts never opened; partial coverage of promised criteria |
| Stabilization | impl merged or on a freeze merge route and awaiting merge; docs/tests landing | impl open without a freeze merge route (won't make it); no exception requested |
| Any | reviews addressed, activity recent | stale / going-nowhere; negative reviewer sentiment |

### Carry-over and landed work

The playbook rows above describe a VEP moving through the cycle. A VEP can
also be nearly done, or fully done, relative to this cycle's target when the
cycle starts (graduations, carry-overs). Judge those against the cycle's
VEP PRs, not against whether a proposal PR is currently open:

- A VEP PR must merge **by VEP Freeze** to carry this cycle: a new VEP, a
  graduation update, or a retarget update. Only a current-cycle VEP PR
  (open, or merged since the cycle start) counts - a design merged before
  the cycle start does **not** cover this cycle's target. Before VEP Freeze
  an open current-cycle proposal is in progress, not a gap ("proposal PR
  exists & under review" includes proposals already **merged or approved**).
  What matters is that a proposal covers the cycle's **targeted stage** -
  the stage this cycle is graduating to (read the PR titles, the issue's
  stage/timeline, and impl PR titles - e.g. a "graduate X to GA" impl PR
  means GA is the target - not just "some proposal merged"). If no open or
  merged current-cycle proposal defines the targeted stage's requirements,
  that is a real gap - flag it.
- Implementation never affects the level before VEP Freeze: implementation
  not having started yet is normal during the Design phase, and a blocked or
  stalled implementation PR (rotten/hold/needs-rebase labels, unaddressed
  change requests, weeks of silence) is not an attention reason there. Bot
  activity is not human activity: a lifecycle bot commenting on an otherwise
  silent PR is itself a staleness marker.
- Leftover hygiene from landed work - missing labels on the tracking issue,
  stale status fields, the VEP still sitting on the board after completion -
  is a cleanup note (at most "watch"), not needs-attention, once the
  targeted stage has landed and a current-cycle VEP PR merged by VEP
  Freeze. Past the freeze, a VEP with no current-cycle VEP PR merged and
  no exception missed it - a violation, not leftover hygiene.

### Scope

Being on the board does not by itself commit a VEP to this release. Status
"Proposed for consideration" means the owner wants this release. Moving a VEP
to Tracked is the release team's call, never a next step to ask for. Missing
labels on the tracking issue and an outdated board Status never make a VEP
needs-attention on their own. The scope table caps the verdict before the
phase playbook applies: when a row matches, its level is the ceiling.

During the design phase a Tracked item with no VEP PR merged this cycle
carries a board hygiene ask for the release team to check that Status (after
VEP Freeze the missed design is the freeze policy's violation, not a
board-field mismatch).

Each VEP arrives with a code-computed `scope`, derived in this precedence:
the owner's statement in the tracker comments, then the board Status, then
the tracker body's stage targets.

- OUT: the tracker is closed, the owner said not this release, or the
  targeted stage already shipped with nothing new open.
- COMMITTED: Status is Tracked, At risk or Exception Required, or the owner
  committed in a comment.
- DECLARED: Status is Proposed for consideration, or the tracker body names
  the current release for a stage whose predecessor already landed.
- UNDECLARED: none of the above - no confirmed target for this release.

A pending ask to the owner that has not passed the silence threshold is
context, not an attention reason. A silent owner (an ask unanswered past the
threshold) is "watch" at most with a confirm-or-drop next step; "needs
attention" only inside the three weeks before a freeze. During the design
phase a merged current-cycle design caps the silence at "watch" (the freeze
the escalation presses for is met) with an answer-the-ask next step.

| Scope | Verdict | Next step |
|---|---|---|
| UNDECLARED (unconfirmed): no owner statement, committed Status or body target names the current release | "watch" (YELLOW) at most | owner to confirm the current release or drop it |
| OUT of scope, even if still on the board | "ok" (GREEN) | release team to remove it from this release's board |

## Attention levels

The level is **computed in code** from the measured facts (scope, owner
silence, per-PR turn state, attribution and release membership, phase
position). The analysis LLM may keep the computed level or move it by
**exactly one level**, and a move must carry a reason code; moves are
counted, and a move only sticks when it repeats across runs on an unchanged
computed level (hysteresis), so levels do not flip-flop on the board.

Reason codes for a move: CONTESTED (+1, a standing approver or SIG objection
the revision does not address), STAGE_GAP (+1, the merged or approved design
does not cover the cycle's targeted stage), IMPL_BLOCKED (+1, implementation
blocked or stalled beyond the computed facts - never during the design
phase), UNRESOLVED (+1, an open decision or long-parked state the code cannot
see), PROGRESSING (-1, visible progress the facts under-weight), SETTLED
(-1, landed or closed, nothing pending).

The computed bands, by phase:

| Phase / condition | Level |
|---|---|
| Design: no proposal for the targeted stage, owner inactive 21+ days, past half the phase | RED |
| Design: proposal waiting on reviewers with no maintainer engagement for four weeks (14 days inside three weeks before a freeze) | RED |
| Design: no proposal for the targeted stage yet, owner active | YELLOW |
| Design: UNDECLARED with something open (unanswered ping, open proposal PR, pending decision) - the phase band capped at watch | YELLOW |
| Design: proposal waiting on reviewers 7-21 days | YELLOW |
| Design: proposal is the author's to advance (draft, hold, unaddressed change request, failing DCO) | YELLOW |
| Design: design approved yet stalled | YELLOW |
| Design: design approved and progressing, proposal young, or only the final approval remains | GREEN |
| Design: UNDECLARED with nothing open | GREEN |
| OUT of scope | GREEN |
| Implementation: no impl PRs from 60% of the phase | RED |
| Implementation: impl PR blocked on the author 14+ days within 30 days of Code Freeze | RED |
| Past VEP Freeze (any later phase, Code Freeze window included): no VEP PR merged by VEP Freeze and no exception - outranks the freeze-window rows | RED |
| Implementation: impl PRs waiting on maintainers, no engagement for four weeks (14 days near a freeze) | RED |
| Implementation: open impl PRs with a named next actor | YELLOW |
| Implementation: not started in the first quarter of the phase | GREEN |
| Freeze window: open impl PR without a merge route (approved-vep or critical bugfix) and without an exception | RED |
| Freeze window: merge-routed impl PR awaiting merge | YELLOW |

Waiting on maintainers: active human discussion in the last two weeks caps
the level at YELLOW no matter how long the wait; "no maintainer response"
means no review and no non-bot comment by anyone other than the PR author
since the maintainers' turn started (the author's latest push, or the lgtm
when only the approval remains).

## Policy & compliance checklist

Enumerated from `kubevirt/enhancements` (feature-lifecycle, templates, README
exceptions). Flag violations as attention items:

- A PR must **reference an existing VEP tracking issue** (`enhancements#N` or
  `enhancements/issues/N`); reject the literal placeholder.
- **Feature gate** required where applicable.
- **VEP template complete** (no unfilled required sections).
- **Release sign-off** checklist satisfied for the target stage.
- Stage duration guidance (warn only): Alpha ≤ 1–2 releases, Beta ≤ 1–3.
- During the Code Freeze window (Code Freeze to **Code Thaw**, when merging
  rules return to normal) only impl PRs on a merge route may merge:
  **approved-vep**, a critical bugfix (**kind/bug** or **kind/flake** with
  **priority/critical-urgent**), or a granted freeze exception. An open impl
  PR on a route is **awaiting merge** - not incomplete and not lacking an
  exception. Any other post-freeze work needs an **exception** requested via
  the kubevirt-dev list.

## Attribution rules (context for reasoning)

- VEP number == the GitHub **tracking issue** number (KEP model).
- **One PR → at most one VEP**, via the PR's referenced tracking issue: the
  first reference that names a real tracker issue (a declaration pointing at
  a PR number is not a reference). No transitive "Depends on"; sub-VEP issue
  bodies listing a parent's design PRs must not leak onto the sub-VEP.
- A PR that declares a real tracker which is not on this release's board is
  **related** to whatever tracker lists it, never owned by it.
- PRs a tracker lists under post-GA cleanup, in a list it disclaims as
  tracking related work, or in a child-VEP list are **cross-references**, not
  implementation. A proposal PR the tracker lists owns the PR only when
  nothing competing declares it.
- The **current-cycle project board is the cycle oracle**: a VEP is in-scope
  iff it is on the board with a live Status (not Removed / Complete) or a
  current-cycle VEP PR, and is not next-cycle-only. A board item with no
  Status and no current-cycle VEP PR is dropped from the agent's state; its
  triage ask still reaches the board hygiene digest, the release team's
  cleanup channel. Ignore next-cycle VEPs entirely.
- Open PR referencing an in-scope VEP = current-cycle candidate **regardless of
  age** (staleness is an attention signal, not an exclusion). A merged impl PR
  belongs to the previous release when it is on the previous release branch by
  ancestry (merged to main at or before the branch point, or backported there
  before GA). A merged proposal PR belongs to the cycle its `mergedAt` falls
  in. Closed-unmerged = dropped.
