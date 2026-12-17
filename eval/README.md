# Evaluation

Offline grading of the agent's four board fields (Agent Urgency, Agent
Comment, Proposal PRs, Impl PRs) against hand-audited labels. No network, no
LLM, stdlib only.

Layout:

- `grade.py` - the grader. Input is a board-fields file (see below) or a
  `main.py --attribution-dump` dump. Writes a human report to stdout and,
  with `--json`, the full per-item detail.
- `labels/` - machine-readable answer key, one JSONL record per VEP
  (`correct_urgency`, `proposal_prs`, `impl_prs` + `impl_prs_alt` for the
  debatable ancestry calls, `comment_factual_error`).
- `urgency_rows.json` - the VEP-to-rubric-row mapping of the dev set
  (plan item 6 examples). Eval-only tuning aid: the deterministic level is
  computed from facts, never from this table, and no VEP number in it may
  reach the prompt or the governance doc (CI enforces the latter).
- `fixtures/` - the agent's board fields as of a given board snapshot.
  `board-20261129.json` is the dev set (86 rows, 85 labelled). Public
  GitHub data, tokens stripped.

## Grading a run

Every run (including `--skip-update-board` and `--veps` subset runs) writes
the exact board field values it would write to `output/board_fields.json`.
Grade it:

```bash
python3 eval/grade.py output/board_fields.json
```

For fetch-layer changes, grade the deterministic attribution instead:

```bash
python3 main.py --attribution-dump ...   # writes output/attribution_dump.json
python3 eval/grade.py output/attribution_dump.json
```

To re-run analysis on a fixed state without touching live GitHub, use the
frozen replay, then grade its board fields:

```bash
python3 scripts/replay_analyze.py --state-cache <state_cache.json> \
  --frozen <index_cache.json> --board-fields output/board_fields.json
python3 eval/grade.py output/board_fields.json
```

Before/after comparison: run the same command on master and on the branch,
twice each, and diff the SUMMARY lines.

## Metrics

- Urgency agreement, RED precision/recall, and the confusion matrix come
  from `correct_urgency`.
- Proposal PRs / Impl PRs exact: set equality against the labels. Impl PRs
  is scored strict (audited ancestry) and lenient (the board's own value on
  the three debatable items).
- Claim-check recall: of the VEPs labelled as having a factual error in
  their comment, how many the grader's deterministic claim checks flag
  (cited PR not in the row's PR fields, "Tracked" vs Status). The format
  checks (length, "Next:" clause, snake_case) only report counts.
- Every exclusion is counted and listed: not in eval, unlabelled, missing
  from input.

## Dev-set baseline (board 2026-11-29, audited 2026-11-30)

| Metric | Baseline |
|---|---|
| Urgency agreement | 50/85 |
| RED precision / recall | 11/34, 11/12 |
| Proposal PRs exact | 80/85 |
| Impl PRs exact | 75/85 lenient, 72/85 strict |
| Claim-check recall | 24/30 |

`tests/test_grade.py` pins these numbers, so an accidental label or grader
edit fails CI.

## Rules

- Labels change only in label PRs, one line of rationale per change in the
  PR description. CI rejects a PR that touches `eval/labels` and anything
  other than the pinned numbers in `tests/test_grade.py`. The PR that first
  adds `eval/labels` is exempt.
- No eval VEP or PR number may appear anywhere the agent reads
  (docs/governance-model.md or Python string literals). CI enforces this
  (`tests/test_no_eval_leak.py`), allowing only the references already on
  master.
- The dev set is the only place to tune. The held-out test set is a second
  snapshot, labelled blind before any new agent code runs on it.
