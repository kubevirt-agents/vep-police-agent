#!/usr/bin/env python3
"""Grade the agent's board fields (or an attribution dump) against eval labels.

Usage:
    python3 eval/grade.py <board-fields.json> [--labels LABELS.jsonl] [--json OUT.json]

Input is either a list of board rows
    {"vep", "urgency", "comment", "proposal_prs", "impl_prs", "status"}
(output/board_fields.json, eval/fixtures/*.json; PR fields as the board text
"url, url" / "-" or as lists of numbers), or a `main.py --attribution-dump`
file {"veps": [{"vep", "proposal_prs", "impl_prs"}]}, which grades the PR
fields only. Only labelled in-eval VEPs present in the input are graded, and
every exclusion is counted. Stdlib only.
"""

import argparse
import json
import re
import sys
from pathlib import Path

DEFAULT_LABELS = Path(__file__).resolve().parent / "labels" / "dev-20261129.jsonl"
LEVELS = ("RED", "YELLOW", "GREEN")

_PR_NUMBER = re.compile(r"(\d+)\s*(?:,|$)")
_HANDLE = re.compile(r"(?<![\w/@])@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?")
_NEXT_CONTRACT = re.compile(
    r"\bNext:\s*(?i:author|reviewer|approver|owner|release teams?)\s+to\s+\w"
)
_CITED_PR = re.compile(r"#(\d+)|/pull/(\d+)")
_TRACKED = re.compile(r"\bTracked\b")
_SNAKE_CASE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
MAX_COMMENT_CHARS = 280

# Comment checks: name -> (description, factual claim check?). Only factual
# checks count toward recall against the labelled factual errors. The format
# checks flag the current free-text comments almost wholesale.
CHECKS = {
    "cited_pr_not_in_fields": ("cites a #N that is not in its PR fields", True),
    "tracked_status_mismatch": ('mentions "Tracked" but Status is not Tracked', True),
    "snake_case_leak": ("leaks a snake_case identifier", False),
    "too_long": (f"longer than {MAX_COMMENT_CHARS} chars", False),
    "missing_next": ('has no "Next:" clause', False),
}


def pr_numbers(value) -> set[int]:
    """PR numbers from board text ("url, url", "-", "") or a list of numbers/URLs."""
    if not value:
        return set()
    if isinstance(value, list):
        return {n for item in value for n in pr_numbers(str(item))}
    return {int(n) for n in _PR_NUMBER.findall(str(value))}


def next_actor_forms(comment: str) -> dict[str, bool]:
    """How a comment names who acts next: an @handle, or the "Next: <role> to <action>" contract."""
    return {"handle": bool(_HANDLE.search(comment)), "next_contract": bool(_NEXT_CONTRACT.search(comment))}


def comment_flags(row: dict) -> set[str]:
    """Names of the CHECKS that the row's comment fails."""
    comment = row.get("comment") or ""
    fields = pr_numbers(row.get("proposal_prs")) | pr_numbers(row.get("impl_prs"))
    cited = {int(a or b) for a, b in _CITED_PR.findall(comment)} - {int(row["vep"])}
    flags = set()
    if cited - fields:
        flags.add("cited_pr_not_in_fields")
    if _TRACKED.search(comment) and row.get("status") != "Tracked":
        flags.add("tracked_status_mismatch")
    if _SNAKE_CASE.search(comment):
        flags.add("snake_case_leak")
    if len(comment) > MAX_COMMENT_CHARS:
        flags.add("too_long")
    if "Next:" not in comment:
        flags.add("missing_next")
    return flags


def load_labels(path: Path) -> dict[int, dict]:
    labels = {}
    for line in path.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            labels[rec["vep"]] = rec
    return labels


def _ratio(hits: int, total: int) -> dict:
    return {"hits": hits, "total": total}


def grade(data, labels: dict[int, dict]) -> dict:
    """Score board rows or an attribution dump against labels."""
    pr_only = isinstance(data, dict)
    rows = data["veps"] if pr_only else data
    by_vep = {int(row["vep"]): row for row in rows}

    graded = {v: row for v, row in by_vep.items() if v in labels and labels[v]["in_eval"]}
    exclusions = {
        "not_in_eval": sorted(v for v in by_vep if v in labels and not labels[v]["in_eval"]),
        "unlabelled": sorted(v for v in by_vep if v not in labels),
        "missing_from_input": sorted(v for v, lab in labels.items() if lab["in_eval"] and v not in by_vep),
    }

    items = {}
    for vep, row in sorted(graded.items()):
        lab = labels[vep]
        proposal = pr_numbers(row.get("proposal_prs"))
        impl = pr_numbers(row.get("impl_prs"))
        strict = impl == set(lab["impl_prs"])
        item = {
            "proposal_ok": proposal == set(lab["proposal_prs"]),
            "impl_strict_ok": strict,
            "impl_lenient_ok": strict or any(impl == set(alt) for alt in lab["impl_prs_alt"]),
        }
        if not pr_only:
            item.update({
                "urgency": (row.get("urgency") or "").strip().upper(),
                "correct_urgency": lab["correct_urgency"],
                **next_actor_forms(row.get("comment") or ""),
                "flags": sorted(comment_flags(row)),
                "comment_factual_error": lab["comment_factual_error"],
                "status_changed": row.get("status") != lab["status"],
            })
        items[vep] = item

    n = len(items)
    result = {
        "input": "attribution_dump" if pr_only else "board_fields",
        "graded": n,
        "exclusions": exclusions,
        "proposal_prs": _ratio(sum(i["proposal_ok"] for i in items.values()), n),
        "impl_prs_lenient": _ratio(sum(i["impl_lenient_ok"] for i in items.values()), n),
        "impl_prs_strict": _ratio(sum(i["impl_strict_ok"] for i in items.values()), n),
        "items": items,
    }
    if pr_only:
        return result

    confusion = {}
    for i in items.values():
        row = confusion.setdefault(i["urgency"] or "(empty)", dict.fromkeys(LEVELS, 0))
        row[i["correct_urgency"]] += 1

    def cell(got, want):
        return confusion.get(got, {}).get(want, 0)

    def predicted(level):
        return sum(confusion.get(level, {}).values())

    errors = {v for v, i in items.items() if i["comment_factual_error"]}
    checks = {}
    for name, (_, factual) in CHECKS.items():
        flagged = {v for v, i in items.items() if name in i["flags"]}
        checks[name] = {"flagged": len(flagged), "labelled_errors": len(flagged & errors), "factual": factual}
    factual_flagged = {
        v for v, i in items.items() if any(CHECKS[f][1] for f in i["flags"])
    }
    result.update({
        "urgency_agreement": _ratio(sum(i["urgency"] == i["correct_urgency"] for i in items.values()), n),
        "confusion": confusion,
        "red_precision": _ratio(cell("RED", "RED"), predicted("RED")),
        "red_recall": _ratio(cell("RED", "RED"), sum(cell(g, "RED") for g in confusion)),
        "green_precision": _ratio(cell("GREEN", "GREEN"), predicted("GREEN")),
        "yellow_precision": _ratio(cell("YELLOW", "YELLOW"), predicted("YELLOW")),
        "next_actor": {
            "either": sum(i["handle"] or i["next_contract"] for i in items.values()),
            "handle": sum(i["handle"] for i in items.values()),
            "next_contract": sum(i["next_contract"] for i in items.values()),
            "total": n,
        },
        "comment_checks": checks,
        "factual_check_recall": _ratio(len(factual_flagged & errors), len(errors)),
        "factual_check_precision": _ratio(len(factual_flagged & errors), len(factual_flagged)),
        "status_changed": sorted(v for v, i in items.items() if i["status_changed"]),
    })
    return result


def _fmt(r: dict) -> str:
    pct = f" ({100 * r['hits'] / r['total']:.0f}%)" if r["total"] else ""
    return f"{r['hits']}/{r['total']}{pct}"


def _misses(result: dict, key: str) -> str:
    misses = [str(v) for v, i in result["items"].items() if not i[key]]
    return " ".join(misses) or "-"


def report(result: dict, labels_path: Path) -> str:
    ex = result["exclusions"]
    lines = [(
        f"Graded {result['graded']} item(s) from {result['input']} against {labels_path.name}. "
        f"Excluded: {len(ex['not_in_eval'])} not in eval, {len(ex['unlabelled'])} unlabelled, "
        f"{len(ex['missing_from_input'])} missing from input."
    )]
    if ex["missing_from_input"]:
        lines.append(f"  missing from input: {' '.join(map(str, ex['missing_from_input']))}")
    if ex["unlabelled"]:
        lines.append(f"  unlabelled: {' '.join(map(str, ex['unlabelled']))}")
    if result["input"] == "board_fields":
        lines.append(f"Urgency agreement      {_fmt(result['urgency_agreement'])}")
        lines.append("Confusion (rows = agent, cols = label):")
        lines.append(f"  {'':10}" + "".join(f"{lvl:>8}" for lvl in LEVELS) + f"{'total':>8}")
        confusion = result["confusion"]
        order = [lvl for lvl in LEVELS if lvl in confusion] + sorted(set(confusion) - set(LEVELS))
        for got in order:
            row = confusion[got]
            lines.append(f"  {got:10}" + "".join(f"{row[lvl]:>8}" for lvl in LEVELS) + f"{sum(row.values()):>8}")
        totals = [sum(row[lvl] for row in confusion.values()) for lvl in LEVELS]
        lines.append(f"  {'total':10}" + "".join(f"{t:>8}" for t in totals) + f"{sum(totals):>8}")
        lines.append(f"RED precision          {_fmt(result['red_precision'])}")
        lines.append(f"RED recall             {_fmt(result['red_recall'])}")
        lines.append(f"GREEN precision        {_fmt(result['green_precision'])}")
        lines.append(f"YELLOW precision       {_fmt(result['yellow_precision'])}")
        lines.append(f"  urgency misses: {_misses_urgency(result)}")
    lines.append(f"Proposal PRs exact     {_fmt(result['proposal_prs'])}   misses: {_misses(result, 'proposal_ok')}")
    lines.append(f"Impl PRs exact         {_fmt(result['impl_prs_lenient'])} lenient, "
                 f"{_fmt(result['impl_prs_strict'])} strict   strict misses: {_misses(result, 'impl_strict_ok')}")
    if result["input"] == "board_fields":
        na = result["next_actor"]
        lines.append(f"Next actor named       {_fmt(_ratio(na['either'], na['total']))}: "
                     f"@handle {na['handle']}, \"Next: <role> to <action>\" {na['next_contract']}")
        lines.append("Comment checks (items flagged / of them labelled factual error):")
        for name, (desc, factual) in CHECKS.items():
            c = result["comment_checks"][name]
            kind = "claim" if factual else "format"
            lines.append(f"  {kind:6} {desc:44} {c['flagged']:>4} / {c['labelled_errors']}")
        lines.append(f"Claim-check recall vs labelled factual errors {_fmt(result['factual_check_recall'])}, "
                     f"precision {_fmt(result['factual_check_precision'])}")
        if result["status_changed"]:
            lines.append(f"Status differs from the label (possibly stale label, still graded): "
                         f"{' '.join(map(str, result['status_changed']))}")
    lines.append(summary_line(result))
    return "\n".join(lines)


def _misses_urgency(result: dict) -> str:
    misses = [f"{v}:{i['urgency'] or '-'}>{i['correct_urgency']}"
              for v, i in result["items"].items() if i["urgency"] != i["correct_urgency"]]
    return " ".join(misses) or "-"


def summary_line(result: dict) -> str:
    def ht(key):
        return f"{result[key]['hits']}/{result[key]['total']}"

    parts = [f"graded={result['graded']}"]
    if result["input"] == "board_fields":
        parts += [f"urgency={ht('urgency_agreement')}", f"red_precision={ht('red_precision')}",
                  f"red_recall={ht('red_recall')}"]
    parts += [f"proposal={ht('proposal_prs')}", f"impl={ht('impl_prs_lenient')}",
              f"impl_strict={ht('impl_prs_strict')}"]
    if result["input"] == "board_fields":
        parts += [f"next_actor={result['next_actor']['either']}/{result['next_actor']['total']}",
                  f"claim_recall={ht('factual_check_recall')}"]
    ex = result["exclusions"]
    parts += [f"not_in_eval={len(ex['not_in_eval'])}", f"unlabelled={len(ex['unlabelled'])}",
              f"missing={len(ex['missing_from_input'])}"]
    return "SUMMARY " + " ".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Grade board fields or an attribution dump against eval labels")
    parser.add_argument("input", type=Path, help="board_fields.json, a board fixture, or attribution_dump.json")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS, help=f"labels JSONL (default: {DEFAULT_LABELS.name})")
    parser.add_argument("--json", type=Path, help="also write the full result (incl. per-item detail) here")
    args = parser.parse_args(argv)

    result = grade(json.loads(args.input.read_text()), load_labels(args.labels))
    print(report(result, args.labels))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
