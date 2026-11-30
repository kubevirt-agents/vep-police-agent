"""No eval VEP or PR number may appear where the agent can read it.

docs/governance-model.md is pasted verbatim into the analysis prompt and the
prompt text lives in Python string literals, so naming an eval item there would
leak (part of) its label into the run being graded. Comments never reach a
prompt, so only string literals are scanned in code.
"""

import json
import re
import tokenize
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PROMPT_DOCS = [ROOT / "docs" / "governance-model.md"]
CODE_PATHS = [ROOT / "nodes", ROOT / "services", ROOT / "config", ROOT / "main.py", ROOT / "state.py"]

_REFERENCE = re.compile(
    r"\bvep[\s-]*#?0*(\d+)"  # VEP 25, VEP-25, vep-0025
    r"|#(\d+)"  # #25, kubevirt#19294
    r"|enhancements/(?:issues|pull)/(\d+)"
    r"|kubevirt/kubevirt/(?:issues|pull)/(\d+)",
    re.IGNORECASE,
)

# master (b2fd194) already references eval numbers in strings the agent can
# read (example rows in the sheets prompt and the search_issues tool docs) and
# in strings it cannot (docstring, log, and argparse examples). They are the
# baseline so the check fails only on NEW references. Shrink it as they are
# fixed and drop the subtraction once it is empty.
KNOWN_MASTER_LEAKS = Counter({
    ("nodes/fetch_veps.py", "VEP 176"): 1,
    ("nodes/fetch_veps.py", "vep-0176"): 1,
    ("nodes/fetch_veps.py", "vep-0491"): 2,
    ("nodes/fetch_veps.py", "VEP 491"): 1,
    ("nodes/update_sheets.py", "#456"): 1,
    ("services/attribution.py", "VEP 25"): 1,
    ("services/attribution.py", "#399"): 2,
    ("services/mcp_factory.py", "VEP 160"): 3,
    ("main.py", "vep-0465"): 1,
})


def _eval_numbers() -> set[int]:
    numbers = set()
    for path in (ROOT / "eval" / "labels").glob("*.jsonl"):
        for line in path.read_text().splitlines():
            rec = json.loads(line) if line.strip() else {}
            if rec.get("in_eval"):
                numbers.add(rec["vep"])
                numbers.update(rec["proposal_prs"], rec["impl_prs"], *rec["impl_prs_alt"])
    return numbers


def _string_literals(path: Path):
    string_types = {tokenize.STRING, getattr(tokenize, "FSTRING_MIDDLE", tokenize.STRING)}
    with path.open("rb") as f:
        for tok in tokenize.tokenize(f.readline):
            if tok.type in string_types:
                yield tok.start[0], tok.string


def _agent_readable_texts():
    for doc in PROMPT_DOCS:
        for lineno, line in enumerate(doc.read_text().splitlines(), start=1):
            yield doc, lineno, line
    for root in CODE_PATHS:
        for path in [root] if root.is_file() else sorted(root.rglob("*.py")):
            for lineno, text in _string_literals(path):
                yield path, lineno, text


@pytest.mark.parametrize(
    "text, number",
    [
        ("VEP 25", 25),
        ("vep-0025", 25),
        ("kubevirt#19294", 19294),
        ("https://github.com/kubevirt/enhancements/pull/420", 420),
        ("https://github.com/kubevirt/kubevirt/pull/17878", 17878),
        ("https://github.com/kubevirt/kubevirt/issues/465", 465),
    ],
)
def test_reference_pattern(text, number):
    match = _REFERENCE.search(text)
    assert match, text
    assert int(next(g for g in match.groups() if g)) == number


def test_no_eval_number_where_the_agent_reads():
    numbers = _eval_numbers()
    assert numbers, "no eval labels found"
    leaks = Counter()
    for path, lineno, text in _agent_readable_texts():
        for match in _REFERENCE.finditer(text):
            if int(next(g for g in match.groups() if g)) in numbers:
                leaks[(str(path.relative_to(ROOT)), match.group(0))] += 1
    new = leaks - KNOWN_MASTER_LEAKS
    assert not new, (
        "eval VEP/PR numbers newly referenced where the agent reads them "
        "(baseline in KNOWN_MASTER_LEAKS is master b2fd194):\n"
        + "\n".join(f"{where}: {what} x{count}" for (where, what), count in sorted(new.items()))
    )
    stale = KNOWN_MASTER_LEAKS - leaks
    assert not stale, (
        "baseline entries that no longer occur - shrink KNOWN_MASTER_LEAKS, "
        "a stale entry would let a re-introduced leak pass:\n"
        + "\n".join(f"{where}: {what} x{count}" for (where, what), count in sorted(stale.items()))
    )
