"""Cross-VEP relations, built in code from the index.

Pure helpers, no network: like services.attribution, the rules stay
unit-testable without the indexer's import cost.

Two VEPs are related when the index links them in one of these ways:
- a GitHub sub-issue link (an issue's parent),
- a tracker body naming the other VEP, or linking one of its proposal PRs,
- an open proposal PR naming another VEP, or linking another VEP's proposal,
- a proposal PR editing another VEP's design directory.

A wrong relation puts a false fact in a public comment, so precision wins
over recall:
- Titles are skipped: a title declares its own VEP, and a different number
  there is a typo, not a relation.
- HTML comments and template placeholders are ignored.
- A bare "#N" or "VEP N" only names a VEP tracker. A bare number can belong
  to another repository listed nearby, so only an explicit enhancements
  reference (URL or enhancements#N) may point at a proposal PR.
- A text naming more than MAX_NAMED_VEPS other VEPs is a list (e.g. a bot
  covering every tracker), not a relation.
- Merged proposals describe past changes - their text may name a VEP only
  to drop it - so only open proposals' text counts. Their file paths still
  do: a design directory stays where it is.
- A proposal editing more than MAX_EDITED_DIRS VEP directories is bulk
  housekeeping, and a directory belongs to the VEP whose number it carries
  only when that VEP's own proposals edit it (a directory named with the
  wrong number proves nothing).

Every evidence line names both VEPs explicitly, so the same line reads
correctly from either side of the relation.
"""

import re
from typing import Any

from services.attribution import _clean_body

MAX_NAMED_VEPS = 5
MAX_EDITED_DIRS = 2
_EXCERPT_CONTEXT = 60

_ENH_URL = re.compile(r"https?://github\.com/kubevirt/enhancements/(?:issues|pull)/(\d+)")
_REFERENCE = re.compile(
    r"(?<![\w/])(?:kubevirt/)?enhancements#(?P<explicit>\d+)"
    r"|(?<![\w/&#])#(?P<bare>\d+)\b"
    r"|\bVEP[- #:]*0*(?P<vep>\d+)(?!\d|\.\d)",  # "VEP 25.1" is a sub-VEP, "VEP 25." is not
    re.IGNORECASE,
)
_VEP_DIR = re.compile(r"^(veps/(?:[^/]+/)?0*(\d+)[-_][^/]*)/")


def _flatten(text: str) -> str:
    """Comment-free single-line text, enhancements URLs as enhancements#N.

    Issues and PRs share one number space per repository, so the short form
    keeps the URL's meaning.
    """
    text = _ENH_URL.sub(r"enhancements#\1", _clean_body(text))
    return re.sub(r"\s+", " ", text).strip()


def _excerpt(text: str, start: int, end: int) -> str:
    """The reference with some surrounding text, quote-safe."""
    left = max(0, start - _EXCERPT_CONTEXT)
    right = min(len(text), end + _EXCERPT_CONTEXT)
    snippet = text[left:right].replace('"', "'")
    return ("..." if left else "") + snippet + ("..." if right < len(text) else "")


def _named_veps(
    text: str,
    self_id: int,
    trackers: set[int],
    proposal_owners: dict[int, int],
) -> dict[int, tuple[int | None, str]]:
    """VEPs a text names, as VEP -> (linked proposal PR or None, excerpt).

    The first reference to each VEP wins. A text naming more than
    MAX_NAMED_VEPS other VEPs is a list, not a relation, and names none.
    """
    flat = _flatten(text)
    named: dict[int, tuple[int | None, str]] = {}
    for match in _REFERENCE.finditer(flat):
        explicit = match.group("explicit")
        number = int(explicit or match.group("bare") or match.group("vep"))
        if number in trackers:
            vep, via_pr = number, None
        elif explicit and number in proposal_owners:
            vep, via_pr = proposal_owners[number], number
        else:
            continue
        if vep != self_id and vep not in named:
            named[vep] = (via_pr, _excerpt(flat, match.start(), match.end()))
    return named if len(named) <= MAX_NAMED_VEPS else {}


def _vep_dirs(file_paths: list[str] | None) -> dict[str, int]:
    """VEP design directories a PR touches, as directory -> its number."""
    dirs: dict[str, int] = {}
    for path in file_paths or []:
        match = _VEP_DIR.match(path)
        if match:
            dirs[match.group(1)] = int(match.group(2))
    return dirs


def build_relations(
    trackers: dict[int, dict[str, Any]],
    proposal_prs: list[dict[str, Any]],
    proposal_owners: dict[int, int],
) -> dict[int, dict[int, list[str]]]:
    """Relate VEPs to each other from the index.

    Args:
        trackers: every VEP tracker issue, id -> {"body", "parent"} where
            parent is the GitHub sub-issue parent's number or None.
        proposal_prs: enhancements PR summaries (number, body, state,
            merged, file_paths).
        proposal_owners: proposal PR number -> owning tracker id.

    Returns:
        tracker id -> related tracker id -> evidence lines, symmetric.
    """
    known = set(trackers)
    relations: dict[int, dict[int, list[str]]] = {}

    def link(a: int, b: int, evidence: str) -> None:
        if a == b or a not in known or b not in known:
            return
        for x, y in ((a, b), (b, a)):
            lines = relations.setdefault(x, {}).setdefault(y, [])
            if evidence not in lines:
                lines.append(evidence)

    for tracker_id, tracker in trackers.items():
        parent = tracker.get("parent")
        if parent is not None:
            link(tracker_id, parent,
                 f"GitHub sub-issue link: VEP {tracker_id} is a sub-issue of VEP {parent}")
        named = _named_veps(tracker.get("body") or "", tracker_id, known, proposal_owners)
        for vep, (via_pr, excerpt) in named.items():
            if via_pr is None:
                link(tracker_id, vep, f'tracker #{tracker_id} names VEP {vep}: "{excerpt}"')
            else:
                link(tracker_id, vep, f"tracker #{tracker_id} links enh#{via_pr}, a proposal of VEP {vep}")

    owned_prs = [pr for pr in proposal_prs if pr.get("number") in proposal_owners]
    for pr in owned_prs:
        if (pr.get("state") or "").lower() != "open":
            continue
        number, owner = pr["number"], proposal_owners[pr["number"]]
        for vep, (via_pr, excerpt) in _named_veps(pr.get("body") or "", owner, known, proposal_owners).items():
            if via_pr is None:
                link(owner, vep, f'enh#{number} (a proposal of VEP {owner}) names VEP {vep}: "{excerpt}"')
            else:
                link(owner, vep, f"enh#{number} (a proposal of VEP {owner}) links enh#{via_pr}, "
                                 f"a proposal of VEP {vep}")

    homes: dict[str, int] = {}
    for pr in owned_prs:
        owner = proposal_owners[pr["number"]]
        for directory, dir_number in _vep_dirs(pr.get("file_paths")).items():
            if dir_number == owner:
                homes[directory] = owner

    for pr in owned_prs:
        if (pr.get("state") or "").lower() == "closed" and not pr.get("merged"):
            continue
        dirs = _vep_dirs(pr.get("file_paths"))
        if len(dirs) > MAX_EDITED_DIRS:
            continue
        number, owner = pr["number"], proposal_owners[pr["number"]]
        for directory in dirs:
            home = homes.get(directory)
            if home is not None and home != owner:
                link(owner, home, f"enh#{number} (a proposal of VEP {owner}) edits {directory}/, "
                                  f"the directory of VEP {home}")

    return relations
