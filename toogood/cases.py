"""Load a case folder, run its scripts and fill in its numbers."""

import tomllib
from contextlib import chdir
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "cases"
TEXTS = ["title", "data", "story", "claim_number", "claim_label", "hint", "answer", "truth_number", "truth_label", "fix", "rule", "exercise"]


def folders():
    return sorted(path.parent for path in CASES.glob("*/case.toml"))


def run(path, before=None):
    """Run a script inside its own folder and return its variables."""
    variables = dict(before or {}, __name__="case")
    with chdir(path.parent):
        exec(compile(path.read_text(), str(path), "exec"), variables)
    return variables


def is_puzzle_line(line):
    """Blank lines, imports and lone brackets cannot be accused."""
    text = line.strip()
    return bool(text) and not text.startswith(("import ", "from ")) and any(c.isalnum() for c in text)


def matching(lines, snippet):
    """The one line that starts with this text or, failing that, contains it."""
    playable = [n for n, line in enumerate(lines) if is_puzzle_line(line)]
    found = [n for n in playable if lines[n].strip().startswith(snippet)]
    found = found or [n for n in playable if snippet in lines[n]]
    if len(found) != 1:
        raise ValueError(f"{snippet!r} should match exactly one line, but it matches {len(found)}")
    return found[0]


def load(folder):
    """Everything the page and the notebook need to know about one case."""
    spec = tomllib.loads((folder / "case.toml").read_text())
    broken = run(folder / "broken.py")
    fixed = run(folder / "fixed.py")
    clue = run(folder / "clue.py", before=broken)["clue"]
    tools = {"broken": broken, "fixed": fixed, "np": np, "r2_score": r2_score}
    numbers = {name: eval(formula, tools) for name, formula in spec.get("numbers", {}).items()}

    case = {key: spec[key].format(broken=broken, fixed=fixed, **numbers) for key in TEXTS}
    code = (folder / "broken.py").read_text().rstrip()
    lines = code.split("\n")
    case |= {
        "id": folder.name,
        "broken": code,
        "fixed": (folder / "fixed.py").read_text().rstrip(),
        "clue_code": (folder / "clue.py").read_text().rstrip(),
        "clue": clue,
        "seen": spec.get("seen", ""),
        "culprit": sorted(matching(lines, snippet) for snippet in spec["culprit"]),
        "replies": {matching(lines, reply["line"]): reply["say"] for reply in spec["replies"]},
        "playable": [n for n, line in enumerate(lines) if is_puzzle_line(line)],
        "scores": (float(broken["score"]), float(fixed["score"])),
    }
    return case
