"""Run every case and write the web page's data and the notebooks.

    python -m toogood.build            # all cases
    python -m toogood.build 03-voices  # only the page data of one case, printed as a check
"""

import difflib
import json
import sys

import nbformat
import pandas as pd
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from .cases import ROOT, folders, load

REPOSITORY = "Codervedu/To-good-to-be-true"
SETUP = f"""# On Google Colab, this fetches the data. On your own machine it does nothing.
import os
import sys

if "google.colab" in sys.modules and not os.path.exists("broken.py"):
    !git clone -q https://github.com/{REPOSITORY}.git /content/puzzles
    %cd /content/puzzles/cases/CASE"""


def table(clue):
    """The clue as plain text cells, with the index as the first column if it says something."""
    if clue.index.name or not pd.api.types.is_integer_dtype(clue.index):
        clue = clue.reset_index()
    cells = clue.map(lambda v: f"{v:%d %b %Y, %H:%M}".replace(", 00:00", "") if isinstance(v, pd.Timestamp) else str(v))
    columns = [str(c).replace("_", " ") for c in clue.columns]
    return {"columns": ["" if c in ("index", "row 0") else c for c in columns], "rows": cells.values.tolist()}


def correction(broken, fixed):
    """The repaired code as [mark, line] pairs, where the mark is '-', '+' or ' '."""
    pairs = []
    old, new = broken.split("\n"), fixed.split("\n")
    for kind, a, b, c, d in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if kind == "equal":
            pairs += [[" ", line] for line in old[a:b]]
        else:
            pairs += [["-", line] for line in old[a:b] if line] + [["+", line] for line in new[c:d]]
    return pairs


def for_page(case):
    keep = ["id", "title", "data", "story", "claim_number", "claim_label", "hint", "answer", "truth_number",
            "truth_label", "fix", "rule", "exercise", "seen", "culprit", "replies", "playable"]
    return {key: case[key] for key in keep} | {
        "lines": case["broken"].split("\n"),
        "clue": table(case["clue"]),
        "correction": correction(case["broken"], case["fixed"]),
    }


def notebook(case):
    colab = f"https://colab.research.google.com/github/{REPOSITORY}/blob/main/cases/{case['id']}/puzzle.ipynb"
    seen = f"\n\n**Seen in real life:** {case['seen']}" if case["seen"] else ""
    cells = [
        new_markdown_cell(f"# {case['title']}\n\n{case['story']}\n\n**The claim: {case['claim_number']}** {case['claim_label']}.\n\n"
                          f"*{case['data']}*\n\n[Open in Google Colab]({colab})"),
        new_code_cell(SETUP.replace("CASE", case["id"])),
        new_markdown_cell("## The model\n\nOne step in here makes the score worthless. Find the line before you scroll on."),
        new_code_cell(case["broken"] + "\nscore"),
        new_markdown_cell(f"## A clue\n\n{case['hint']}"),
        new_code_cell(case["clue_code"] + "\nclue"),
        new_markdown_cell("## The answer\n\nStop here if you are still thinking."),
        new_markdown_cell(f"{case['answer']}\n\n**The honest result: {case['truth_number']}** {case['truth_label']}."),
        new_markdown_cell(f"## The repair\n\n{case['fix']}"),
        new_code_cell(case["fixed"] + "\nscore"),
        new_markdown_cell(f"**Remember:** {case['rule']}{seen}\n\n**Try this next:** {case['exercise']}"),
    ]
    for number, cell in enumerate(cells):
        cell["id"] = f"cell-{number}"  # fixed ids keep the files the same from run to run
    book = new_notebook(cells=cells)
    book.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return book


def write_notebook(case):
    folder = ROOT / "cases" / case["id"]
    book = notebook(case)
    NotebookClient(book, timeout=300, record_timing=False, resources={"metadata": {"path": str(folder)}}).execute()
    book.metadata["language_info"] = {"name": "python"}
    nbformat.write(book, folder / "puzzle.ipynb")


def main():
    if sys.argv[1:]:
        for folder in folders():
            if folder.name in sys.argv[1:]:
                print(json.dumps(for_page(load(folder)), indent=1, ensure_ascii=False))
        return
    cases = []
    for folder in folders():
        case = load(folder)
        write_notebook(case)
        cases.append(for_page(case))
        print(f"{case['id']:12} {case['claim_number']:>6} {case['claim_label']}, really {case['truth_number']} {case['truth_label']}")
    target = ROOT / "docs" / "data" / "cases.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(cases, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
