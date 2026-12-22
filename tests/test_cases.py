import ast
import json

import nbformat
import pytest

from toogood.build import for_page
from toogood.cases import ROOT, folders, load

PUBLISHED = json.loads((ROOT / "docs" / "data" / "cases.json").read_text())


@pytest.fixture(scope="module", params=folders(), ids=lambda folder: folder.name)
def case(request):
    return load(request.param)


def test_page_shows_what_the_code_gives(case):
    published = next(entry for entry in PUBLISHED if entry["id"] == case["id"])
    assert published == json.loads(json.dumps(for_page(case))), "Run python -m toogood.build"


def test_claim_looks_impressive(case):
    assert case["scores"][0] > 0.8


def test_culprits_are_playable_and_have_no_excuse(case):
    assert case["culprit"]
    assert set(case["culprit"]) <= set(case["playable"])
    assert not set(case["culprit"]) & set(case["replies"])


def test_notebook_holds_the_same_code(case):
    book = nbformat.read(ROOT / "cases" / case["id"] / "puzzle.ipynb", as_version=4)
    cells = [cell for cell in book.cells if cell.cell_type == "code"]
    assert any(cell.source.startswith(case["broken"]) for cell in cells)
    assert any(cell.source.startswith(case["fixed"]) for cell in cells)
    assert all(output.output_type != "error" for cell in cells for output in cell.outputs)
    shown = next(cell for cell in cells if cell.source.startswith(case["broken"])).outputs[-1]["data"]["text/plain"]
    number = ast.literal_eval(shown.removeprefix("np.float64(").removesuffix(")"))
    assert number == pytest.approx(case["scores"][0], abs=1e-4)
