import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from toogood import check
from toogood.cases import ROOT
from toogood.coverage import complaints

rng = np.random.default_rng(1)


def clean(rows=400):
    """A table with a weak but honest signal."""
    x = rng.normal(size=(rows, 3))
    frame = pd.DataFrame(x, columns=["a", "b", "c"])
    frame["answer"] = (x[:, 0] + rng.normal(size=rows) > 0).astype(int)
    return frame


def levels(train, test, target="answer", **options):
    return {finding.check: finding.level for finding in check(train, test, target, **options)}


def test_clean_data_raises_nothing():
    assert set(levels(clean(), clean()).values()) <= {"fine", "skipped"}


def test_copies():
    train, test = clean(), clean()
    assert levels(train, pd.concat([test, train.head(50)]))["Copied rows"] == "fault"


def test_shared_groups():
    train, test = clean().assign(person=range(400)), clean().assign(person=range(400, 800))
    assert levels(train, test, group="person")["Shared groups"] == "fine"
    assert levels(train, test.assign(person=5), group="person")["Shared groups"] == "fault"


def test_time_order():
    days = pd.date_range("2025-01-01", periods=800).astype(str)
    train, test = clean().assign(day=days[:400]), clean().assign(day=days[400:])
    assert levels(train, test, time="day")["Time order"] == "fine"
    assert levels(test, train, time="day")["Time order"] == "fault"


@pytest.mark.parametrize("giveaway", [
    lambda y: y * 3 + 1,
    lambda y: np.where(y == 1, "refunded", "paid"),
    lambda y: np.where(y == 1, np.nan, 5.0),
    lambda y: np.where(y == 1, "2025-01-01", "2025-06-01"),
])
def test_giveaway_columns(giveaway):
    train, test = (frame.assign(extra=giveaway(frame.answer.values)) for frame in (clean(), clean()))
    assert levels(train, test)["Giveaway columns"] == "fault"


def test_hidden_sum():
    def table():
        x = pd.DataFrame(rng.normal(size=(300, 2)), columns=["now", "before"])
        x["answer"] = rng.normal(size=300)
        x["smoothed"] = x.mean(axis=1)
        return x
    assert levels(table(), table())["Hidden sum"] == "fault"
    assert levels(table().drop(columns="smoothed"), table().drop(columns="smoothed"))["Hidden sum"] == "fine"


def test_lopsided_answer():
    train, test = (frame.assign(answer=np.arange(400) % 50 == 0) for frame in (clean(), clean()))
    assert levels(train, test)["Lopsided answer"] == "warning"


def test_slow_series_repeats_itself():
    walk = pd.DataFrame({"day": pd.date_range("2024-01-01", periods=800), "answer": rng.normal(size=800).cumsum()})
    walk["yesterday"] = walk.answer.shift(1)
    found = levels(walk[:500], walk[500:], time="day")
    assert found["Repeats itself"] == "warning"
    assert found["Giveaway columns"] == "fine"  # yesterday's value is a fair column


def test_unknown_column_is_named():
    with pytest.raises(ValueError, match="'price'"):
        check(clean(), clean(), "price")


@pytest.mark.parametrize("case, expected", {
    "01-hotel": "Giveaway columns", "02-smog": "Lopsided answer", "03-voices": "Shared groups",
    "04-air": "Hidden sum", "05-patients": "Copied rows", "06-euro": "Repeats itself",
    "07-genes": None, "08-parcels": "Giveaway columns", "09-seed": None, "10-scanners": "Giveaway columns",
}.items())
def test_which_puzzles_the_checker_solves(case, expected):
    found = [finding.check for finding in complaints(case, "broken")]
    assert expected in found if expected else not found


def test_command_line(tmp_path):
    train, test = clean(), clean()
    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)

    def run(*arguments):
        return subprocess.run([sys.executable, "-m", "toogood", *arguments], cwd=ROOT, capture_output=True, text=True)
    files = [str(tmp_path / "train.csv"), str(tmp_path / "test.csv")]
    assert run(*files, "--target", "answer").returncode == 0
    assert run(files[0], files[0], "--target", "answer").returncode == 1
    wrong = run(*files, "--target", "nothing")
    assert wrong.returncode == 2 and "'nothing'" in wrong.stderr
