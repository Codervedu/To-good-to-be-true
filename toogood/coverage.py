"""Run the checker on the ten puzzles, and on their repaired versions.

    python -m toogood.coverage
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .cases import CASES, run
from .check import FAULT, WARNING, check


def labelled(X, y):
    frame = pd.DataFrame(np.asarray(X), columns=[str(c) for c in getattr(X, "columns", range(np.shape(X)[1]))])
    return frame.assign(answer=np.asarray(y))


def split_of(case, version):
    """The training rows, test rows and column names that a user of the checker would pass in."""
    v = run(CASES / case / f"{version}.py")
    fixed = version == "fixed"
    if case == "01-hotel":
        return labelled(v["X_train"], v["y_train"]), labelled(v["X_test"], v["y_test"]), {}
    if case == "02-smog":
        columns = ["station", "date", *v["features"], "smog"]
        return v["train"][columns], v["test"][columns], {"target": "smog", "time": "date"}
    if case == "03-voices":
        train, test = next(v["folds"].split(v["X"], v["y"], *([v["voices"].person] if fixed else [])))
        return v["voices"].iloc[train], v["voices"].iloc[test], {"target": "parkinsons", "group": "person"}
    if case == "04-air":
        train, test = v["train"].reset_index(), v["test"].reset_index()
        return train, test, {"target": "next_hour", "time": "hour"}
    if case == "05-patients":
        columns = [*v["features"], "severe"]
        return v["train"][columns], v["test"][columns], {"target": "severe"}
    if case == "06-euro":
        return v["train"].reset_index(), v["test"].reset_index(), {"target": "today", "time": "date"}
    if case == "07-genes":
        X = v["genes"] if fixed else v["best_genes"]
        train, test = next(StratifiedKFold(10).split(X, v["sick"]))
        return labelled(X[train], v["sick"][train]), labelled(X[test], v["sick"][test]), {}
    if case == "08-parcels":
        return v["train"], v["test"], {"target": "late"}
    if case == "09-seed":
        train, test = (labelled(v[f"X_{part}"], v[f"y_{part}"]) for part in ("train", "test"))
        return train, test, {}
    if case == "10-scanners":
        X, y = v["X"].reshape(-1, 64), v["y"]
        if not fixed:
            return labelled(v["X_train"], v["y_train"]), labelled(v["X_test"], v["y_test"]), {}
        train, test = next(v["folds"].split(X, y, v["image_number"]))
        return labelled(X[train], y[train]), labelled(X[test], y[test]), {}
    raise KeyError(case)


def complaints(case, version):
    train, test, options = split_of(case, version)
    findings = check(train, test, **{"target": "answer", **options})
    return [finding for finding in findings if finding.level in (FAULT, WARNING)]


if __name__ == "__main__":
    for path in sorted(CASES.glob("*/case.toml")):
        for version in ("broken", "fixed"):
            found = complaints(path.parent.name, version)
            print(f"{path.parent.name:12} {version:7}", "; ".join(f"{f.level}: {f.check}" for f in found) or "nothing found")
            for f in found:
                print("    ", f.message)
