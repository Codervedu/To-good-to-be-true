"""Check a train/test split for faults that make a model look better than it is.

    python -m toogood train.csv test.csv --target cancelled --group guest_id --time arrival
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

FAULT, WARNING, FINE, SKIPPED = "fault", "warning", "fine", "skipped"
MIN_ROWS = 10  # fewer test rows than this in a class say too little about a column


@dataclass
class Finding:
    check: str
    level: str
    message: str


def check(train, test, target, group=None, time=None):
    """Return one Finding per check. `train` and `test` are data frames with the same columns."""
    for column in filter(None, [target, group, time]):
        for name, frame in (("training", train), ("test", test)):
            if column not in frame:
                raise ValueError(f"The {name} data has no column called {column!r}")
    train, test = (frame.dropna(subset=[target]).reset_index(drop=True) for frame in (train, test))
    if train.empty or test.empty:
        raise ValueError("Both files need at least one row with an answer")
    naive = previous_value_score(train, test, target, group, time)
    return [
        copies(train, test, target),
        shared_groups(train, test, group),
        time_order(train, test, time),
        giveaway_columns(train, test, target, group, time, naive),
        hidden_sum(train, test, target, group, time, naive),
        lopsided_answer(train, test, target),
        repeats_itself(naive),
    ]


def copies(train, test, target):
    """Is a test row also in the training data?"""
    name = "Copied rows"
    features = [column for column in train.columns.intersection(test.columns) if column != target]
    if not features:
        return Finding(name, SKIPPED, "There are no columns besides the answer.")
    seen = set(pd.util.hash_pandas_object(train[features].astype(str), index=False))
    share = pd.util.hash_pandas_object(test[features].astype(str), index=False).isin(seen).mean()
    message = f"{share:.1%} of test rows also appear in training, with identical features."
    if share == 0:
        return Finding(name, FINE, "No test row is a copy of a training row.")
    if share < 0.01:
        return Finding(name, WARNING, message)
    return Finding(name, FAULT, message + " Remove them, unless different things can look exactly the same.")


def shared_groups(train, test, group):
    """Does the same patient, customer or machine sit on both sides?"""
    name = "Shared groups"
    if group is None:
        return Finding(name, SKIPPED, "Name a --group column if rows belong to people, machines or places.")
    share = test[group].isin(set(train[group].dropna())).mean()
    if share == 0:
        return Finding(name, FINE, f"No {group} is in both training and test.")
    return Finding(name, FAULT, f"{share:.1%} of test rows belong to a {group} that is also in training. Split by {group}.")


def time_order(train, test, time):
    """Does training reach past the start of the test period?"""
    name = "Time order"
    if time is None:
        return Finding(name, SKIPPED, "Name a --time column if the rows have dates.")
    past, future = pd.to_datetime(train[time]), pd.to_datetime(test[time])
    share = (past >= future.min()).mean()
    if share == 0:
        return Finding(name, FINE, "All training rows come before the first test row.")
    return Finding(name, FAULT, f"{share:.1%} of training rows are as late as the test period, or later. Train on the past only.")


def giveaway_columns(train, test, target, group=None, time=None, naive=None):
    """Can one column on its own nearly predict the answer?"""
    name = "Giveaway columns"
    strong, tested = [], 0
    for column in train.columns.intersection(test.columns):
        if column in (target, group, time):
            continue
        strength = single_column_strength(train, test, column, target)
        tested += strength is not None
        # In a slow series every recent value scores high. Only flag columns that beat repeating the last one.
        if strength is not None and strength >= max(0.9, naive or 0):
            strong.append((strength, column))
    if not tested:
        return Finding(name, SKIPPED, f"This needs columns to test, and at least {MIN_ROWS} test rows per answer.")
    if not strong:
        return Finding(name, FINE, "No single column comes close to predicting the answer.")
    strong.sort(reverse=True, key=lambda item: item[0])
    listed = ", ".join(f"{column} ({strength:.2f})" for strength, column in strong[:3])
    level = FAULT if strong[0][0] >= 0.98 else WARNING
    return Finding(name, level, f"One column alone nearly predicts the answer: {listed}, where 1.00 is perfect. "
                                "Check that you would know it in time.")


def single_column_strength(train, test, column, target):
    """Score of a small tree that sees one column: AUC for classes, R² for numbers."""
    if is_number_target(train[target]):
        if len(test) < MIN_ROWS or test[target].nunique() < 2:
            return None
        x_train, x_test = as_numbers(train[column], test[column])
        tree = DecisionTreeRegressor(max_leaf_nodes=64, min_samples_leaf=5, random_state=0).fit(x_train, train[target])
        return r2_score(test[target], tree.predict(x_test))
    # For more than two classes, ask how well the column picks out each one.
    counts = test[target].value_counts()
    values = [value for value in counts.index[counts >= MIN_ROWS] if len(test) - counts[value] >= MIN_ROWS]
    x_train, x_test = as_numbers(train[column], test[column]) if values else (None, None)
    scores = []
    for value in values:
        yes, truth = train[target] == value, test[target] == value
        if yes.nunique() == 2:
            tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=0).fit(x_train, yes)
            scores.append(roc_auc_score(truth, tree.predict_proba(x_test)[:, 1]))
    return max(scores, default=None)


def as_numbers(train, test):
    """Turn any column into numbers. Text becomes one code per value seen in training."""
    if not pd.api.types.is_numeric_dtype(train):
        dates = [pd.to_datetime(part, errors="coerce", format="ISO8601") for part in (train, test)]
        if dates[0].notna().mean() > 0.9:
            train, test = (part.astype("int64").where(part.notna()) for part in dates)
        else:
            codes = {value: code for code, value in enumerate(train.dropna().unique())}
            train, test = train.map(codes), test.map(codes)
    columns = [pd.to_numeric(part, errors="coerce").astype(float) for part in (train, test)]
    return [column.replace([np.inf, -np.inf], np.nan).to_frame() for column in columns]


def is_number_target(answers):
    return pd.api.types.is_float_dtype(answers) or (
        pd.api.types.is_integer_dtype(answers) and answers.nunique() > 20
    )


def lopsided_answer(train, test, target):
    """How accurate is a model that always gives the most common answer?"""
    name = "Lopsided answer"
    if is_number_target(train[target]):
        return Finding(name, SKIPPED, "The answer is a number, not a class.")
    common = train[target].mode()[0]
    share = (test[target] == common).mean()
    message = f"Always answering {common} is already {share:.1%} accurate."
    if share < 0.9:
        return Finding(name, FINE, message + " Your model has to beat that.")
    return Finding(name, WARNING, message + " Do not use accuracy. Count what you catch and what you miss.")


def hidden_sum(train, test, target, group=None, time=None, naive=None):
    """Do several columns add up to the answer, even if none gives it away alone?"""
    name = "Hidden sum"
    if not is_number_target(train[target]) or test[target].nunique() < 2 or len(test) < MIN_ROWS:
        return Finding(name, SKIPPED, "Only for answers that are numbers.")
    shared = train.columns.intersection(test.columns)
    columns = [c for c in shared if c not in (target, group, time) and pd.api.types.is_numeric_dtype(train[c])]
    x_train, x_test = (frame[columns].replace([np.inf, -np.inf], np.nan).dropna().astype(float) for frame in (train, test))
    if not columns or len(x_train) <= 2 * len(columns) or len(x_test) < MIN_ROWS:
        return Finding(name, SKIPPED, "There are too few complete rows to tell.")
    model = LinearRegression().fit(x_train, train.loc[x_train.index, target])
    score = r2_score(test.loc[x_test.index, target], model.predict(x_test))
    # It must also leave a tenth of the error that repeating the last value leaves, or less.
    if score >= 0.999 and 1 - score <= (1 - (naive or 0)) / 10:
        return Finding(name, FAULT, f"Adding and subtracting columns gives the answer almost exactly (R² {score:.4f}). One of them contains it.")
    return Finding(name, FINE, "The columns do not simply add up to the answer.")


def previous_value_score(train, test, target, group=None, time=None):
    """R² of a forecast that repeats the previous value, or None if that makes no sense here."""
    if time is None or not is_number_target(train[target]):
        return None
    rows = pd.concat([train.assign(_test=False), test.assign(_test=True)])
    rows = rows.assign(_when=pd.to_datetime(rows[time])).sort_values("_when", kind="stable")
    earlier = rows.groupby(group)[target].shift(1) if group else rows[target].shift(1)
    use = rows._test & earlier.notna()
    if rows.loc[use, target].nunique() < 2:
        return None
    return r2_score(rows.loc[use, target], earlier[use])


def repeats_itself(naive):
    """How good is a forecast that repeats the previous value?"""
    name = "Repeats itself"
    if naive is None:
        return Finding(name, SKIPPED, "Only for numbers over time.")
    message = f"Repeating the previous value already gives an R² of {naive:.3f}."
    if naive < 0.7:
        return Finding(name, FINE, message)
    return Finding(name, WARNING, message + " Report your improvement over that, not R² alone.")
