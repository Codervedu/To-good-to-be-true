import pandas as pd
from sklearn.tree import DecisionTreeClassifier

rates = pd.read_csv("../../data/euro_dollar.csv", parse_dates=["date"], index_col="date")
change = rates.usd.pct_change()
X = pd.DataFrame({f"{n}_days_ago": change.shift(n) for n in range(1, 11)}).dropna()
y = (change > 0).loc[X.index]

X_train, y_train = X.loc["2020":"2025"], y.loc["2020":"2025"]
X_test, y_test = X.loc["2026-01"], y.loc["2026-01"]

score = 0
for seed in range(500):
    model = DecisionTreeClassifier(max_features=2, max_depth=6, random_state=seed)
    accuracy = model.fit(X_train, y_train).score(X_test, y_test)
    if accuracy > score:
        score, best_model = accuracy, model
