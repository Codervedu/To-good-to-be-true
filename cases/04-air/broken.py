import pandas as pd
from sklearn.linear_model import LinearRegression

road = pd.read_csv("../../data/no2_frankfurt.csv", parse_dates=["hour"], index_col="hour")

table = pd.DataFrame({"now": road.no2})
for hours in (1, 2, 3, 24):
    table[f"{hours}h_ago"] = road.no2.shift(hours)
table["smoothed"] = road.no2.rolling(3, center=True).mean()
table["next_hour"] = road.no2.shift(-1)
table = table.dropna()

train, test = table[:"2025"], table["2026":]
features = table.columns.drop("next_hour")
model = LinearRegression().fit(train[features], train.next_hour)

score = model.score(test[features], test.next_hour)
