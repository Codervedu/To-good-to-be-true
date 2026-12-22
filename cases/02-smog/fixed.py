import pandas as pd
from sklearn.ensemble import RandomForestClassifier

air = pd.read_csv("../../data/pm10_daily.csv", parse_dates=["date"])
by_station = air.groupby("station").pm10
air["yesterday"] = by_station.shift(1)
air["last_3_days"] = by_station.transform(lambda s: s.shift(1).rolling(3).mean())
air["month"] = air.date.dt.month
air = air.dropna()
air["smog"] = air.pm10 > 50

train, test = air[air.date < "2025-07-01"], air[air.date >= "2025-07-01"]
features = ["yesterday", "last_3_days", "month"]
model = RandomForestClassifier(min_samples_leaf=5, random_state=0)
model.fit(train[features], train.smog)
alarm = model.predict_proba(test[features])[:, 1] > 0.1

smog_days = test.smog.sum()
caught = (alarm & test.smog).sum()
false_alarms = (alarm & ~test.smog).sum()
score = caught / smog_days
