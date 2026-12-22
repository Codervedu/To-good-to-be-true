import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

rates = pd.read_csv("../../data/euro_dollar.csv", parse_dates=["date"], index_col="date")

table = pd.DataFrame({f"{n}_days_ago": rates.usd.shift(n) for n in range(1, 11)})
table["today"] = rates.usd
table = table.dropna()

train, test = table[:"2014"], table["2015":]
past = table.columns.drop("today")
model = LinearRegression().fit(train[past], train.today)
forecast = model.predict(test[past])

model_miss = mean_absolute_error(test.today, forecast)
copy_miss = mean_absolute_error(test.today, test["1_days_ago"])
score = 1 - model_miss / copy_miss
