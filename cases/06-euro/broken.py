import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

rates = pd.read_csv("../../data/euro_dollar.csv", parse_dates=["date"], index_col="date")

table = pd.DataFrame({f"{n}_days_ago": rates.usd.shift(n) for n in range(1, 11)})
table["today"] = rates.usd
table = table.dropna()

train, test = table[:"2014"], table["2015":]
past = table.columns.drop("today")
model = LinearRegression().fit(train[past], train.today)
forecast = model.predict(test[past])

score = r2_score(test.today, forecast)
