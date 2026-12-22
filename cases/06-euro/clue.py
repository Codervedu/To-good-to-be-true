clue = test.assign(forecast=forecast)[["1_days_ago", "forecast", "today"]].tail(5).round(4)
