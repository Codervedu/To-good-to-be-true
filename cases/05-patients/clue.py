severe_rows = test[test.severe]
clue = pd.Series({
    "severe rows in the test set": len(severe_rows),
    "different patients behind them": severe_rows.index.nunique(),
    "of those, also in training": severe_rows.index.unique().isin(train.index).sum(),
}).rename("count").to_frame()
