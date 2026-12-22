clue = pd.crosstab(
    pd.Series(alarm, index=test.index).map({False: "alarm stayed silent", True: "alarm rang"}),
    test.smog.map({False: "clean days", True: "smog days"}),
)
