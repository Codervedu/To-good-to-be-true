accuracies = []
for seed in range(500):
    tree = DecisionTreeClassifier(max_features=2, max_depth=6, random_state=seed)
    accuracies.append(tree.fit(X_train, y_train).score(X_test, y_test))
clue = pd.Series(accuracies).describe()[["min", "50%", "max"]].round(2)
clue = clue.set_axis(["worst of 500", "typical", "best of 500"]).rename("accuracy").to_frame()
