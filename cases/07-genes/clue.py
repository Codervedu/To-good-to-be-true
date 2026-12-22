import pandas as pd

rows = []
for attempt in range(1, 5):
    shuffled = rng.permutation(sick)
    chosen = SelectKBest(k=30).fit_transform(genes, shuffled)
    rows.append({"labels": f"shuffled, attempt {attempt}",
                 "accuracy": cross_val_score(model, chosen, shuffled, cv=10).mean().round(2)})
clue = pd.DataFrame(rows).set_index("labels")
