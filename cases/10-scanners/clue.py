import pandas as pd

rows = X.reshape(-1, 8, 8).mean(axis=2)
clue = pd.DataFrame(rows, columns=[f"row {n}" for n in range(1, 9)]).groupby(y).mean().round(1)
clue = clue.rename_axis("digit")
