import numpy as np
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(0)
genes = rng.normal(size=(60, 10_000))
sick = np.repeat([0, 1], 30)

best_genes = SelectKBest(k=30).fit_transform(genes, sick)
model = LogisticRegression()
scores = cross_val_score(model, best_genes, sick, cv=10)

score = scores.mean()
