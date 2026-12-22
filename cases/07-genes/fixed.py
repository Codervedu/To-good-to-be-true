import numpy as np
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
genes = rng.normal(size=(60, 10_000))
sick = np.repeat([0, 1], 30)

model = make_pipeline(SelectKBest(k=30), LogisticRegression())
scores = cross_val_score(model, genes, sick, cv=10)

score = scores.mean()
