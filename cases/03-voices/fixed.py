import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

voices = pd.read_csv("../../data/voices.csv")
X = voices.drop(columns=["person", "parkinsons"])
y = voices.parkinsons

model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))
folds = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=0)
scores = cross_val_score(model, X, y, groups=voices.person, cv=folds)

score = scores.mean()
