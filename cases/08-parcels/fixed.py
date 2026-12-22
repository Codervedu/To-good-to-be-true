import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import TargetEncoder

rng = np.random.default_rng(0)
parcels = pd.DataFrame({
    "postcode": rng.integers(1067, 99998, size=20_000),
    "weight_kg": rng.gamma(2, 2, size=20_000).round(1),
    "late": rng.integers(0, 2, size=20_000),
})

train, test = train_test_split(parcels, random_state=0)

features = ["weight_kg", "postcode"]
folds = KFold(n_splits=5, shuffle=True, random_state=0)
late_rate = make_column_transformer((TargetEncoder(cv=folds), ["postcode"]), remainder="passthrough")
model = make_pipeline(late_rate, HistGradientBoostingClassifier(random_state=0))
model.fit(train[features], train.late)

score = model.score(test[features], test.late)
