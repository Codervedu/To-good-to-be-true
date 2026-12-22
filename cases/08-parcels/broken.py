import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
parcels = pd.DataFrame({
    "postcode": rng.integers(1067, 99998, size=20_000),
    "weight_kg": rng.gamma(2, 2, size=20_000).round(1),
    "late": rng.integers(0, 2, size=20_000),
})

parcels["area_late_rate"] = parcels.groupby("postcode").late.transform("mean")
train, test = train_test_split(parcels, random_state=0)

features = ["weight_kg", "area_late_rate"]
model = HistGradientBoostingClassifier(random_state=0).fit(train[features], train.late)

score = model.score(test[features], test.late)
