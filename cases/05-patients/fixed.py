import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score
from sklearn.model_selection import train_test_split

patients = load_diabetes(as_frame=True).frame
patients["severe"] = patients.target > patients.target.quantile(0.9)

train, test = train_test_split(patients, stratify=patients.severe, random_state=0)
rare, common = train[train.severe], train[~train.severe]
copies = rare.sample(len(common), replace=True, random_state=0)
train = pd.concat([common, copies])

features = patients.columns.drop(["target", "severe"])
model = RandomForestClassifier(random_state=0).fit(train[features], train.severe)

score = recall_score(test.severe, model.predict(test[features]))
