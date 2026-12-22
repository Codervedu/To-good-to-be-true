import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

bookings = pd.read_csv("../../data/hotel_bookings.csv.gz", parse_dates=["arrival", "last_update"])

X = bookings[["lead_time", "adults", "price", "special_requests"]].copy()
X["arrival_month"] = bookings.arrival.dt.month
X["days_since_update"] = (bookings.arrival - bookings.last_update).dt.days
y = bookings.cancelled

X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)
model = HistGradientBoostingClassifier(random_state=0).fit(X_train, y_train)

score = model.score(X_test, y_test)
