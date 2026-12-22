"""How the files in data/ were made. You do not need to run this: the results are in the repository.

    python tools/make_data.py hotels.csv readings.parquet eurofxref-hist.zip parkinsons.data
"""

import sys
import zipfile
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data"
hotels, readings, rates, voices = sys.argv[1:]

# Hotel bookings: only the columns the puzzle uses, and one arrival date instead of three columns.
h = pd.read_csv(hotels)
arrival = h.arrival_date_year.astype(str) + h.arrival_date_month + h.arrival_date_day_of_month.astype(str)
h["arrival"] = pd.to_datetime(arrival, format="%Y%B%d")
h["last_update"] = h.reservation_status_date
h["cancelled"] = h.is_canceled
h["special_requests"] = h.total_of_special_requests
h["price"] = h.adr
columns = ["hotel", "arrival", "last_update", "lead_time", "adults", "price", "special_requests", "cancelled"]
h[columns].to_csv(OUT / "hotel_bookings.csv.gz", index=False)

# Air quality: daily PM10 at eight stations, and hourly NO2 beside one road in Frankfurt.
r = pd.read_parquet(readings)
r["hour"] = (r["end"] - pd.Timedelta("1h")).dt.tz_convert("Europe/Berlin").dt.tz_localize(None)
r["date"] = r.hour.dt.normalize()
days = r[r.pollutant == "pm10"].groupby(["station", "date"]).value.agg(["mean", "count"])
days = days[days["count"] >= 18]["mean"].round(1).rename("pm10")
days = days.unstack("station").asfreq("D").stack(future_stack=True)  # keep missing days as blanks
days.rename("pm10").reset_index()[["station", "date", "pm10"]].sort_values(["station", "date"]).to_csv(OUT / "pm10_daily.csv", index=False)
road = r[(r.station == 4757) & (r.pollutant == "no2")].groupby("hour").value.mean()
road = road.asfreq("h").round(1).rename("no2")
road.to_csv(OUT / "no2_frankfurt.csv")

# Euro reference rates: dollars per euro, one row per working day.
table = pd.read_csv(zipfile.ZipFile(rates).open("eurofxref-hist.csv"), index_col="Date", parse_dates=True)
table.USD.dropna().sort_index().rename("usd").rename_axis("date").to_csv(OUT / "euro_dollar.csv")

# Voice recordings: the name "phon_R01_S01_1" holds the person (S01) and the recording (1).
v = pd.read_csv(voices)
v.insert(0, "person", v.name.str.split("_").str[2])
v = v.rename(columns={"status": "parkinsons"}).drop(columns="name")
v.to_csv(OUT / "voices.csv", index=False)
