stayed = bookings[bookings.cancelled == 0].iloc[[100, 40_000, 70_000]]
cancelled = bookings[bookings.cancelled == 1].iloc[[100, 20_000, 40_000]]
clue = pd.concat([stayed, cancelled])[["arrival", "last_update", "cancelled"]]
