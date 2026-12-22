alone = parcels.groupby("postcode").late.transform("size") == 1
clue = parcels[alone].head(5)[["postcode", "late", "area_late_rate"]]
