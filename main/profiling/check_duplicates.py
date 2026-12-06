from pathlib import Path

import pandas as pd

DATA_DIR = Path("data/processed")

seen = set()
duplicates = []

total = 0

for file in sorted(DATA_DIR.glob("trajectories_*.parquet")):
    df = pd.read_parquet(file, columns=["trip_id"])

    for trip_id in df["trip_id"]:
        total += 1

        if trip_id in seen:
            duplicates.append(int(trip_id))
        else:
            seen.add(trip_id)

print("Total processed records:", total)
print("Unique trip IDs:", len(seen))
print("Duplicate records:", total - len(seen))
print("Duplicate trip IDs:", duplicates[:20])