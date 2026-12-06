import json

import pandas as pd

DATASET_PATH = "data/raw/train.csv"

# Broad geographic bounding box around Porto.
# This is an initial diagnostic boundary, not a final filter.
MIN_LON = -9.0
MAX_LON = -8.0
MIN_LAT = 40.8
MAX_LAT = 41.5

CHUNK_SIZE = 10_000

total_trajectories = 0
trajectories_with_outliers = 0
total_points = 0
outlier_points = 0

for chunk in pd.read_csv(
    DATASET_PATH,
    usecols=["POLYLINE"],
    chunksize=CHUNK_SIZE
):
    for polyline in chunk["POLYLINE"]:

        total_trajectories += 1

        try:
            points = json.loads(polyline)
        except (ValueError, TypeError):
            continue

        has_outlier = False

        for point in points:
            if not isinstance(point, list) or len(point) != 2:
                continue

            lon, lat = point

            if not isinstance(lon, (int, float)) or not isinstance(
                lat, (int, float)
            ):
                continue

            total_points += 1

            if not (
                MIN_LON <= lon <= MAX_LON
                and MIN_LAT <= lat <= MAX_LAT
            ):
                outlier_points += 1
                has_outlier = True

        if has_outlier:
            trajectories_with_outliers += 1

print("\nGeographic Outlier Analysis")
print("=" * 40)

print("Total trajectories:", total_trajectories)
print("Total GPS points:", total_points)

print("Trajectories containing outliers:", trajectories_with_outliers)
print("Outlier GPS points:", outlier_points)

if total_trajectories:
    print(
        "Affected trajectories (%):",
        round(
            trajectories_with_outliers / total_trajectories * 100,
            3
        )
    )

if total_points:
    print(
        "Outlier GPS points (%):",
        round(outlier_points / total_points * 100, 3)
    )