import json
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path("data/raw/train.csv")
OUTPUT_DIR = Path("data/processed")

CHUNK_SIZE = 10_000
MIN_POINTS = 5

MIN_LON, MAX_LON = -9.0, -8.0
MIN_LAT, MAX_LAT = 40.8, 41.5

GPS_INTERVAL_SECONDS = 15


def validate_trajectory(polyline):
    """Return valid coordinates or None if the trajectory is invalid."""

    try:
        points = json.loads(polyline)
    except (TypeError, ValueError):
        return None

    if not isinstance(points, list) or len(points) < MIN_POINTS:
        return None

    for point in points:
        if not isinstance(point, list) or len(point) != 2:
            return None

        lon, lat = point

        if (
            isinstance(lon, bool)
            or isinstance(lat, bool)
            or not isinstance(lon, (int, float))
            or not isinstance(lat, (int, float))
        ):
            return None

        if not np.isfinite(lon) or not np.isfinite(lat):
            return None

        if not (
            MIN_LON <= lon <= MAX_LON
            and MIN_LAT <= lat <= MAX_LAT
        ):
            return None

    return points


def preprocess():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    stats = {
        "total": 0,
        "missing_data": 0,
        "invalid_or_short": 0,
        "retained": 0,
    }

    for chunk_id, chunk in enumerate(
        pd.read_csv(INPUT_PATH, chunksize=CHUNK_SIZE)
    ):
        records = []

        for row in chunk.itertuples(index=False):
            stats["total"] += 1

            if row.MISSING_DATA:
                stats["missing_data"] += 1
                continue

            points = validate_trajectory(row.POLYLINE)

            if points is None:
                stats["invalid_or_short"] += 1
                continue

            num_points = len(points)

            lons = [point[0] for point in points]
            lats = [point[1] for point in points]

            records.append({
                "trip_id": row.TRIP_ID,
                "taxi_id": row.TAXI_ID,
                "start_timestamp": row.TIMESTAMP,
                "end_timestamp": (
                    row.TIMESTAMP
                    + (num_points - 1) * GPS_INTERVAL_SECONDS
                ),
                "num_points": num_points,
                "coordinates": json.dumps(points),
                "min_lon": min(lons),
                "max_lon": max(lons),
                "min_lat": min(lats),
                "max_lat": max(lats),
            })

        if records:
            output_path = OUTPUT_DIR / f"trajectories_{chunk_id:04d}.parquet"

            pd.DataFrame(records).to_parquet(
                output_path,
                index=False
            )

            stats["retained"] += len(records)

        print(
            f"Processed chunk {chunk_id + 1}: "
            f"{stats['retained']:,} trajectories retained",
            flush=True
        )

    summary_path = OUTPUT_DIR / "preprocessing_summary.json"

    with open(summary_path, "w") as f:
        json.dump(stats, f, indent=4)

    print("\nPreprocessing complete!")
    print(json.dumps(stats, indent=4))


if __name__ == "__main__":
    preprocess()