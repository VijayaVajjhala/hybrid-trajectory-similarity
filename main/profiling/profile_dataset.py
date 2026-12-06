import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd


DATASET_PATH = Path("data/raw/train.csv")
OUTPUT_DIR = Path("results/profiling")

CHUNK_SIZE = 10_000
GPS_INTERVAL_SECONDS = 15


def parse_polyline(value):
    """Parse a trajectory stored as a string of GPS coordinates."""

    if pd.isna(value):
        return []

    try:
        points = json.loads(value)

        if not isinstance(points, list):
            return []

        return points

    except (json.JSONDecodeError, TypeError):
        return []


def profile_dataset():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_trajectories = 0
    empty_trajectories = 0
    missing_data_trajectories = 0
    invalid_coordinates = 0

    trajectory_lengths = []

    min_lon = float("inf")
    max_lon = float("-inf")
    min_lat = float("inf")
    max_lat = float("-inf")

    for chunk_number, chunk in enumerate(
        pd.read_csv(DATASET_PATH, chunksize=CHUNK_SIZE)
    ):

        print(f"Processing chunk {chunk_number + 1}...")

        for row in chunk.itertuples(index=False):

            total_trajectories += 1

            if row.MISSING_DATA:
                missing_data_trajectories += 1

            points = parse_polyline(row.POLYLINE)

            if not points:
                empty_trajectories += 1
                continue

            trajectory_lengths.append(len(points))

            for point in points:

                if not isinstance(point, list) or len(point) != 2:
                    invalid_coordinates += 1
                    continue

                lon, lat = point

                if not (
                    isinstance(lon, (int, float))
                    and isinstance(lat, (int, float))
                    and np.isfinite(lon)
                    and np.isfinite(lat)
                    and -180 <= lon <= 180
                    and -90 <= lat <= 90
                ):
                    invalid_coordinates += 1
                    continue

                min_lon = min(min_lon, lon)
                max_lon = max(max_lon, lon)

                min_lat = min(min_lat, lat)
                max_lat = max(max_lat, lat)

    lengths = np.array(trajectory_lengths)

    summary = {
        "total_trajectories": total_trajectories,
        "empty_trajectories": empty_trajectories,
        "missing_data_trajectories": missing_data_trajectories,
        "invalid_coordinate_observations": invalid_coordinates,
        "total_gps_observations_in_nonempty_trajectories": int(lengths.sum()),
        "mean_trajectory_length": float(np.mean(lengths)),
        "median_trajectory_length": float(np.median(lengths)),
        "min_trajectory_length": int(np.min(lengths)),
        "max_trajectory_length": int(np.max(lengths)),
        "p95_trajectory_length": float(np.percentile(lengths, 95)),
        "estimated_mean_duration_minutes": float(
            (np.mean(lengths) - 1) * GPS_INTERVAL_SECONDS / 60
        ),
        "longitude_range": [min_lon, max_lon],
        "latitude_range": [min_lat, max_lat],
    }

    output_file = OUTPUT_DIR / "dataset_summary.json"

    with open(output_file, "w") as f:
        json.dump(summary, f, indent=4)

    print("\nDataset Profiling Summary")
    print("=" * 40)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"\nSaved summary to {output_file}")


if __name__ == "__main__":
    profile_dataset()