import json
import os
import time
from pathlib import Path

import pandas as pd
import psycopg
from dotenv import load_dotenv


load_dotenv()

DATA_DIR = Path("data/processed")
BATCH_SIZE = 1000


def get_connection():
    return psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "127.0.0.1"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "trajectories"),
        user=os.getenv("POSTGRES_USER", "rq1"),
        password=os.getenv("POSTGRES_PASSWORD"),
        connect_timeout=10,
        autocommit=True,
    )


COPY_SQL = """
COPY trajectory_staging (
    trip_id,
    taxi_id,
    start_timestamp,
    end_timestamp,
    num_points,
    coordinates
)
FROM STDIN
"""

INSERT_SQL = """
INSERT INTO trajectories (
    trip_id,
    taxi_id,
    start_time,
    end_time,
    num_points,
    coordinates,
    geom
)
SELECT
    trip_id,
    taxi_id,
    to_timestamp(start_timestamp),
    to_timestamp(end_timestamp),
    num_points,
    coordinates,
    ST_SetSRID(
        ST_GeomFromGeoJSON(
            jsonb_build_object(
                'type', 'LineString',
                'coordinates', coordinates
            )::text
        ),
        4326
    )
FROM trajectory_staging
ON CONFLICT (trip_id) DO NOTHING
"""


def load_bulk():
    parquet_files = sorted(DATA_DIR.glob("trajectories_*.parquet"))

    if not parquet_files:
        raise FileNotFoundError("No processed Parquet files found.")

    start_time = time.perf_counter()
    total_loaded = 0

    with get_connection() as conn:

        for file_number, file in enumerate(parquet_files, start=1):
            df = pd.read_parquet(file)

            with conn.transaction():
                with conn.cursor() as cursor:
                    cursor.execute("TRUNCATE trajectory_staging")

                    with cursor.copy(COPY_SQL) as copy:
                        for row in df.itertuples(index=False):
                            copy.write_row((
                                int(row.trip_id),
                                int(row.taxi_id),
                                int(row.start_timestamp),
                                int(row.end_timestamp),
                                int(row.num_points),
                                row.coordinates,
                            ))

                    cursor.execute(INSERT_SQL)

                    inserted = cursor.rowcount
                    total_loaded += inserted

            print(
                f"File {file_number}/{len(parquet_files)}: "
                f"{inserted:,} inserted | "
                f"Total: {total_loaded:,}",
                flush=True,
            )

    elapsed = time.perf_counter() - start_time

    print("\nBulk ingestion complete!")
    print(f"New trajectories inserted: {total_loaded:,}")
    print(f"Elapsed time: {elapsed:.2f} seconds")

    if elapsed > 0:
        print(f"Throughput: {total_loaded / elapsed:.2f} trajectories/sec")


if __name__ == "__main__":
    load_bulk()