
import csv
import os
from time import perf_counter

import numpy as np
import psycopg2
from shapely import wkb

from main.similarity import MetricConfig, create_metric


METRICS = ("lsed", "dtw", "edr", "lcss", "dfd")
DATASET_SIZES = (
    10000, 25000, 50000, 100000,
    250000, 500000, 1000000, 1371490
)

QUERY_ID = None  # Automatically select from smallest dataset


def decode_geom(value):
    return np.asarray(
        wkb.loads(bytes(value)).coords,
        dtype=np.float64
    )


def main():
    conn = psycopg2.connect(
        host="127.0.0.1",
        port=5432,
        dbname="trajectories",
        user="rq1",
        password=os.environ["PGPASSWORD"],
    )

    with conn.cursor() as cur:
        cur.execute("""
            SELECT trip_id
            FROM scalability_corpus
            ORDER BY sample_rank
            LIMIT 1
        """)
        query_id = int(cur.fetchone()[0])

        cur.execute("""
            SELECT ST_AsBinary(ST_Transform(geom, 32629))
            FROM trajectories
            WHERE trip_id = %s
        """, (query_id,))
        query = decode_geom(cur.fetchone()[0])

    print(f"Query ID: {query_id}", flush=True)

    metrics = {
        name: create_metric(name, MetricConfig())
        for name in METRICS
    }

    # Maintain exact top-10 separately for each corpus size.
    scores = {
        size: {name: [] for name in METRICS}
        for size in DATASET_SIZES
    }

    import heapq

    heaps = {
        size: {name: [] for name in METRICS}
        for size in DATASET_SIZES
    }

    cursor = conn.cursor(name="scalability_stream")
    cursor.itersize = 1000

    cursor.execute("""
        SELECT
            s.sample_rank,
            t.trip_id,
            ST_AsBinary(ST_Transform(t.geom, 32629))
        FROM scalability_corpus s
        JOIN trajectories t ON t.trip_id = s.trip_id
        ORDER BY s.sample_rank
    """)

    start = perf_counter()
    processed = 0

    for rank, trip_id, geom in cursor:
        trip_id = int(trip_id)
        rank = int(rank)

        if trip_id == query_id:
            continue

        trajectory = decode_geom(geom)

        # Compute each metric once per trajectory.
        metric_scores = {
            name: float(metric.compute(query, trajectory))
            for name, metric in metrics.items()
        }

        # A trajectory belongs to every nested dataset
        # whose size is >= its sample rank.
        for size in DATASET_SIZES:
            if rank > size:
                continue

            for name, score in metric_scores.items():
                metric = metrics[name]

                # Convert rank_key to a comparable scalar.
                rank_value = float(metric.rank_key(score))

                # Negative rank key makes a min-heap
                # keep the worst retained result at root.
                entry = (-rank_value, -trip_id, score)
                heap = heaps[size][name]

                if len(heap) < 10:
                    heapq.heappush(heap, entry)
                elif entry > heap[0]:
                    heapq.heapreplace(heap, entry)

        processed += 1

        if processed % 10000 == 0:
            print(
                f"Processed {processed:,} trajectories "
                f"in {perf_counter() - start:.1f}s",
                flush=True
            )

    cursor.close()

    with open(
        "scalability_ground_truth_top10.csv",
        "w",
        newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            "dataset_size", "query_trip_id", "metric",
            "rank", "neighbor_trip_id", "score"
        ])

        for size in DATASET_SIZES:
            for name in METRICS:
                ordered = sorted(
                    heaps[size][name],
                    key=lambda x: (-x[0], -x[1])
                )

                for position, entry in enumerate(ordered, 1):
                    writer.writerow([
                        size,
                        query_id,
                        name,
                        position,
                        -entry[1],
                        entry[2],
                    ])

    print(
        f"Completed in {perf_counter() - start:.1f}s",
        flush=True
    )

    conn.close()


if __name__ == "__main__":
    main()
