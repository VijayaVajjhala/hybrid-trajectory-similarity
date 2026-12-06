import csv
import os

import numpy as np
import pandas as pd
import psycopg2
from shapely import wkb

from main.ground_truth.topk import compute_topk

benchmark = pd.read_csv("benchmark_queries_50k.csv")

conn = psycopg2.connect(
    host="127.0.0.1",
    port=5432,
    dbname="trajectories",
    user="rq1",
    password=os.environ["PGPASSWORD"]
)

with conn.cursor() as cur:
    cur.execute("""
        SELECT trip_id, ST_AsBinary(ST_Transform(geom, 32629))
        FROM trajectories_eval_common_50k
        ORDER BY trip_id
    """)
    rows = cur.fetchall()

conn.close()

trajectories = {
    int(trip_id): np.asarray(
        wkb.loads(bytes(geom)).coords,
        dtype=np.float64
    )
    for trip_id, geom in rows
}

with open("ground_truth_top10.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "query_trip_id", "category", "metric",
        "rank", "neighbor_trip_id", "score",
        "elapsed_seconds", "candidates_evaluated"
    ])

    for row in benchmark.itertuples(index=False):
        query_id = int(row.trip_id)

        candidates = (
            (tid, traj)
            for tid, traj in trajectories.items()
            if tid != query_id
        )

        results = compute_topk(
            query=trajectories[query_id],
            candidates=candidates,
            k=10
        )

        for metric_name, result in results.items():
            for neighbor in result.top_k:
                writer.writerow([
                    query_id, row.category, metric_name,
                    neighbor.rank, neighbor.trip_id,
                    neighbor.score, result.elapsed_seconds,
                    result.candidates_evaluated
                ])

        f.flush()
        print(f"Completed: {query_id}", flush=True)