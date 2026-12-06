
import csv
import os

import numpy as np
import pandas as pd
import psycopg2
from shapely import wkb

from main.ground_truth.topk import compute_topk
from main.hybrid.retrieval_vc_first import (
    retrieve_hybrid_vector_first,
)


BUDGETS = [100, 500, 1000, 5000, 10000]

queries = pd.read_csv("benchmark_queries_50k.csv")

conn = psycopg2.connect(
    host="127.0.0.1",
    port=5432,
    dbname="trajectories",
    user="rq1",
    password=os.environ["PGPASSWORD"],
)

with open(
    "hybrid_vector_first_results.csv",
    "w",
    newline="",
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "query_trip_id",
        "category",
        "budget",
        "metric",
        "rank",
        "neighbor_trip_id",
        "score",
        "retrieval_seconds",
        "reranking_seconds",
        "candidates_evaluated",
    ])

    for row in queries.itertuples(index=False):
        query_id = int(row.trip_id)

        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT ST_AsBinary(
                    ST_Transform(geom, 32629)
                )
                FROM trajectories_eval_common_50k
                WHERE trip_id = %s
                """,
                (query_id,),
            )
            query_geom = cur.fetchone()[0]

        query = np.asarray(
            wkb.loads(bytes(query_geom)).coords,
            dtype=np.float64,
        )

        for budget in BUDGETS:
            candidates, retrieval_time = (
                retrieve_hybrid_vector_first(
                    conn,
                    query_id,
                    budget,
                    buffer_m=500,
                )
            )

            if not candidates:
                print(
                    f"No candidates: query={query_id}, "
                    f"budget={budget}",
                    flush=True,
                )
                continue

            results = compute_topk(
                query=query,
                candidates=candidates,
                k=10,
            )

            for metric_name, result in results.items():
                for neighbor in result.top_k:
                    writer.writerow([
                        query_id,
                        row.category,
                        budget,
                        metric_name,
                        neighbor.rank,
                        neighbor.trip_id,
                        neighbor.score,
                        retrieval_time,
                        result.elapsed_seconds,
                        result.candidates_evaluated,
                    ])

            f.flush()

            print(
                f"Completed query={query_id}, "
                f"budget={budget}, "
                f"candidates={len(candidates)}",
                flush=True,
            )

conn.close()
