
from time import perf_counter

import numpy as np
from shapely import wkb


def retrieve_vector_candidates(conn, query_id, budget):
    start = perf_counter()

    with conn.cursor() as cur:
        # Improve HNSW recall for larger candidate budgets.
        cur.execute("SET LOCAL hnsw.ef_search = 1000")
        cur.execute("SET LOCAL hnsw.iterative_scan = 'strict_order'")

        cur.execute(
            """
            SELECT
                v.trip_id,
                ST_AsBinary(ST_Transform(t.geom, 32629))
            FROM trajectory_vectors_eval_common_50k v
            JOIN trajectories_eval_common_50k t
                ON t.trip_id = v.trip_id
            CROSS JOIN (
                SELECT embedding
                FROM trajectory_vectors_eval_common_50k
                WHERE trip_id = %s
            ) q
            WHERE v.trip_id <> %s
            ORDER BY v.embedding <=> q.embedding
            LIMIT %s
            """,
            (query_id, query_id, budget),
        )

        rows = cur.fetchall()

    elapsed = perf_counter() - start

    candidates = [
        (
            int(trip_id),
            np.asarray(
                wkb.loads(bytes(geom)).coords,
                dtype=np.float64,
            ),
        )
        for trip_id, geom in rows
    ]

    return candidates, elapsed
