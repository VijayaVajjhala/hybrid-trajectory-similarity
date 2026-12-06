
from time import perf_counter

import numpy as np
from shapely import wkb


def retrieve_hybrid_vector_first(
    conn,
    query_id,
    budget,
    buffer_m=500,
):
    start = perf_counter()

    with conn.cursor() as cur:
        cur.execute(
            "SET hnsw.ef_search = 1000"
        )
        cur.execute(
            "SET hnsw.iterative_scan = 'strict_order'"
        )

        cur.execute(
            """
            WITH query_data AS MATERIALIZED (
                SELECT
                    t.geom,
                    v.embedding
                FROM trajectories_eval_common_50k t
                JOIN trajectory_vectors_eval_common_50k v
                    ON v.trip_id = t.trip_id
                WHERE t.trip_id = %s
            ),
            vector_candidates AS MATERIALIZED (
                SELECT
                    v.trip_id,
                    v.embedding <=> q.embedding AS distance
                FROM trajectory_vectors_eval_common_50k v
                CROSS JOIN query_data q
                ORDER BY v.embedding <=> q.embedding
                LIMIT %s
            )
            SELECT
                t.trip_id,
                ST_AsBinary(ST_Transform(t.geom, 32629))
            FROM vector_candidates vc
            JOIN trajectories_eval_common_50k t
                ON t.trip_id = vc.trip_id
            CROSS JOIN query_data q
            WHERE t.trip_id <> %s
              AND t.geom && ST_Transform(
                  ST_Expand(
                      ST_Transform(
                          ST_Envelope(q.geom), 32629
                      ),
                      %s
                  ),
                  ST_SRID(t.geom)
              )
            ORDER BY vc.distance, t.trip_id
            LIMIT %s
            """,
            (
                query_id,
                budget,
                query_id,
                buffer_m,
                budget,
            ),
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
