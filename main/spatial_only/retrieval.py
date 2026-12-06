
from time import perf_counter

import numpy as np
from shapely import wkb


def retrieve_spatial_candidates(conn, query_id, budget):
    start = perf_counter()

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                t.trip_id,
                ST_AsBinary(ST_Transform(t.geom, 32629))
            FROM trajectories_eval_common_50k AS t
            CROSS JOIN (
                SELECT geom
                FROM trajectories_eval_common_50k
                WHERE trip_id = %s
            ) AS q
            WHERE t.trip_id <> %s
            ORDER BY t.geom <-> q.geom, t.trip_id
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
