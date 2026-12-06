
import csv
import os
import random
from collections import Counter

import psycopg2

SEED = 42
QUERIES_PER_CATEGORY = 6
OUTPUT_FILE = "benchmark_queries_50k.csv"

CATEGORIES = ["High", "Moderate", "Low", "Very Low"]

def classify(count):
    if count <= 500:
        return "High"
    if count <= 2500:
        return "Moderate"
    if count <= 10000:
        return "Low"
    return "Very Low"


conn = psycopg2.connect(
    host="127.0.0.1",
    port=5432,  # Change if necessary
    dbname="trajectories",
    user="rq1",
    password=os.environ["PGPASSWORD"]
)

# 500-meter expanded bounding box in EPSG:32629.
# Exclude the query trajectory itself.
COUNT_SQL = """
WITH query_bbox AS (
    SELECT ST_Transform(
        ST_Expand(ST_Transform(geom, 32629), 500),
        ST_SRID(geom)
    ) AS bbox
    FROM trajectories_eval_common_50k
    WHERE trip_id = %s
)
SELECT COUNT(*)
FROM trajectories_eval_common_50k t
CROSS JOIN query_bbox q
WHERE ST_Intersects(t.geom, q.bbox)
  AND t.trip_id <> %s;
"""

with conn.cursor() as cur:
    cur.execute("""
        SELECT trip_id
        FROM trajectories_eval_common_50k
        ORDER BY trip_id
    """)
    ids = [row[0] for row in cur.fetchall()]

rng = random.Random(SEED)
rng.shuffle(ids)

selected = {category: [] for category in CATEGORIES}
examined = 0

with conn.cursor() as cur:
    for trip_id in ids:
        if all(
            len(selected[c]) >= QUERIES_PER_CATEGORY
            for c in CATEGORIES
        ):
            break

        cur.execute(COUNT_SQL, (int(trip_id), int(trip_id)))
        count = cur.fetchone()[0]

        category = classify(count)
        examined += 1

        if len(selected[category]) < QUERIES_PER_CATEGORY:
            selected[category].append({
                "trip_id": int(trip_id),
                "category": category,
                "candidate_count": count,
                "selectivity_pct": round(count / 50000 * 100, 4),
                "buffer_m": 500,
            })

        if examined % 1000 == 0:
            print("Examined:", examined, {
                c: len(selected[c]) for c in CATEGORIES
            }, flush=True)

conn.close()

with open(OUTPUT_FILE, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "trip_id",
            "category",
            "candidate_count",
            "selectivity_pct",
            "buffer_m"
        ]
    )
    writer.writeheader()

    for category in CATEGORIES:
        writer.writerows(selected[category])

print("\nBenchmark saved:", OUTPUT_FILE)
print("Queries examined:", examined)

for category in CATEGORIES:
    print(category, len(selected[category]))

if any(len(selected[c]) < QUERIES_PER_CATEGORY for c in CATEGORIES):
    print(
        "WARNING: Some categories have fewer than 6 queries. "
        "Consider adjusting the selectivity thresholds."
    )
