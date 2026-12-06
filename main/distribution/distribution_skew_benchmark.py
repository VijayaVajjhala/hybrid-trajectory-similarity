"""Build skew benchmark tables and select a shared, stratified query workload.

Source tables are read-only. Requires psycopg2-binary. Uses PGHOST, PGPORT,
PGDATABASE, PGUSER, PGPASSWORD (defaults match the prior setup script).

Examples:
  python main/distribution/distribution_skew_benchmark.py --prepare --queries 12
  python main/distribution/distribution_skew_benchmark.py --benchmark --repeats 3 --budgets 100 500 1000 5000

--prepare creates one pair of indexed tables per distribution and a common
query list; --benchmark measures SQL candidate retrieval, not exact reranking
or trajectory Recall@10. It exports timings and candidate IDs for downstream
exact similarity evaluation. No ground-truth accuracy is claimed.
"""
import argparse
import csv
import os
import time
from pathlib import Path

import psycopg2
from psycopg2 import sql

DISTRIBUTIONS = ('natural', 'uniform', 'hotspot', 'clustered', 'long_tail')


def connect():
    return psycopg2.connect(
        host=os.getenv('PGHOST', 'localhost'),
        port=int(os.getenv('PGPORT', '5432')),
        dbname=os.getenv('PGDATABASE', 'trajectories'),
        user=os.getenv('PGUSER', 'rq1'),
        password=os.environ['PGPASSWORD'],
    )


def ident(name):
    return sql.Identifier(name)


def source_columns(cur):
    cur.execute("""SELECT table_name,column_name FROM information_schema.columns
                   WHERE table_schema=current_schema() AND
                   table_name IN ('trajectories','trajectory_embeddings')""")
    columns = {}
    for table, col in cur.fetchall():
        columns.setdefault(table, set()).add(col)
    for table, needed in [('trajectories', {'trip_id', 'geom'}),
                          ('trajectory_embeddings', {'trip_id', 'embedding'})]:
        if not needed.issubset(columns.get(table, set())):
            raise RuntimeError(f'{table} missing columns {needed - columns.get(table, set())}')


def prepare(conn, out, count, seed, rebuild):
    with conn.cursor() as c:
        source_columns(c)
        c.execute("SELECT to_regclass('skew_sample_membership'), to_regclass('skew_origin_cells')")
        if not all(c.fetchone()):
            raise RuntimeError('Run distribution_skew_setup.py --profile --sample first')
        c.execute("SELECT distribution, count(*) FROM skew_sample_membership GROUP BY distribution")
        available = dict(c.fetchall())
        if set(DISTRIBUTIONS) - set(available):
            raise RuntimeError(f'Missing samples: {set(DISTRIBUTIONS) - set(available)}')
        if len(set(available[d] for d in DISTRIBUTIONS)) != 1:
            raise RuntimeError('Distributions must have equal sample sizes')
        c.execute('''SELECT count(*) FROM (
            SELECT trip_id FROM skew_sample_membership
            GROUP BY trip_id HAVING count(DISTINCT distribution) = %s
        ) shared''', (len(DISTRIBUTIONS),))
        shared = c.fetchone()[0]
        if shared < count:
            raise RuntimeError(f'Only {shared} trip IDs occur in all five samples, '
                               f'but {count} shared queries were requested. '
                               'Use fewer queries or a common held-out query pool.')
        # Query stratification is based on original-corpus cell occupancy, not
        # density within any sampled distribution. All queries occur in all five.
        c.execute('''WITH shared AS (
          SELECT trip_id FROM skew_sample_membership GROUP BY trip_id
          HAVING count(DISTINCT distribution) = %s
        ), ranked AS (
          SELECT s.trip_id, o.cell_x, o.cell_y, n.n AS natural_cell_count,
                 ntile(3) OVER (ORDER BY n.n, s.trip_id) AS density_band
          FROM shared s JOIN skew_origin_cells o USING(trip_id)
          JOIN skew_cell_counts n USING(cell_x,cell_y)
        ), candidates AS (
          SELECT *, row_number() OVER (
            PARTITION BY density_band
            ORDER BY md5(trip_id::text || ':' || %s::text), trip_id) AS pick
          FROM ranked
        ) SELECT trip_id, cell_x, cell_y, natural_cell_count, density_band
          FROM candidates WHERE pick <= %s ORDER BY density_band, pick''',
          (len(DISTRIBUTIONS), seed, (count + 2) // 3))
        rows = c.fetchall()
        # Exactly count; if uneven bands, this is still deterministic.
        rows = rows[:count]
        if len(rows) != count:
            raise RuntimeError(f'Only {len(rows)} shared queries selected')
        with (out / 'shared_queries.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['trip_id', 'cell_x', 'cell_y', 'natural_cell_count', 'density_band'])
            w.writerows(rows)
        print(f'Selected {len(rows)} common queries from {shared} shared trajectories')
        conn.commit()

    with (out / 'index_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['distribution', 'rows', 'spatial_load_s', 'vector_load_s',
                         'gist_build_s', 'hnsw_build_s', 'spatial_heap_bytes',
                         'vector_heap_bytes', 'gist_index_bytes', 'hnsw_index_bytes'])
        for d in DISTRIBUTIONS:
            s = f'skew_spatial_{d}'
            v = f'skew_vector_{d}'
            gi = f'skew_gist_{d}'
            hi = f'skew_hnsw_{d}'
            with conn.cursor() as c:
                c.execute('SELECT to_regclass(%s), to_regclass(%s)', (s, v))
                exists = c.fetchone()
                if any(exists) and not rebuild:
                    if not all(exists):
                        raise RuntimeError(f'Only one table exists for {d}; use --rebuild')
                    print(f'{d}: tables already exist; use --rebuild to recreate')
                    continue
                print(f'{d}: building benchmark tables...', flush=True)
                c.execute(sql.SQL('DROP TABLE IF EXISTS {} CASCADE').format(ident(s)))
                c.execute(sql.SQL('DROP TABLE IF EXISTS {} CASCADE').format(ident(v)))
                t0 = time.perf_counter()
                c.execute(sql.SQL('''CREATE TABLE {} AS
                  SELECT t.trip_id, t.geom FROM trajectories t
                  JOIN skew_sample_membership m ON m.trip_id=t.trip_id
                  WHERE m.distribution=%s''').format(ident(s)), (d,))
                spatial_load = time.perf_counter() - t0
                t0 = time.perf_counter()
                c.execute(sql.SQL('''CREATE TABLE {} AS
                  SELECT e.trip_id, e.embedding FROM trajectory_embeddings e
                  JOIN skew_sample_membership m ON m.trip_id=e.trip_id
                  WHERE m.distribution=%s''').format(ident(v)), (d,))
                vector_load = time.perf_counter() - t0
                c.execute(sql.SQL('ALTER TABLE {} ADD PRIMARY KEY (trip_id)').format(ident(s)))
                c.execute(sql.SQL('ALTER TABLE {} ADD PRIMARY KEY (trip_id)').format(ident(v)))
                t0 = time.perf_counter()
                c.execute(sql.SQL('CREATE INDEX {} ON {} USING gist (geom)').format(ident(gi), ident(s)))
                gist_time = time.perf_counter() - t0
                t0 = time.perf_counter()
                c.execute(sql.SQL('''CREATE INDEX {} ON {} USING hnsw
                                   (embedding vector_cosine_ops)''').format(ident(hi), ident(v)))
                hnsw_time = time.perf_counter() - t0
                c.execute(sql.SQL('ANALYZE {}').format(ident(s)))
                c.execute(sql.SQL('ANALYZE {}').format(ident(v)))
                c.execute(sql.SQL('SELECT count(*) FROM {}').format(ident(s)))
                n = c.fetchone()[0]
                if n != available[d]:
                    raise RuntimeError(f'{d}: expected {available[d]} rows, got {n}')
                c.execute('''SELECT pg_relation_size(%s::regclass), pg_relation_size(%s::regclass),
                            pg_relation_size(%s::regclass), pg_relation_size(%s::regclass)''',
                          (s, v, gi, hi))
                sizes = c.fetchone()
                writer.writerow([d, n, spatial_load, vector_load, gist_time, hnsw_time, *sizes])
                f.flush()
            conn.commit()
            print(f'{d}: built {n:,} rows; GiST {gist_time:.2f}s; HNSW {hnsw_time:.2f}s', flush=True)


def benchmark(conn, out, repeats, budgets, radius):
    qpath = out / 'shared_queries.csv'
    if not qpath.exists():
        raise RuntimeError('Run --prepare first to generate shared_queries.csv')
    with qpath.open(newline='', encoding='utf-8') as f:
        queries = list(csv.DictReader(f))
    with (out / 'retrieval_timings.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['distribution', 'query_trip_id', 'density_band', 'method',
                    'budget', 'repeat', 'candidate_count', 'retrieval_seconds'])
        with (out / 'retrieval_candidates.csv').open('w', newline='', encoding='utf-8') as cf:
            cw = csv.writer(cf)
            cw.writerow(['distribution', 'query_trip_id', 'method', 'budget', 'repeat',
                         'rank', 'candidate_trip_id'])
            for d in DISTRIBUTIONS:
                s = ident(f'skew_spatial_{d}')
                v = ident(f'skew_vector_{d}')
                with conn.cursor() as c:
                    # pgvector 0.8+: iterative scans continue beyond ef_search.
                    # Without this, filtered ANN queries can return only ~99 rows.
                    c.execute('SET hnsw.ef_search = 100')
                    c.execute('SET hnsw.iterative_scan = strict_order')
                    c.execute('SET hnsw.max_scan_tuples = 200000')
                    c.execute('SET hnsw.scan_mem_multiplier = 4')
                    for q in queries:
                        qid = int(q['trip_id'])
                        c.execute(sql.SQL('''SELECT ST_AsEWKB(geom) FROM {} WHERE trip_id=%s''').format(s), (qid,))
                        geo = c.fetchone()
                        c.execute(sql.SQL('''SELECT embedding::text FROM {} WHERE trip_id=%s''').format(v), (qid,))
                        vec = c.fetchone()
                        if not geo or not vec:
                            raise RuntimeError(f'Query {qid} missing from {d}')
                        # EWKB bytea is passed as a bound parameter; ST_GeomFromEWKB
                        # reconstructs the original SRID without string interpolation.
                        geom, embedding = geo[0], vec[0]
                        methods = {
                            'spatial_only': (sql.SQL('''SELECT trip_id FROM {} WHERE trip_id <> %s
                                ORDER BY geom <-> ST_GeomFromEWKB(%s) LIMIT %s''').format(s),
                                (qid, geom)),
                            'vector_first': (sql.SQL('''SELECT trip_id FROM {} WHERE trip_id <> %s
                                ORDER BY embedding <=> %s::vector LIMIT %s''').format(v),
                                (qid, embedding)),
                            'spatial_first_hybrid': (sql.SQL('''SELECT v.trip_id FROM {} v
                                JOIN {} t USING(trip_id)
                                WHERE v.trip_id <> %s
                                AND ST_Intersects(t.geom, ST_Transform(
                                  ST_Expand(ST_Transform(ST_GeomFromEWKB(%s),32629),%s),4326))
                                ORDER BY v.embedding <=> %s::vector LIMIT %s''').format(v,s),
                                (qid, geom, radius, embedding)),
                            'hnsw_first_hybrid': (sql.SQL('''WITH nearest AS MATERIALIZED (
                                SELECT trip_id, embedding <=> %s::vector AS dist FROM {}
                                ORDER BY embedding <=> %s::vector LIMIT %s
                              ) SELECT n.trip_id FROM nearest n JOIN {} t USING(trip_id)
                              WHERE n.trip_id <> %s
                                AND ST_Intersects(t.geom, ST_Transform(
                                  ST_Expand(ST_Transform(ST_GeomFromEWKB(%s),32629),%s),4326))
                              ORDER BY n.dist LIMIT %s''').format(v,s),
                                (embedding, embedding, max(budgets)+1, qid, geom, radius)),
                        }
                        for budget in budgets:
                            for method, (stmt, params) in methods.items():
                                for rep in range(repeats):
                                    if method == 'hnsw_first_hybrid':
                                        # Fetch the HNSW prefix at requested budget, not max budget.
                                        par = (embedding, embedding, budget+1, qid, geom, radius, budget)
                                    else:
                                        par = params + (budget,)
                                    t0 = time.perf_counter()
                                    c.execute(stmt, par)
                                    ids = [r[0] for r in c.fetchall()]
                                    if len(ids) != len(set(ids)) or qid in ids or len(ids) > budget:
                                        raise RuntimeError(
                                            f'Invalid candidates: {d} {qid} {method} budget={budget}')
                                    if method == 'vector_first' and len(ids) < budget:
                                        print(f'WARNING: vector_first returned {len(ids)}/{budget} '
                                              f'for {d}, query {qid}; check EXPLAIN and HNSW scan limits',
                                              flush=True)
                                    elapsed = time.perf_counter() - t0
                                    w.writerow([d,qid,q['density_band'],method,budget,rep,len(ids),elapsed])
                                    cw.writerows((d,qid,method,budget,rep,i+1,tid) for i,tid in enumerate(ids))
                            f.flush(); cf.flush()
                        print(f'{d}: query {qid} complete',flush=True)
                conn.commit()
    print('Wrote retrieval_timings.csv and retrieval_candidates.csv')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--benchmark', action='store_true')
    p.add_argument('--rebuild', action='store_true', help='Drop and recreate existing skew benchmark tables')
    p.add_argument('--queries', type=int, default=12)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--budgets', type=int, nargs='+', default=[100,500,1000,5000])
    p.add_argument('--radius', type=float, default=500.0)
    p.add_argument('--output', type=Path, default=Path('skew_results'))
    a = p.parse_args()
    if not (a.prepare or a.benchmark):
        p.error('Choose --prepare and/or --benchmark')
    if a.queries < 1 or a.repeats < 1 or not a.budgets or min(a.budgets) < 1:
        p.error('Queries, repeats, and budgets must be positive')
    a.output.mkdir(parents=True, exist_ok=True)
    with connect() as conn:
        if a.prepare:
            prepare(conn,a.output,a.queries,a.seed,a.rebuild)
        if a.benchmark:
            benchmark(conn,a.output,a.repeats,a.budgets,a.radius)

if __name__ == '__main__':
    main()
