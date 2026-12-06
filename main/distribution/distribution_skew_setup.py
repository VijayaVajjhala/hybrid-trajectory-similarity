"""Profile Porto origin-cell skew and create reproducible 100K benchmark memberships.

Requires psycopg2-binary, numpy. Source tables are never modified.

Usage:
 python distribution_skew_setup.py --profile
 python distribution_skew_setup.py --sample --size 100000 --seed 2026

Connection: PGHOST, PGPORT (default 5433), PGDATABASE, PGUSER, PGPASSWORD.
The sample uses trajectories with a matching trajectory_embeddings row.
"""
import argparse
import csv
import os
from pathlib import Path
import numpy as np
import psycopg2
from psycopg2 import sql


def connect():
    return psycopg2.connect(host=os.getenv('PGHOST','127.0.0.1'), port=int(os.getenv('PGPORT','5432')),
                            dbname=os.getenv('PGDATABASE','trajectories'), user=os.getenv('PGUSER','rq1'),
                            password=os.environ['PGPASSWORD'])


def profile(conn, output):
    with conn.cursor() as c:
        c.execute('SELECT ST_SRID(geom), ST_GeometryType(geom) FROM trajectories WHERE geom IS NOT NULL LIMIT 1')
        row=c.fetchone()
        if not row: raise RuntimeError('No valid source geometries')
        srid, kind=row
        if srid <= 0: raise RuntimeError('Source geometry must have a known SRID')
        if kind not in ('ST_LineString','ST_MultiLineString'):
            raise RuntimeError(f'Expected line geometry, got {kind}')
        print(f'Source SRID={srid}, geometry={kind}; generating 1-km grid in EPSG:32629')
        c.execute('DROP TABLE IF EXISTS skew_origin_cells')
        c.execute('''CREATE TABLE skew_origin_cells AS
            SELECT t.trip_id,
              floor(ST_X(p.origin) / 1000)::integer AS cell_x,
              floor(ST_Y(p.origin) / 1000)::integer AS cell_y
            FROM trajectories t
            JOIN trajectory_embeddings v ON v.trip_id=t.trip_id
            CROSS JOIN LATERAL (
                SELECT ST_Transform(ST_StartPoint(ST_LineMerge(t.geom)), 32629) AS origin
            ) p
            WHERE t.geom IS NOT NULL AND NOT ST_IsEmpty(t.geom)
              AND ST_GeometryType(t.geom) IN ('ST_LineString','ST_MultiLineString')
        ''')
        c.execute('ALTER TABLE skew_origin_cells ADD PRIMARY KEY (trip_id)')
        c.execute('CREATE INDEX skew_origin_cell_xy ON skew_origin_cells (cell_x,cell_y)')
        c.execute('ANALYZE skew_origin_cells')
        c.execute('DROP TABLE IF EXISTS skew_cell_counts')
        c.execute('''CREATE TABLE skew_cell_counts AS
                     SELECT cell_x, cell_y, count(*)::bigint AS n
                     FROM skew_origin_cells GROUP BY 1,2''')
        c.execute('CREATE UNIQUE INDEX skew_cell_counts_xy ON skew_cell_counts (cell_x,cell_y)')
        c.execute('ANALYZE skew_cell_counts')
        c.execute('SELECT n FROM skew_cell_counts ORDER BY n')
        counts=np.array([r[0] for r in c.fetchall()],dtype=np.float64)
        if not len(counts): raise RuntimeError('No eligible trajectories')
        n=len(counts); total=counts.sum()
        gini=(2*np.sum(np.arange(1,n+1)*counts)/(n*total))-(n+1)/n
        top=max(1,int(np.ceil(.2*n)))
        top_share=float(counts[-top:].sum()/total)
        with (output/'distribution_profile.csv').open('w',newline='') as f:
            w=csv.writer(f); w.writerow(['eligible_trajectories','occupied_cells','mean_per_cell','median_per_cell','max_per_cell','gini_occupied','top_20pct_cell_share'])
            w.writerow([int(total),n,float(counts.mean()),float(np.median(counts)),int(counts.max()),float(gini),top_share])
            with open(output / "cell_counts.csv", "w", newline="", encoding="utf-8") as f:
                c.copy_expert(
                    """
                    COPY (
                        SELECT cell_x, cell_y, n
                        FROM skew_cell_counts
                        ORDER BY n DESC
                    ) TO STDOUT WITH CSV HEADER
                    """,
                    f
                )
        print(f'Eligible={int(total):,}; occupied cells={n:,}; Gini={gini:.4f}; top-20% cell share={top_share:.3f}')
    conn.commit()


def sample(conn, size, seed, output):
    with conn.cursor() as c:
        c.execute("SELECT to_regclass('skew_origin_cells'), to_regclass('skew_cell_counts')")
        if not all(c.fetchone()): raise RuntimeError('Run --profile first')
        c.execute('SELECT count(*) FROM skew_origin_cells')
        total=c.fetchone()[0]
        if size>total: raise ValueError(f'Requested {size} but only {total} eligible')
        # Define distributions through relative per-cell sampling weights.
        # Uniform: each occupied cell has equal *total* weight.
        # Hotspot: top 20% densest cells receive 80% of the total weight.
        # Clustered: top 5 populated cells receive 90% of total weight.
        # Long-tail: cell mass proportional to rank^-1 (rank 1 is most populated).
        # Natural: all trajectories equally likely.
        methods={
          'natural':'1.0',
          'uniform':'1.0 / n',
          'hotspot':'(CASE WHEN rank_desc <= greatest(1,ceil(0.2 * cells)::integer) THEN 0.8 / greatest(1,ceil(0.2 * cells)::integer) ELSE 0.2 / greatest(1,cells-greatest(1,ceil(0.2*cells)::integer)) END) / n',
          'clustered':'(CASE WHEN rank_desc <= least(5,cells) THEN 0.9 / least(5,cells) ELSE 0.1 / greatest(1,cells-least(5,cells)) END) / n',
          'long_tail':'(1.0 / rank_desc) / n',
        }
        c.execute('''CREATE TABLE IF NOT EXISTS skew_sample_membership (
                     distribution text NOT NULL, trip_id bigint NOT NULL,
                     PRIMARY KEY (distribution,trip_id))''')
        for name,weight in methods.items():
            print('Sampling',name,flush=True)
            c.execute('DELETE FROM skew_sample_membership WHERE distribution=%s',(name,))
            # Exponential race: -log(U)/weight, deterministic U from md5.
            # This samples without replacement with probability proportional to weights.
            # Restrict U away from 0 to avoid log(0).
            query=f'''
              WITH cells AS (
                SELECT cell_x,cell_y,n,
                  row_number() OVER (ORDER BY n DESC,cell_x,cell_y) AS rank_desc,
                  count(*) OVER () AS cells
                FROM skew_cell_counts
              ), weighted AS (
                SELECT o.trip_id, ({weight}) AS weight
                FROM skew_origin_cells o
                JOIN cells c USING(cell_x,cell_y)
              ), scores AS (
                SELECT trip_id,
                 -ln(greatest(1e-12,
                     (('x' || substr(md5(trip_id::text || ':' || %s::text || ':' || %s),1,15))::bit(60)::bigint + 0.5)
                     / 1152921504606846976.0)) / weight AS score
                FROM weighted
              )
              INSERT INTO skew_sample_membership(distribution,trip_id)
              SELECT %s, trip_id FROM scores ORDER BY score,trip_id LIMIT %s
            '''
            c.execute(query,(seed,name,name,size))
            c.execute('SELECT count(*) FROM skew_sample_membership WHERE distribution=%s',(name,))
            count=c.fetchone()[0]
            if count!=size: raise RuntimeError(f'{name}: expected {size}, got {count}')
            conn.commit()
        # Evaluate actual sample distributions, not merely intended weights.
        c.execute('''SELECT s.distribution, o.cell_x,o.cell_y,count(*) AS n
                     FROM skew_sample_membership s JOIN skew_origin_cells o USING(trip_id)
                     GROUP BY 1,2,3 ORDER BY 1,4''')
        rows=c.fetchall()
        with (output/'sample_cell_counts.csv').open('w',newline='') as f:
            w=csv.writer(f); w.writerow(['distribution','cell_x','cell_y','n']); w.writerows(rows)
        with (output/'sample_skew_summary.csv').open('w',newline='') as f:
            w=csv.writer(f); w.writerow(['distribution','sample_size','occupied_cells','gini_occupied','top_20pct_cell_share','max_cell_count'])
            for name in methods:
                arr=np.array(sorted([r[3] for r in rows if r[0]==name]),dtype=np.float64)
                nc=len(arr); nt=arr.sum(); g=(2*np.sum(np.arange(1,nc+1)*arr)/(nc*nt))-(nc+1)/nc
                k=max(1,int(np.ceil(.2*nc)))
                w.writerow([name,int(nt),nc,float(g),float(arr[-k:].sum()/nt),int(arr.max())])
        print('Saved membership table skew_sample_membership and sample_skew_summary.csv')
    conn.commit()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--profile',action='store_true');p.add_argument('--sample',action='store_true')
    p.add_argument('--size',type=int,default=100000);p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--output',default='skew_results')
    a=p.parse_args()
    if not (a.profile or a.sample): p.error('Choose --profile and/or --sample')
    output=Path(a.output);output.mkdir(parents=True,exist_ok=True)
    with connect() as conn:
        if a.profile: profile(conn,output)
        if a.sample: sample(conn,a.size,a.seed,output)

if __name__=='__main__': main()
