"""Streaming insertion + concurrent retrieval benchmark for skew trajectory tables.

Never changes source tables. Creates dedicated stream_spatial_<distribution> and
stream_vector_<distribution> tables. Requires psycopg2-binary.

Example:
 python main/distribution/distribution_skew_streaming.py --distribution natural --rate 100 --duration 300 --workers 2 --budget 100

Use --reset to recreate streaming tables from the original 100K snapshot.
Without --reset, the script refuses to reuse existing test tables to avoid
accidental contamination across runs. Uses source trajectories not already in
that distribution; embedding inference is deliberately excluded.
"""
import argparse
import csv
import os
import queue
import random
import statistics
import threading
import time
from pathlib import Path
from psycopg2 import connect as pgconnect, sql
from psycopg2.extras import execute_values

DISTRIBUTIONS = ('natural', 'uniform', 'hotspot', 'clustered', 'long_tail')
METHODS = ('spatial_only', 'vector_first', 'spatial_first_hybrid', 'hnsw_first_hybrid')

def connect():
    return pgconnect(host=os.getenv('PGHOST', 'localhost'), port=int(os.getenv('PGPORT', '5432')),
                     dbname=os.getenv('PGDATABASE', 'trajectories'), user=os.getenv('PGUSER', 'rq1'),
                     password=os.environ['PGPASSWORD'])

def tables(d):
    return 'stream_spatial_'+d, 'stream_vector_'+d

def setup(d, reset):
    s,v = tables(d)
    with connect() as conn, conn.cursor() as c:
        c.execute('SELECT to_regclass(%s),to_regclass(%s)', (s,v))
        exists = c.fetchone()
        if any(exists) and not reset:
            raise RuntimeError('Streaming tables already exist. Use --reset to recreate them (only stream_* tables).')
        c.execute(sql.SQL('DROP TABLE IF EXISTS {}').format(sql.Identifier(v)))
        c.execute(sql.SQL('DROP TABLE IF EXISTS {}').format(sql.Identifier(s)))
        c.execute(sql.SQL('CREATE TABLE {} AS SELECT * FROM {}').format(sql.Identifier(s),sql.Identifier('skew_spatial_'+d)))
        c.execute(sql.SQL('CREATE TABLE {} AS SELECT * FROM {}').format(sql.Identifier(v),sql.Identifier('skew_vector_'+d)))
        for t in (s,v):
            c.execute(sql.SQL('ALTER TABLE {} ADD PRIMARY KEY(trip_id)').format(sql.Identifier(t)))
        c.execute(sql.SQL('CREATE INDEX {} ON {} USING gist(geom)').format(sql.Identifier('stream_gist_'+d),sql.Identifier(s)))
        c.execute(sql.SQL('CREATE INDEX {} ON {} USING hnsw(embedding vector_cosine_ops)').format(sql.Identifier('stream_hnsw_'+d),sql.Identifier(v)))
        for t in (s,v): c.execute(sql.SQL('ANALYZE {}').format(sql.Identifier(t)))
    print('Created separate streaming tables for',d,flush=True)

def sizes(conn,d):
    s,v=tables(d)
    with conn.cursor() as c:
        c.execute('SELECT pg_relation_size(%s::regclass),pg_relation_size(%s::regclass),pg_relation_size(%s::regclass),pg_relation_size(%s::regclass)',
                  (s,v,'stream_gist_'+d,'stream_hnsw_'+d))
        return c.fetchone()

def source_rows(conn,d,limit):
    """Fetch eligible unused rows once, before the timed experiment."""
    s,_=tables(d)
    with conn.cursor() as c:
        c.execute(sql.SQL('''SELECT t.trip_id, ST_AsEWKB(t.geom), e.embedding::text
            FROM trajectories t JOIN trajectory_embeddings e USING(trip_id)
            WHERE NOT EXISTS (SELECT 1 FROM {} x WHERE x.trip_id=t.trip_id)
            ORDER BY t.trip_id LIMIT %s''').format(sql.Identifier(s)),(limit,))
        return [(int(tid),bytes(geom),embedding) for tid,geom,embedding in c.fetchall()]

def read_queries(path):
    with path.open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
    if not rows: raise ValueError('No queries in '+str(path))
    return [int(x['trip_id']) for x in rows]

def query_params(conn,d,query_ids):
    s,v=tables(d); result=[]
    with conn.cursor() as c:
        for tid in query_ids:
            c.execute(sql.SQL('SELECT ST_AsEWKB(geom) FROM {} WHERE trip_id=%s').format(sql.Identifier(s)),(tid,))
            a=c.fetchone()
            c.execute(sql.SQL('SELECT embedding::text FROM {} WHERE trip_id=%s').format(sql.Identifier(v)),(tid,))
            b=c.fetchone()
            if a is None or b is None: raise ValueError(f'Query {tid} missing from {d}')
            result.append((tid,bytes(a[0]),b[0]))
    return result

def run_query(cur,d,method,q,budget,radius):
    s,v=map(sql.Identifier,tables(d)); tid,geom,emb=q
    if method=='spatial_only':
        stmt=sql.SQL('SELECT trip_id FROM {} WHERE trip_id<>%s ORDER BY geom <-> ST_GeomFromEWKB(%s) LIMIT %s').format(s)
        params=(tid,geom,budget)
    elif method=='vector_first':
        stmt=sql.SQL('SELECT trip_id FROM {} WHERE trip_id<>%s ORDER BY embedding <=> %s::vector LIMIT %s').format(v)
        params=(tid,emb,budget)
    elif method=='spatial_first_hybrid':
        stmt=sql.SQL('''SELECT v.trip_id FROM {} v JOIN {} t USING(trip_id)
           WHERE v.trip_id<>%s AND ST_Intersects(t.geom, ST_Transform(
             ST_Expand(ST_Transform(ST_GeomFromEWKB(%s),32629),%s),4326))
           ORDER BY v.embedding <=> %s::vector LIMIT %s''').format(v,s)
        params=(tid,geom,radius,emb,budget)
    else:
        stmt=sql.SQL('''WITH nearest AS MATERIALIZED (
           SELECT trip_id, embedding <=> %s::vector AS dist FROM {}
           ORDER BY embedding <=> %s::vector LIMIT %s)
           SELECT n.trip_id FROM nearest n JOIN {} t USING(trip_id)
           WHERE n.trip_id<>%s AND ST_Intersects(t.geom, ST_Transform(
             ST_Expand(ST_Transform(ST_GeomFromEWKB(%s),32629),%s),4326))
           ORDER BY n.dist LIMIT %s''').format(v,s)
        params=(emb,emb,budget+1,tid,geom,radius,budget)
    cur.execute(stmt,params)
    return len(cur.fetchall())

def percentile(vals,p):
    if not vals:return float('nan')
    vals=sorted(vals); x=(len(vals)-1)*p/100; i=int(x); j=min(i+1,len(vals)-1)
    return vals[i]+(vals[j]-vals[i])*(x-i)

def worker(d,queries,methods,budget,radius,stop,measurements,errors,worker_id):
    rng=random.Random(42+worker_id)
    try:
        with connect() as conn:
            conn.autocommit=True
            with conn.cursor() as c:
                c.execute('SET hnsw.ef_search=100')
                c.execute('SET hnsw.iterative_scan=strict_order')
                c.execute('SET hnsw.max_scan_tuples=200000')
                c.execute('SET hnsw.scan_mem_multiplier=4')
                while not stop.is_set():
                    q=rng.choice(queries); method=rng.choice(methods)
                    start=time.perf_counter()
                    count=run_query(c,d,method,q,budget,radius)
                    measurements.put((time.time(),worker_id,method,q[0],count,(time.perf_counter()-start)*1000))
    except Exception as exc:
        errors.put(('query worker',worker_id,repr(exc)));stop.set()

def ingest(d,rows,rate,duration,batch,stop,measurements,errors):
    s,v=map(sql.Identifier,tables(d)); start=time.perf_counter(); i=0
    try:
        with connect() as conn:
            while not stop.is_set() and time.perf_counter()-start<duration and i<len(rows):
                elapsed=time.perf_counter()-start
                allowed=min(len(rows),int((elapsed+0.05)*rate))
                if i>=allowed:
                    time.sleep(min(0.02,max(0,(i+1)/rate-elapsed)));continue
                n=min(batch,allowed-i); chunk=rows[i:i+n]
                t0=time.perf_counter()
                with conn.cursor() as c:
                    execute_values(c,sql.SQL('INSERT INTO {}(trip_id,geom) VALUES %s').format(s).as_string(conn),
                                   [(tid,geom) for tid,geom,_ in chunk],template='(%s,ST_GeomFromEWKB(%s))',page_size=batch)
                    execute_values(c,sql.SQL('INSERT INTO {}(trip_id,embedding) VALUES %s').format(v).as_string(conn),
                                   [(tid,emb) for tid,_,emb in chunk],template='(%s,%s::vector)',page_size=batch)
                conn.commit()  # Both tables are visible atomically to readers.
                i+=n
                measurements.put((time.time(),n,(time.perf_counter()-t0)*1000))
    except Exception as exc:
        errors.put(('ingestion',0,repr(exc)));stop.set()
    finally:stop.set()

def save_csv(path,header,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--distribution',choices=DISTRIBUTIONS,default='natural')
    p.add_argument('--rate',type=float,default=100)
    p.add_argument('--duration',type=int,default=300)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--budget',type=int,default=100)
    p.add_argument('--radius',type=float,default=500)
    p.add_argument('--batch',type=int,default=25)
    p.add_argument('--baseline-seconds',type=float,default=10)
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    p.add_argument('--queries',type=Path,default=Path('skew_results/shared_queries.csv'))
    p.add_argument('--output',type=Path,default=Path('skew_results/streaming'))
    p.add_argument('--reset',action='store_true',help='Required when streaming tables already exist; deletes only stream_* tables')
    a=p.parse_args()
    if min(a.rate,a.duration,a.workers,a.budget,a.batch,a.radius)<=0:p.error('Rate, duration, workers, budget, batch and radius must be positive')
    a.output.mkdir(parents=True,exist_ok=True)
    setup(a.distribution,a.reset)
    with connect() as conn:
        query_data=query_params(conn,a.distribution,read_queries(a.queries))
        before=sizes(conn,a.distribution)
        needed=int(a.rate*a.duration)+a.batch
        print('Loading up to',needed,'unused source trajectories (not timed)...',flush=True)
        rows=source_rows(conn,a.distribution,needed)
    if len(rows)<int(a.rate*a.duration):
        print(f'WARNING: only {len(rows):,} eligible unused rows; stream may finish early',flush=True)
    if not rows:raise RuntimeError('No unused source trajectories available')
    baseline=[]
    if a.baseline_seconds>0:
        baseq=queue.SimpleQueue();baseerr=queue.SimpleQueue();basestop=threading.Event()
        bt=[threading.Thread(target=worker,args=(a.distribution,query_data,a.methods,a.budget,a.radius,basestop,baseq,baseerr,j),daemon=True) for j in range(a.workers)]
        for t in bt:t.start()
        time.sleep(a.baseline_seconds)
        basestop.set()
        for t in bt:t.join(timeout=15)
        while not baseq.empty():baseline.append(baseq.get())
        if not baseerr.empty():raise RuntimeError('Baseline query failed: '+repr(baseerr.get()))
        print(f'Baseline: {len(baseline)} queries in {a.baseline_seconds:g}s',flush=True)
    qmeasure=queue.SimpleQueue();imeasure=queue.SimpleQueue();errors=queue.SimpleQueue();stop=threading.Event()
    threads=[threading.Thread(target=worker,args=(a.distribution,query_data,a.methods,a.budget,a.radius,stop,qmeasure,errors,j),daemon=True) for j in range(a.workers)]
    for t in threads:t.start()
    t0=time.perf_counter()
    ingest(a.distribution,rows,a.rate,a.duration,a.batch,stop,imeasure,errors)
    for t in threads:t.join(timeout=15)
    wall=time.perf_counter()-t0
    qs=[];ins=[]
    while not qmeasure.empty():qs.append(qmeasure.get())
    while not imeasure.empty():ins.append(imeasure.get())
    with connect() as conn:after=sizes(conn,a.distribution)
    failures=[]
    while not errors.empty():failures.append(errors.get())
    suffix=f'{a.distribution}_r{a.rate:g}_b{a.budget}'
    save_csv(a.output/f'baseline_queries_{suffix}.csv',['timestamp','worker','method','query_trip_id','candidate_count','latency_ms'],baseline)
    save_csv(a.output/f'queries_{suffix}.csv',['timestamp','worker','method','query_trip_id','candidate_count','latency_ms'],qs)
    save_csv(a.output/f'ingestion_{suffix}.csv',['timestamp','inserted','batch_commit_ms'],ins)
    total=sum(x[1] for x in ins)
    summaries=[]
    for method in a.methods:
        vals=[x[5] for x in qs if x[2]==method]
        summaries.append([method,len(vals),percentile(vals,50),percentile(vals,95),percentile(vals,99)])
    base_summaries=[]
    for method in a.methods:
        vals=[x[5] for x in baseline if x[2]==method]
        base_summaries.append(['baseline',method,len(vals),percentile(vals,50),percentile(vals,95),percentile(vals,99)])
    save_csv(a.output/f'latency_summary_{suffix}.csv',['phase','method','queries','p50_ms','p95_ms','p99_ms'],base_summaries+[['streaming']+x for x in summaries])
    save_csv(a.output/f'run_summary_{suffix}.csv',
        ['distribution','rate_target_per_s','duration_target_s','wall_s','inserted','achieved_insert_per_s','query_count','spatial_heap_delta_bytes','vector_heap_delta_bytes','gist_delta_bytes','hnsw_delta_bytes','errors'],
        [[a.distribution,a.rate,a.duration,wall,total,total/wall,len(qs),*[y-x for x,y in zip(before,after)],repr(failures)]])
    print(f'Inserted {total:,} trajectories in {wall:.1f}s ({total/wall:.1f}/s); {len(qs):,} concurrent queries')
    for row in summaries:print(f'{row[0]}: n={row[1]}, p50={row[2]:.2f}ms, p95={row[3]:.2f}ms, p99={row[4]:.2f}ms')
    if failures:raise RuntimeError(f'Benchmark failed: {failures}')
    print('Results:',a.output.resolve())

if __name__=='__main__':main()
