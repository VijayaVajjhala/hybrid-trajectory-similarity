"""Exact Top-k and reranked Recall@k for the five distribution-skew samples.

Dependencies: pip install numpy numba shapely psycopg2-binary
Use the same --output directory as distribution_skew_benchmark.py.

Ground truth exhaustively evaluates all 100K members per query/distribution; it
is deliberately NOT spatially filtered. This can take hours for all metrics.
"""
import argparse
import csv
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import psycopg2
from numba import njit
from psycopg2 import sql
from shapely import wkb

DISTRIBUTIONS = ('natural', 'uniform', 'hotspot', 'clustered', 'long_tail')
METRICS = ('lsed', 'dtw', 'edr', 'lcss', 'dfd')

@njit(cache=True)
def dist(a, b):
    x = a[0]-b[0]; y = a[1]-b[1]
    return (x*x+y*y)**0.5

@njit(cache=True)
def dtw(a,b):
    n,m=len(a),len(b)
    prev=np.full(m+1,np.inf); cur=np.full(m+1,np.inf); prev[0]=0.
    for i in range(1,n+1):
        cur[0]=np.inf
        for j in range(1,m+1):
            cur[j]=dist(a[i-1],b[j-1])+min(prev[j],cur[j-1],prev[j-1])
        prev,cur=cur,prev
    return prev[m]

@njit(cache=True)
def dfd(a,b):
    n,m=len(a),len(b)
    prev=np.empty(m); cur=np.empty(m)
    for i in range(n):
        for j in range(m):
            d=dist(a[i],b[j])
            if i==0 and j==0: cur[j]=d
            elif i==0: cur[j]=max(cur[j-1],d)
            elif j==0: cur[j]=max(prev[j],d)
            else: cur[j]=max(min(prev[j],prev[j-1],cur[j-1]),d)
        prev,cur=cur,prev
    return prev[m-1]

@njit(cache=True)
def edr(a,b,eps):
    n,m=len(a),len(b)
    prev=np.arange(m+1,dtype=np.int32); cur=np.empty(m+1,dtype=np.int32)
    for i in range(1,n+1):
        cur[0]=i
        for j in range(1,m+1):
            sub=0 if dist(a[i-1],b[j-1])<=eps else 1
            cur[j]=min(prev[j]+1,cur[j-1]+1,prev[j-1]+sub)
        prev,cur=cur,prev
    return float(prev[m])

@njit(cache=True)
def lcss(a,b,eps):
    n,m=len(a),len(b)
    prev=np.zeros(m+1,dtype=np.int32); cur=np.zeros(m+1,dtype=np.int32)
    for i in range(1,n+1):
        cur[0]=0
        for j in range(1,m+1):
            if dist(a[i-1],b[j-1])<=eps: cur[j]=prev[j-1]+1
            else: cur[j]=max(prev[j],cur[j-1])
        prev,cur=cur,prev
    return float(prev[m])/min(n,m)

@njit(cache=True)
def lsed(a,b):
    """Lockstep Euclidean distance after linear interpolation to max length.

    This is an explicit operational definition: replace if your existing LSED
    implementation uses a different alignment or normalization.
    """
    n,m=len(a),len(b); length=max(n,m); total=0.
    for i in range(length):
        u=0. if length==1 else i/(length-1)
        pa=u*(n-1); pb=u*(m-1)
        ia=int(pa); ib=int(pb)
        ja=min(ia+1,n-1); jb=min(ib+1,m-1)
        ta=pa-ia; tb=pb-ib
        ax=a[ia,0]*(1-ta)+a[ja,0]*ta
        ay=a[ia,1]*(1-ta)+a[ja,1]*ta
        bx=b[ib,0]*(1-tb)+b[jb,0]*tb
        by=b[ib,1]*(1-tb)+b[jb,1]*tb
        total+=((ax-bx)**2+(ay-by)**2)**0.5
    return total

FUNCTIONS={'lsed':lsed,'dtw':dtw,'edr':edr,'lcss':lcss,'dfd':dfd}

def score(metric,a,b,epsilon):
    fn=FUNCTIONS[metric]
    return float(fn(a,b,epsilon) if metric in ('edr','lcss') else fn(a,b))

def rank_key(metric,value,tid):
    return (-value if metric=='lcss' else value,tid)

def connect():
    return psycopg2.connect(host=os.getenv('PGHOST','localhost'),port=int(os.getenv('PGPORT','5432')),
                            dbname=os.getenv('PGDATABASE','trajectories'),user=os.getenv('PGUSER','rq1'),
                            password=os.environ['PGPASSWORD'])

def read_queries(path):
    with path.open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    if not rows or len({int(x['trip_id']) for x in rows})!=len(rows):
        raise ValueError('Missing or duplicate shared queries')
    return rows

def load_distribution(conn, distribution):
    table=sql.Identifier('skew_spatial_'+distribution)
    ids=[]; trajectories=[]
    # One query per distribution, stream WKB instead of repeated database lookups.
    with conn.cursor(name='skew_stream_'+distribution) as cur:
        cur.itersize=1000
        cur.execute(sql.SQL('SELECT trip_id, ST_AsBinary(ST_Transform(geom,32629)) FROM {} ORDER BY trip_id').format(table))
        for tid, geom in cur:
            shape=wkb.loads(bytes(geom))
            if shape.geom_type!='LineString':
                raise ValueError(f'Unexpected geometry for trip {tid}: {shape.geom_type}')
            xy=np.ascontiguousarray(np.asarray(shape.coords,dtype=np.float64)[:,:2])
            if not len(xy) or not np.isfinite(xy).all():
                raise ValueError(f'Invalid trajectory: {tid}')
            ids.append(int(tid)); trajectories.append(xy)
    if len(ids)!=100000 or len(set(ids))!=len(ids):
        raise ValueError(f'{distribution}: expected 100000 distinct rows; got {len(ids)}')
    return ids,trajectories,{tid:i for i,tid in enumerate(ids)}

def warmup(epsilon):
    a=np.array([[0.,0.],[1.,1.]],dtype=np.float64)
    for metric in METRICS: score(metric,a,a,epsilon)

def write_csv(path,fields,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def ground_truth(conn,out,queries,metrics,k,epsilon,distributions):
    fields=['distribution','query_trip_id','density_band','metric','rank','neighbor_trip_id','score','exhaustive_seconds','corpus_size']
    gtpath=out/'skew_ground_truth_top10.csv'
    completed=set()
    if gtpath.exists():
        with gtpath.open(newline='',encoding='utf-8') as f:
            rows=list(csv.DictReader(f))
        grouped=defaultdict(list)
        for r in rows: grouped[(r['distribution'],int(r['query_trip_id']),r['metric'])].append(r)
        completed={key for key,rs in grouped.items() if len(rs)==k and {int(r['rank']) for r in rs}==set(range(1,k+1))}
        print(f'Resuming: {len(completed)} completed query/metric pairs',flush=True)
    else:
        with gtpath.open('w',newline='',encoding='utf-8') as f:
            csv.writer(f).writerow(fields)
    for d in distributions:
        needed=[(q,m) for q in queries for m in metrics if (d,int(q['trip_id']),m) not in completed]
        if not needed: continue
        ids,trajs,idx=load_distribution(conn,d)
        print(f'{d}: loaded {len(ids):,} trajectories',flush=True)
        for q in queries:
            qid=int(q['trip_id'])
            if qid not in idx: raise ValueError(f'{d}: missing query {qid}')
            a=trajs[idx[qid]]
            for metric in metrics:
                if (d,qid,metric) in completed: continue
                t0=time.perf_counter(); pairs=[]
                # Keep only k best without storing 100k score rows.
                import heapq
                heap=[]
                for tid,b in zip(ids,trajs):
                    if tid==qid: continue
                    value=score(metric,a,b,epsilon)
                    if not np.isfinite(value): raise ValueError(f'Nonfinite {metric}: {qid}, {tid}')
                    key=rank_key(metric,value,tid)
                    # Heap root is worst: invert both fields of ascending rank key.
                    inv=(-key[0],-key[1])
                    if len(heap)<k: heapq.heappush(heap,(inv,tid,value))
                    elif inv>heap[0][0]: heapq.heapreplace(heap,(inv,tid,value))
                elapsed=time.perf_counter()-t0
                ordered=sorted(((tid,v) for _,tid,v in heap),key=lambda x:rank_key(metric,x[1],x[0]))
                rows=[dict(distribution=d,query_trip_id=qid,density_band=q['density_band'],metric=metric,
                           rank=i,neighbor_trip_id=tid,score=value,exhaustive_seconds=elapsed,corpus_size=len(ids))
                      for i,(tid,value) in enumerate(ordered,1)]
                with gtpath.open('a',newline='',encoding='utf-8') as f:
                    w=csv.DictWriter(f,fieldnames=fields); w.writerows(rows)
                print(f'{d} query={qid} metric={metric}: {elapsed:.1f}s',flush=True)

def evaluate(conn,out,queries,metrics,k,epsilon,distributions):
    gtpath=out/'skew_ground_truth_top10.csv'
    cpath=out/'retrieval_candidates.csv'; tpath=out/'retrieval_timings.csv'
    if not all(p.exists() for p in (gtpath,cpath,tpath)):
        raise FileNotFoundError('Need ground truth, retrieval_candidates.csv and retrieval_timings.csv')
    truth=defaultdict(list)
    with gtpath.open(newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f): truth[(r['distribution'],int(r['query_trip_id']),r['metric'])].append(int(r['neighbor_trip_id']))
    for d in distributions:
        for q in queries:
            for m in metrics:
                if len(truth[(d,int(q['trip_id']),m)])!=k: raise ValueError(f'Missing/incomplete ground truth: {d}, {q["trip_id"]}, {m}')
    # Candidate sets from repeat=0 (retrieval IDs are expected deterministic across repeats).
    candidates=defaultdict(list)
    with cpath.open(newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['distribution'] in distributions and int(r['repeat'])==0:
                key=(r['distribution'],int(r['query_trip_id']),r['method'],int(r['budget']))
                candidates[key].append(int(r['candidate_trip_id']))
    timings=defaultdict(list)
    with tpath.open(newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['distribution'] in distributions:
                key=(r['distribution'],int(r['query_trip_id']),r['method'],int(r['budget']))
                timings[key].append((int(r['repeat']),float(r['retrieval_seconds'])))
    keys=sorted(timings)
    fields=['distribution','query_trip_id','density_band','metric','method','budget','candidate_count',
            'recall_at_k','rerank_seconds','retrieval_median_warm_seconds','end_to_end_estimated_seconds']
    rows=[]
    qbands={int(q['trip_id']):q['density_band'] for q in queries}
    for d in distributions:
        dkeys=[key for key in keys if key[0]==d]
        if not dkeys: raise ValueError(f'No retrieval timings for {d}')
        ids,trajs,idx=load_distribution(conn,d)
        for q in queries:
            qid=int(q['trip_id']); a=trajs[idx[qid]]
            qkeys=[key for key in dkeys if key[1]==qid]
            # Score each unique candidate once per metric, then benchmark reranking
            # per method/budget separately for transparent end-to-end estimates.
            unique=set()
            for key in qkeys:
                values=candidates.get(key,[])
                if len(values)!=len(set(values)) or qid in values:
                    raise ValueError(f'Duplicate or self candidate: {key}')
                if len(values)>key[3]: raise ValueError(f'Budget exceeded: {key}')
                unique.update(values)
            for m in metrics:
                scores={}
                for tid in unique:
                    if tid not in idx: raise ValueError(f'Candidate outside {d}: {tid}')
                    scores[tid]=score(m,a,trajs[idx[tid]],epsilon)
                gt=set(truth[(d,qid,m)])
                for key in qkeys:
                    vals=candidates.get(key,[])
                    t0=time.perf_counter()
                    ranked=sorted(vals,key=lambda tid:rank_key(m,scores[tid],tid))[:k]
                    sort_elapsed=time.perf_counter()-t0
                    # Time the exact similarity scoring independently for this candidate set.
                    t0=time.perf_counter()
                    for tid in vals: score(m,a,trajs[idx[tid]],epsilon)
                    rerank_elapsed=time.perf_counter()-t0+sort_elapsed
                    ts=timings[key]
                    warm=[t for rep,t in ts if rep>0] or [t for _,t in ts]
                    med=float(np.median(warm))
                    rows.append(dict(distribution=d,query_trip_id=qid,density_band=qbands[qid],metric=m,
                        method=key[2],budget=key[3],candidate_count=len(vals),
                        recall_at_k=len(gt.intersection(ranked))/k,rerank_seconds=rerank_elapsed,
                        retrieval_median_warm_seconds=med,end_to_end_estimated_seconds=med+rerank_elapsed))
                print(f'{d} query={qid} metric={m} evaluated',flush=True)
        # Save after each distribution so long runs can recover completed results.
        write_csv(out/'skew_accuracy_per_query.csv',fields,rows)
    summary=[]
    grouped=defaultdict(list)
    for r in rows: grouped[(r['distribution'],r['metric'],r['method'],r['budget'])].append(r)
    for (d,m,method,budget),items in sorted(grouped.items()):
        summary.append(dict(distribution=d,metric=m,method=method,budget=budget,queries=len(items),
            mean_recall_at_k=float(np.mean([x['recall_at_k'] for x in items])),
            median_candidates=float(np.median([x['candidate_count'] for x in items])),
            median_retrieval_ms=float(np.median([x['retrieval_median_warm_seconds'] for x in items]))*1000,
            median_rerank_ms=float(np.median([x['rerank_seconds'] for x in items]))*1000,
            median_estimated_end_to_end_ms=float(np.median([x['end_to_end_estimated_seconds'] for x in items]))*1000))
    write_csv(out/'skew_accuracy_summary.csv',list(summary[0]),summary)
    print('Wrote skew_accuracy_per_query.csv and skew_accuracy_summary.csv',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ground-truth',action='store_true')
    p.add_argument('--evaluate',action='store_true')
    p.add_argument('--output',type=Path,default=Path('skew_results'))
    p.add_argument('--metrics',nargs='+',choices=METRICS,default=list(METRICS))
    p.add_argument('--distributions',nargs='+',choices=DISTRIBUTIONS,default=list(DISTRIBUTIONS))
    p.add_argument('--max-queries',type=int,default=0,help='For smoke test; use separate output folder')
    p.add_argument('--k',type=int,default=10)
    p.add_argument('--epsilon',type=float,default=100.)
    args=p.parse_args()
    if not (args.ground_truth or args.evaluate): p.error('Choose --ground-truth and/or --evaluate')
    if args.k<1 or args.epsilon<=0: p.error('k and epsilon must be positive')
    queries=read_queries(args.output/'shared_queries.csv')
    if args.max_queries: queries=queries[:args.max_queries]
    warmup(args.epsilon)
    with connect() as conn:
        if args.ground_truth: ground_truth(conn,args.output,queries,args.metrics,args.k,args.epsilon,args.distributions)
        if args.evaluate: evaluate(conn,args.output,queries,args.metrics,args.k,args.epsilon,args.distributions)

if __name__=='__main__': main()
