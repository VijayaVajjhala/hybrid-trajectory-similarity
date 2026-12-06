import os,time,json
import numpy as np
import psycopg
from psycopg import sql
from flask import Flask,request,jsonify,send_from_directory
from dotenv import load_dotenv
from numba import njit
load_dotenv()
app=Flask(__name__)
G=sql.Identifier(*os.getenv('GEOMETRY_TABLE','public.trajectories').split('.'))
V=sql.Identifier(*os.getenv('VECTOR_TABLE','public.trajectory_embeddings').split('.'))
E=sql.Identifier(os.getenv('EMBEDDING_COLUMN','embedding'))
ID=sql.Identifier(os.getenv('ID_COLUMN','trip_id'))
GE=sql.Identifier(os.getenv('GEOMETRY_COLUMN','geom'))
NAMES=['Spatial-only','Vector-first','Spatial-first hybrid','HNSW-first hybrid']
AGG={1000:[(65.6,2339),(78.8,289),(89.8,512),(77.6,100)],10000:[(97,3590),(96.5,1511),(96.6,1080),(94.2,503)]}
BY={'High':[100,60,90,55],'Moderate':[98,87,96,87],'Low':[55,90,93,90],'Very low':[9,78,80,78]}
@njit(cache=True)
def lcss(a,b,eps=100.):
    prev=np.zeros(len(b)+1,np.int32)
    for i in range(len(a)):
        cur=np.zeros(len(b)+1,np.int32)
        for j in range(len(b)):
            dx=a[i,0]-b[j,0]; dy=a[i,1]-b[j,1]
            cur[j+1]=prev[j]+1 if dx*dx+dy*dy<=eps*eps else max(prev[j+1],cur[j])
        prev=cur
    return prev[-1]/min(len(a),len(b))
def query(cur,template,args=()):
    cur.execute(sql.SQL(template).format(g=G,v=V,e=E,id=ID,geom=GE),args)
    return cur.fetchall()
@app.get('/')
def home(): return send_from_directory(app.root_path,'index.html')
@app.get('/api/sample')
def sample():
    with psycopg.connect(os.environ['DATABASE_URL']) as c, c.cursor() as cur:
        return jsonify([str(r[0]) for r in query(cur,'SELECT v.{id} FROM {v} v JOIN {g} g ON g.{id}=v.{id} WHERE v.{e} IS NOT NULL AND ST_NPoints(g.{geom})>=2 LIMIT 10')])
@app.post('/api/run')
def run():
    try:
        p=request.get_json(); tid=str(p['trip_id']); target=float(p.get('recall',95)); category=p.get('category','Aggregate'); objective=p.get('objective','lat'); force=p.get('strategy','auto'); budget=int(p.get('budget',1000))
        if not 0<=target<=100 or category not in ['Aggregate','Auto',*BY] or objective not in ['lat','acc','exact'] or force not in ['auto','exact',*NAMES] or budget not in AGG: raise ValueError('Invalid configuration')
        start=time.perf_counter()
        with psycopg.connect(os.environ['DATABASE_URL']) as c,c.cursor() as cur:
            cur.execute('SET TRANSACTION READ ONLY'); cur.execute("SET LOCAL statement_timeout = '120s'")
            rows=query(cur,'SELECT ST_AsGeoJSON(ST_Transform(g.{geom},32629), 6), v.{e}::text, ST_AsText(ST_Transform(ST_Expand(ST_Envelope(ST_Transform(g.{geom},32629)),500),4326)), ST_AsText(g.{geom}) FROM {g} g JOIN {v} v ON g.{id}=v.{id} WHERE g.{id}=%s AND v.{e} IS NOT NULL',(tid,))
            if not rows: return jsonify(error='Trip ID not found in shared corpus'),404
            geo,emb,bbox,qwkt=rows[0]; a=np.asarray(json.loads(geo)['coordinates'],dtype=np.float64)
            count=query(cur,'SELECT count(*) FROM {g} g JOIN {v} v ON g.{id}=v.{id} WHERE g.{id}<>%s AND v.{e} IS NOT NULL AND g.{geom} && ST_GeomFromText(%s,4326)',(tid,bbox))[0][0]
            # Demonstration thresholds only; calibrate against original query categories.
            if category=='Auto': category='High' if count<=1000 else 'Moderate' if count<=5000 else 'Low' if count<=10000 else 'Very low'
            plans=[dict(strategy=n,budget=b,recall=(r if category=='Aggregate' else BY[category][i]),latency_ms=t) for b,vals in AGG.items() if category=='Aggregate' or b==1000 for i,(r,t) in enumerate(vals) for n in [NAMES[i]]]
            feasible=[x for x in plans if x['recall']>=target]; feasible.sort(key=lambda x:(-x['recall'],x['latency_ms']) if objective=='acc' else (x['latency_ms'],))
            best=feasible[0] if feasible else None
            if force!='auto': best=next((x for x in plans if x['strategy']==force and x['budget']==budget),None)
            exact=objective=='exact' or force=='exact' or (force=='auto' and best is None)
            if exact and not p.get('allow_exact'): return jsonify(error='Exact fallback requires explicit permission; it may scan the full corpus.',plans=plans,spatial_count=count),400
            if not exact and force!='auto': name=force
            else: name='Exhaustive search' if exact else best['strategy']
            b=budget if force!='auto' else (best['budget'] if best else budget)
            plan_ms=(time.perf_counter()-start)*1000; t=time.perf_counter()
            base='SELECT g.{id}::text, ST_AsGeoJSON(ST_Transform(g.{geom},32629),6) FROM {g} g JOIN {v} v ON g.{id}=v.{id} '
            if exact: rows=query(cur,base+'WHERE g.{id}<>%s AND v.{e} IS NOT NULL',(tid,))
            elif name=='Spatial-only': rows=query(cur,base+'WHERE g.{id}<>%s AND v.{e} IS NOT NULL AND g.{geom} && ST_GeomFromText(%s,4326) ORDER BY g.{geom} <-> ST_GeomFromText(%s,4326) LIMIT %s',(tid,bbox,qwkt,b))
            elif name=='Spatial-first hybrid': rows=query(cur,'WITH s AS MATERIALIZED (SELECT g.{id} FROM {g} g WHERE g.{id}<>%s AND g.{geom} && ST_GeomFromText(%s,4326)), ranked AS MATERIALIZED (SELECT v.{id} FROM s JOIN {v} v ON s.{id}=v.{id} WHERE v.{e} IS NOT NULL ORDER BY v.{e} <=> %s::vector LIMIT %s) SELECT g.{id}::text, ST_AsGeoJSON(ST_Transform(g.{geom},32629),6) FROM ranked JOIN {g} g ON g.{id}=ranked.{id}',(tid,bbox,emb,b))
            else:
                cur.execute("SELECT set_config('hnsw.ef_search', %s, true)",(str(min(b,1000)),))
                # pgvector >=0.8 iterative scan allows larger candidate budgets.
                cur.execute("SET LOCAL hnsw.iterative_scan = 'strict_order'")
                tail=' WHERE g.{geom} && ST_GeomFromText(%s,4326)' if name=='HNSW-first hybrid' else ''
                args=(tid,emb,b,bbox) if tail else (tid,emb,b)
                rows=query(cur,'WITH ranked AS MATERIALIZED (SELECT v.{id} FROM {v} v WHERE v.{id}<>%s AND v.{e} IS NOT NULL ORDER BY v.{e} <=> %s::vector LIMIT %s) SELECT g.{id}::text, ST_AsGeoJSON(ST_Transform(g.{geom},32629),6) FROM ranked JOIN {g} g ON g.{id}=ranked.{id}'+tail,args)
            retrieval=(time.perf_counter()-t)*1000;t=time.perf_counter()
            scores=[]
            for ident,geo in rows:
                if geo:
                    z=json.loads(geo); coords=np.asarray(z['coordinates'],dtype=np.float64)
                    if z['type']=='LineString' and len(coords): scores.append((float(lcss(a,coords)),ident))
            scores.sort(key=lambda x:(-x[0],x[1])); refine=(time.perf_counter()-t)*1000
            return jsonify(strategy=name,budget=None if exact else b,category=category,spatial_count=count,candidates=len(rows),planning_ms=plan_ms,retrieval_ms=retrieval,refinement_ms=refine,total_ms=(time.perf_counter()-start)*1000,estimated_recall=None if exact or best is None else best['recall'],plans=plans,results=[dict(trip_id=i,lcss=s) for s,i in scores[:10]])
    except (ValueError,KeyError,psycopg.Error) as e: return jsonify(error=str(e)),400
if __name__=='__main__':
    lcss(np.zeros((2,2)),np.zeros((2,2))) # warm up JIT
    app.run(host='127.0.0.1',port=5000,debug=False)
