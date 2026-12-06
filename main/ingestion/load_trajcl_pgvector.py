#!/usr/bin/env python3
"""Bulk-load TrajCL NPZ chunks into local PostgreSQL/pgvector.

Example:
 python load_trajcl_pgvector.py --input-dir 'G:/My Drive/SHiFT/embeddings' --dsn 'host=localhost port=5432 dbname=shift user=postgres'
Password: set PGPASSWORD in environment or use PostgreSQL's .pgpass file.
"""
import argparse
import io
import os
import time
from pathlib import Path

import numpy as np
import psycopg2


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir', type=Path, required=True)
    p.add_argument('--dsn', default=os.environ.get('DATABASE_URL', 'host=localhost port=5432 dbname=trajectories user=rq1'))
    p.add_argument('--table', default='trajectory_embeddings', choices=['trajectory_embeddings'])
    p.add_argument('--build-index', action='store_true', help='Build HNSW after loading (may take time)')
    p.add_argument('--verify-foreign-keys', action='store_true', help='Count embedding IDs missing from trajectories table')
    return p.parse_args()


def main():
    args = arguments()
    files = sorted(p for p in args.input_dir.glob('trajectories_*/chunk_*.npz')
                   if not p.stem.endswith('_skipped'))
    if not files:
        raise SystemExit('No embedding NPZ chunks found; verify --input-dir and Drive sync.')
    print(f'Found {len(files)} embedding chunks', flush=True)
    started = time.monotonic()
    with psycopg2.connect(args.dsn) as conn:
        with conn.cursor() as cur:
            cur.execute('CREATE EXTENSION IF NOT EXISTS vector')
            cur.execute('''CREATE TABLE IF NOT EXISTS trajectory_embeddings (
                trip_id BIGINT PRIMARY KEY, embedding vector(256) NOT NULL)''')
            cur.execute('''CREATE TABLE IF NOT EXISTS trajcl_load_log (
                source_file TEXT PRIMARY KEY, row_count BIGINT NOT NULL,
                loaded_at TIMESTAMPTZ NOT NULL DEFAULT now())''')
        conn.commit()
        loaded_files = 0
        skipped_files = 0
        total_rows = 0
        for index, path in enumerate(files, 1):
            relative = path.relative_to(args.input_dir).as_posix()
            with conn.cursor() as cur:
                cur.execute('SELECT row_count FROM trajcl_load_log WHERE source_file = %s', (relative,))
                existing = cur.fetchone()
            if existing is not None:
                skipped_files += 1
                print(f'[{index}/{len(files)}] already loaded: {relative} ({existing[0]})', flush=True)
                continue
            with np.load(path, allow_pickle=False) as npz:
                ids = npz['trip_ids']
                vectors = npz['embeddings']
                if ids.ndim != 1 or vectors.shape != (len(ids), 256):
                    raise ValueError(f'Invalid shapes in {relative}: {ids.shape}, {vectors.shape}')
                if not np.isfinite(vectors).all() or (np.linalg.norm(vectors, axis=1) == 0).any():
                    raise ValueError(f'Nonfinite or zero vectors in {relative}')
                if len(np.unique(ids)) != len(ids):
                    raise ValueError(f'Duplicate trip IDs within {relative}')
                stream = io.StringIO()
                for trip_id, vector in zip(ids, vectors):
                    # PostgreSQL vector text input format, 9 significant digits preserves float32.
                    vector_text = '[' + ','.join(format(float(x), '.9g') for x in vector) + ']'
                    stream.write(f'{int(trip_id)}\t{vector_text}\n')
                stream.seek(0)
                with conn.cursor() as cur:
                    cur.execute('''CREATE TEMP TABLE IF NOT EXISTS trajcl_stage (
                        trip_id BIGINT, embedding vector(256)) ON COMMIT DELETE ROWS''')
                    cur.copy_expert('COPY trajcl_stage (trip_id, embedding) FROM STDIN', stream)
                    cur.execute('''INSERT INTO trajectory_embeddings (trip_id, embedding)
                        SELECT trip_id, embedding FROM trajcl_stage
                        ON CONFLICT (trip_id) DO NOTHING''')
                    inserted = cur.rowcount
                    cur.execute('INSERT INTO trajcl_load_log(source_file, row_count) VALUES (%s,%s)',
                                (relative, len(ids)))
                conn.commit()  # vector inserts and load-log marker committed atomically
            loaded_files += 1
            total_rows += len(ids)
            print(f'[{index}/{len(files)}] {relative}: {len(ids)} vectors, {inserted} inserted; '
                  f'elapsed {time.monotonic()-started:.1f}s', flush=True)
        with conn.cursor() as cur:
            cur.execute('SELECT COUNT(*) FROM trajectory_embeddings')
            final_count = cur.fetchone()[0]
            cur.execute('SELECT COUNT(*), COALESCE(SUM(row_count),0) FROM trajcl_load_log')
            logged = cur.fetchone()
            print(f'Finished: {loaded_files} files loaded, {skipped_files} already loaded, '
                  f'{total_rows} rows read this run, {final_count} vectors in DB, '
                  f'{logged[0]} logged files / {logged[1]} logged vectors', flush=True)
            if args.verify_foreign_keys:
                cur.execute('''SELECT COUNT(*) FROM trajectory_embeddings e
                    WHERE NOT EXISTS (SELECT 1 FROM trajectories t WHERE t.trip_id=e.trip_id)''')
                print('Embeddings without matching trajectory:', cur.fetchone()[0], flush=True)
        conn.commit()
        if args.build_index:
            print('Building HNSW cosine index...', flush=True)
            with conn.cursor() as cur:
                cur.execute('''CREATE INDEX IF NOT EXISTS idx_trajectory_embeddings_hnsw
                    ON trajectory_embeddings USING hnsw (embedding vector_cosine_ops)
                    WITH (m=16, ef_construction=64)''')
            conn.commit()
            print('HNSW index ready', flush=True)


if __name__ == '__main__':
    main()
