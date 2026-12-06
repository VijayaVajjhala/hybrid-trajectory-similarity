CREATE TABLE IF NOT EXISTS trajectories (
    trip_id BIGINT PRIMARY KEY,
    taxi_id BIGINT,
    start_time TIMESTAMPTZ NOT NULL,
    end_time TIMESTAMPTZ NOT NULL,
    num_points INTEGER NOT NULL CHECK (num_points >= 2),
    coordinates JSONB NOT NULL,
    geom geometry(LineString, 4326) NOT NULL
);


--  Create trajectory embeddings table
CREATE TABLE IF NOT EXISTS trajectory_embeddings (
    trip_id BIGINT PRIMARY KEY,
    embedding VECTOR(256) NOT NULL
);


-- Load log table 
CREATE TABLE IF NOT EXISTS trajcl_load_log (
    source_file TEXT PRIMARY KEY,
    row_count BIGINT NOT NULL,
    loaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);