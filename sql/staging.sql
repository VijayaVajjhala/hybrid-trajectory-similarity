CREATE UNLOGGED TABLE IF NOT EXISTS trajectory_staging (
    trip_id BIGINT,
    taxi_id BIGINT,
    start_timestamp BIGINT,
    end_timestamp BIGINT,
    num_points INTEGER,
    coordinates JSONB
);

CREATE TEMP TABLE IF NOT EXISTS trajcl_stage (
    trip_id BIGINT,
    embedding VECTOR(256)
) ON COMMIT DELETE ROWS;