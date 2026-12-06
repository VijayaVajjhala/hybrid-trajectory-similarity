-- Create GiST spatial index
CREATE INDEX IF NOT EXISTS idx_trajectories_geom
ON trajectories
USING GIST (geom);

-- Update query planner statistics
ANALYZE trajectories;

-- Create HNSW index for cosine similarity
CREATE INDEX IF NOT EXISTS idx_trajectory_embeddings_hnsw
ON trajectory_embeddings
USING hnsw (embedding vector_cosine_ops)
WITH (
    m = 16,
    ef_construction = 64
);

-- Update query planner statistics
ANALYZE trajectory_embeddings;