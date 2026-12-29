CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE cameras (
    id   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name text NOT NULL UNIQUE
);

CREATE TABLE videos (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    camera_id    bigint NOT NULL REFERENCES cameras (id),
    -- Same file ingested twice is the same video, whatever it is called.
    sha256       text NOT NULL UNIQUE,
    path         text NOT NULL,
    -- Wall-clock time of the first frame. NULL when unknown.
    started_at   timestamptz,
    duration_s   double precision NOT NULL,
    status       text NOT NULL CHECK (status IN ('processing', 'ready', 'failed')),
    ingest_stats jsonb
);

CREATE TABLE frames (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    video_id   bigint NOT NULL REFERENCES videos (id) ON DELETE CASCADE,
    -- A frame stands for the range [t_start, t_end), in seconds from the start of the video.
    t_start    double precision NOT NULL,
    t_end      double precision NOT NULL,
    thumb_path text NOT NULL,
    -- Vectors from different models are not comparable, so every query filters on this.
    model      text NOT NULL,
    embedding  vector(512) NOT NULL,
    CHECK (t_end >= t_start),
    -- Also serves as the index for "all frames of this video".
    UNIQUE (video_id, model, t_start)
);

-- There is deliberately no HNSW index on embedding: see README, "Exact search first".
