ALTER TABLE videos DROP CONSTRAINT videos_status_check;
ALTER TABLE videos ADD CONSTRAINT videos_status_check
    CHECK (status IN ('queued', 'processing', 'ready', 'failed'));
ALTER TABLE videos ADD COLUMN name text;
UPDATE videos SET name = regexp_replace(path, '^.*[/\\]', '');
ALTER TABLE videos ALTER COLUMN name SET NOT NULL;
-- An H.264 copy for the browser, when the original is in a format browsers cannot play.
ALTER TABLE videos ADD COLUMN playback_path text;
ALTER TABLE videos ADD COLUMN created_at timestamptz NOT NULL DEFAULT now();

CREATE TABLE jobs (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    video_id    bigint NOT NULL REFERENCES videos (id) ON DELETE CASCADE,
    status      text NOT NULL DEFAULT 'queued'
                CHECK (status IN ('queued', 'running', 'done', 'failed')),
    attempts    int NOT NULL DEFAULT 0,
    -- The worker holding the job, and when its claim lapses unless it is renewed.
    locked_by   uuid,
    lease_until timestamptz,
    progress    real NOT NULL DEFAULT 0,
    error       text,
    created_at  timestamptz NOT NULL DEFAULT now()
);
-- At most one unfinished job per video, so a double upload cannot process it twice.
CREATE UNIQUE INDEX jobs_one_active ON jobs (video_id) WHERE status IN ('queued', 'running');
