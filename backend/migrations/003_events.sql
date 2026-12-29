CREATE TABLE zones (
    id        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    camera_id bigint NOT NULL REFERENCES cameras (id) ON DELETE CASCADE,
    name      text NOT NULL,
    -- [[x, y], ...] with x and y from 0 to 1, so it survives a change of resolution.
    polygon   jsonb NOT NULL,
    UNIQUE (camera_id, name)
);

CREATE TABLE tracks (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    video_id   bigint NOT NULL REFERENCES videos (id) ON DELETE CASCADE,
    -- Counts from 1 within a video. "Person 4" is a number, not an identity.
    number     int NOT NULL,
    class      text NOT NULL,
    first_seen double precision NOT NULL,
    last_seen  double precision NOT NULL,
    UNIQUE (video_id, number)
);

CREATE TABLE detections (
    track_id   bigint NOT NULL REFERENCES tracks (id) ON DELETE CASCADE,
    t          double precision NOT NULL,
    -- [x1, y1, x2, y2] from 0 to 1.
    box        real[] NOT NULL,
    confidence real NOT NULL,
    PRIMARY KEY (track_id, t)
);

CREATE TABLE events (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    video_id   bigint NOT NULL REFERENCES videos (id) ON DELETE CASCADE,
    type       text NOT NULL CHECK (type IN (
        'person_appeared', 'person_gone', 'zone_entered', 'object_left', 'object_removed')),
    t_start    double precision NOT NULL,
    t_end      double precision NOT NULL,
    track_id   bigint REFERENCES tracks (id) ON DELETE CASCADE,
    -- For zone_entered, the zone. For an object, the zone it was left in or beside.
    zone_id    bigint REFERENCES zones (id) ON DELETE CASCADE,
    -- What was left: backpack, handbag, suitcase, or object when the detector is unsure.
    label      text,
    box        real[],
    thumb_path text
);
CREATE INDEX events_by_time ON events (video_id, t_start);
