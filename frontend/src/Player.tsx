import { type MouseEvent, useEffect, useRef, useState } from "react";

import { type Moment, type Point, type Video, type Zone, api, isDemo } from "./api";
import { LANES, isObject, offset, plainName } from "./format";

const LEAD_S = 2; // start a clip a little early, so it shows how the moment came about
const TAIL_S = 4;

interface Props {
  video: Video;
  events: Moment[];
  zones: Zone[];
  results: Moment[];
  playing: Moment | null;
  onPick: (m: Moment) => void;
  onZonesChanged: () => void;
}

export function Player({ video, events, zones, results, playing, onPick, onZonesChanged }: Props) {
  const element = useRef<HTMLVideoElement>(null);
  const stopAt = useRef<number | null>(null);
  const wanted = useRef<number | null>(null); // where to start once the file has loaded
  const [src, setSrc] = useState<string>();
  const [now, setNow] = useState(0);
  const [length, setLength] = useState(video.duration_s);
  const [drawing, setDrawing] = useState<Point[] | null>(null);

  function jump(t: number, end: number | null) {
    const v = element.current;
    if (!v) return;
    stopAt.current = end;
    if (v.readyState === 0) {
      wanted.current = Math.max(0, t);
      return;
    }
    v.currentTime = Math.max(0, t);
    v.play().catch(() => {}); // a browser may refuse to play before the first click
  }

  useEffect(() => {
    api.fileUrl(video).then(setSrc);
  }, [video]);

  useEffect(() => {
    if (playing) jump(playing.t - LEAD_S, playing.t_end + TAIL_S);
  }, [playing]);

  function onLoaded() {
    setLength(element.current!.duration);
    if (wanted.current !== null) jump(wanted.current, stopAt.current);
    wanted.current = null;
  }

  function onTime() {
    const v = element.current!;
    setNow(v.currentTime);
    if (stopAt.current !== null && v.currentTime >= stopAt.current) {
      stopAt.current = null; // pressing play again carries on past the end of the clip
      v.pause();
    }
  }

  function addPoint(e: MouseEvent) {
    const area = e.currentTarget.getBoundingClientRect();
    const point: Point = [
      Math.min(1, Math.max(0, (e.clientX - area.left) / area.width)),
      Math.min(1, Math.max(0, (e.clientY - area.top) / area.height)),
    ];
    setDrawing((points) => [...(points ?? []), point]);
  }

  const at = (t: number) => `${Math.min(100, (100 * t) / Math.max(length, 0.1))}%`;
  const outline = (points: Point[]) => points.map(([x, y]) => `${x * 100},${y * 100}`).join(" ");
  const box =
    playing?.box && now >= playing.t && now <= playing.t_end + TAIL_S ? playing.box : null;

  return (
    <section className="player">
      <div className="screen">
        <video
          ref={element}
          src={src}
          controls={!drawing}
          muted
          playsInline
          preload="metadata"
          onTimeUpdate={onTime}
          onLoadedMetadata={onLoaded}
        />
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          {zones.map((z) => (
            <polygon key={z.id} className="zone" points={outline(z.polygon)} />
          ))}
          {drawing && <polygon className="zone" points={outline(drawing)} />}
          {box && (
            <rect
              className="found"
              x={box[0] * 100}
              y={box[1] * 100}
              width={(box[2] - box[0]) * 100}
              height={(box[3] - box[1]) * 100}
            />
          )}
        </svg>
        {drawing && <div className="canvas" onClick={addPoint} />}
      </div>

      <div className="timeline">
        <h2>
          {plainName(video.name)} <span>{video.camera}</span>
        </h2>
        {LANES.map((lane) => {
          const marks = events.filter((e) => lane.types.includes(e.event_type ?? ""));
          if (marks.length === 0) return null;
          return (
            <div className="lane" key={lane.name}>
              <span>{lane.name}</span>
              <div onClick={(e) => seek(e)}>
                {marks.map((m) => (
                  <button
                    key={m.event_id}
                    className={isObject(m) ? "object" : m.event_type!}
                    style={{ left: at(m.t) }}
                    title={`${offset(m.t)} ${m.text}`}
                    aria-label={`${offset(m.t)} ${m.text}`}
                    onClick={(e) => {
                      e.stopPropagation();
                      onPick(m);
                    }}
                  />
                ))}
                <i style={{ left: at(now) }} />
              </div>
            </div>
          );
        })}
        <div className="lane">
          <span>Results</span>
          <div onClick={(e) => seek(e)}>
            {results
              .filter((m) => m.video_id === video.id)
              .map((m, i) => (
                <button
                  key={`${m.t}-${i}`}
                  className="result"
                  style={{ left: at(m.t) }}
                  title={`Result ${i + 1}, ${offset(m.t)}`}
                  aria-label={`Result ${i + 1}, ${offset(m.t)}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    onPick(m);
                  }}
                />
              ))}
            <i style={{ left: at(now) }} />
          </div>
        </div>
        <div className="lane ends">
          <span />
          <div>
            <span>0:00</span>
            <span>{offset(length)}</span>
          </div>
        </div>
      </div>
      <Zones
        {...{ video, zones, drawing, setDrawing }}
        onChanged={onZonesChanged}
        onStart={() => element.current?.pause()}
      />
    </section>
  );

  function seek(e: MouseEvent) {
    const area = e.currentTarget.getBoundingClientRect();
    jump(((e.clientX - area.left) / area.width) * length, null);
  }
}

function Zones({
  video,
  zones,
  drawing,
  setDrawing,
  onChanged,
  onStart,
}: {
  video: Video;
  zones: Zone[];
  drawing: Point[] | null;
  setDrawing: (points: Point[] | null) => void;
  onChanged: () => void;
  onStart: () => void;
}) {
  const [name, setName] = useState("door");
  const [problem, setProblem] = useState("");

  async function attempt(work: () => Promise<void>) {
    try {
      await work();
      setProblem("");
      setDrawing(null);
      onChanged();
    } catch (error) {
      setProblem((error as Error).message);
    }
  }

  if (isDemo && zones.length === 0) return null;
  return (
    <div className="zones">
      {drawing ? (
        <>
          <p>Click the corners of the area in the picture. {drawing.length} so far.</p>
          <input
            id="zone-name"
            aria-label="Zone name"
            value={name}
            maxLength={40}
            onChange={(e) => setName(e.target.value)}
          />
          <button
            disabled={drawing.length < 3 || !name.trim()}
            onClick={() => attempt(() => api.saveZone(video.camera_id, name, drawing))}
          >
            Save zone
          </button>
          <button disabled={!drawing.length} onClick={() => setDrawing(drawing.slice(0, -1))}>
            Undo
          </button>
          <button onClick={() => setDrawing(null)}>Cancel</button>
        </>
      ) : (
        <>
          <p>
            {zones.length
              ? `Zones on this camera: ${zones.map((z) => z.name).join(", ")}.`
              : "Draw a zone, such as a door, to log everyone who enters it."}
          </p>
          {!isDemo && (
            <button
              onClick={() => {
                onStart();
                setDrawing([]);
              }}
            >
              Draw a zone
            </button>
          )}
          {!isDemo &&
            zones.map((z) => (
              <button key={z.id} onClick={() => attempt(() => api.deleteZone(z.id))}>
                Remove {z.name}
              </button>
            ))}
        </>
      )}
      {problem && <p role="alert">{problem}</p>}
    </div>
  );
}
