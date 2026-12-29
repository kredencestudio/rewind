// What happened across all recordings, on one page.

import { useEffect, useMemo, useState } from "react";

import { type Moment, type Video, api } from "./api";
import { isObject, offset, plainName } from "./format";

interface Props {
  videos: Video[];
  onPick: (m: Moment) => void;
}

export function Insights({ videos, onPick }: Props) {
  const [events, setEvents] = useState<Record<number, Moment[]> | null>(null);
  const [tip, setTip] = useState<{ x: number; y: number; text: string } | null>(null);
  const ready = useMemo(() => videos.filter((v) => v.status === "ready"), [videos]);
  const ids = ready.map((v) => v.id).join();
  useEffect(() => {
    let current = true;
    Promise.all(ready.map(async (v) => [v.id, await api.events(v.id)] as const)).then(
      (all) => current && setEvents(Object.fromEntries(all)),
      () => current && setEvents({}),
    );
    return () => {
      current = false;
    };
    // The list is fetched again every few seconds. Only a new recording matters here.
  }, [ids]);

  if (!ready.length) return <p className="empty">Add a recording to see insights.</p>;
  if (!events) return <p className="empty">Loading</p>;

  const rows = ready.map((video) => {
    const all = events[video.id] ?? [];
    return {
      video,
      arrivals: all.filter((e) => e.event_type === "person_appeared"),
      objects: all.filter(isObject),
    };
  });
  const longest = Math.max(...ready.map((v) => v.duration_s));
  const seconds = ready.reduce((sum, v) => sum + v.duration_s, 0);
  const busiest = rows.reduce((a, b) => (b.arrivals.length > a.arrivals.length ? b : a));
  const alerts = rows.reduce(
    (sum, r) => sum + r.objects.filter((e) => e.event_type === "object_left").length,
    0,
  );

  const mark = (m: Moment, kind: string) => (
    <button
      key={m.event_id}
      className={kind}
      style={{ left: `${(100 * m.t) / longest}%` }}
      aria-label={`${plainName(m.video_name)}, ${offset(m.t)}, ${m.text}`}
      onClick={() => onPick(m)}
      onPointerMove={(e) =>
        setTip({ x: e.clientX, y: e.clientY, text: `${offset(m.t)}  ${m.text}` })
      }
      onPointerLeave={() => setTip(null)}
    />
  );

  return (
    <>
      <dl className="tiles">
        <Tile value={String(ready.length)} name="recordings" />
        <Tile
          value={seconds < 7200 ? String(Math.round(seconds / 60)) : (seconds / 3600).toFixed(1)}
          name={seconds < 7200 ? "minutes of video" : "hours of video"}
        />
        <Tile value={String(alerts)} name="left-object alerts" hot />
        <Tile value={plainName(busiest.video.name)} name="busiest recording" />
      </dl>

      <section className="block">
        <div className="row">
          <h2>What happened, and when</h2>
          <p className="key">
            <span>
              <i /> Person came into view
            </span>
            <span>
              <i className="object" /> Object left or taken
            </span>
          </p>
        </div>
        <div className="activity">
          {rows.map(({ video, arrivals, objects }) => (
            <div key={video.id}>
              <span>{plainName(video.name)}</span>
              <div>
                <div
                  className="length"
                  style={{ width: `${(100 * video.duration_s) / longest}%` }}
                />
                {arrivals.map((m) => mark(m, "person"))}
                {objects.map((m) => mark(m, "object"))}
              </div>
              <b title="Times someone came into view">{arrivals.length}</b>
            </div>
          ))}
          <div className="axis">
            <span />
            <div>
              <span>0:00</span>
              <span>{offset(longest / 2)}</span>
              <span>{offset(longest)}</span>
            </div>
            <b>arrivals</b>
          </div>
        </div>
        <p className="small">
          Select a mark to watch it. A person who leaves and returns counts twice.
        </p>
      </section>
      {tip && (
        <div
          className="tip"
          style={{ left: Math.min(tip.x + 12, innerWidth - 260), top: tip.y + 16 }}
        >
          {tip.text}
        </div>
      )}
    </>
  );
}

function Tile({ value, name, hot }: { value: string; name: string; hot?: boolean }) {
  return (
    <div className={hot ? "hot" : ""}>
      <dt>{name}</dt>
      <dd>{value}</dd>
    </div>
  );
}
