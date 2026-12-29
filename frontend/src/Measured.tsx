// The measured results, as pictures. Every figure comes from eval/report.json.

import { useEffect, useState } from "react";

import { report } from "./demo";

interface Share {
  hits: number;
  n: number;
}
type Kind = "all" | "absent" | "appearance" | "event" | "order";

export interface Report {
  video_minutes: number;
  right: Record<"clip" | "clip_cutoff" | "rewind", Record<Kind, Share>>;
  bags: { found: number; missed: number; false_alarms: number };
  seconds_per_video_hour: Record<string, number>;
  skipping: { kept: number; yolo_ran_on: number };
}

const KINDS: [Kind, string][] = [
  ["order", "Before and after"],
  ["absent", "Not in the footage"],
  ["event", "Events"],
  ["appearance", "Looks"],
];
const share = (s: Share) => `${s.hits} of ${s.n}`;
const width = (part: number) => ({ width: `max(2px, ${100 * part}%)` });

export function Measured() {
  const [r, setReport] = useState<Report | null>(null);
  useEffect(() => {
    report.then(setReport);
  }, []);
  if (!r) return null;
  const { clip, rewind } = r.right;
  const s = r.seconds_per_video_hour;
  const tracking = s["track and find events"];
  const copies = s["browser copy"];
  const time: [string, number][] = [
    ["Tracking people and bags", tracking],
    ["Browser copies", copies],
    ["Search frames", s.total - tracking - copies],
  ];
  const squares = (n: number, kind: string) =>
    Array.from({ length: n }, (_, i) => <i key={kind + i} className={kind} />);
  return (
    <>
      <section className="block">
        <div className="row">
          <h2>Correct answers in testing</h2>
          <p className="key">
            <span>
              <i className="object" /> Rewind
            </span>
            <span>
              <i /> Plain CLIP search
            </span>
          </p>
        </div>
        <div className="scores">
          <p className="hero">
            <b>{rewind.all.hits}</b> of {rewind.all.n}
            <span>Plain CLIP: {clip.all.hits}</span>
          </p>
          <div className="groups">
            {KINDS.map(([kind, name]) => (
              <div key={kind}>
                <span>{name}</span>
                <div>
                  <div className="best" style={width(rewind[kind].hits / rewind[kind].n)} />
                  <div style={width(clip[kind].hits / clip[kind].n)} />
                </div>
                <b>
                  {share(rewind[kind])}
                  <br />
                  <span>{share(clip[kind])}</span>
                </b>
              </div>
            ))}
          </div>
        </div>
      </section>

      <div className="pair">
        <section className="block">
          <h2>Bag alerts</h2>
          <div className="squares" aria-hidden="true">
            {squares(r.bags.found, "found")}
            {squares(r.bags.missed, "missed")}
            {squares(r.bags.false_alarms, "wrong")}
          </div>
          <p className="key">
            <span>
              <i className="object" /> {r.bags.found} found
            </span>
            <span>
              <i className="missed" /> {r.bags.missed} missed
            </span>
            <span>
              <i /> {r.bags.false_alarms} false alarms
            </span>
          </p>
        </section>
        <section className="block">
          <h2>{Math.round(s.total / 60)} minutes to process an hour</h2>
          <div className="parts" aria-hidden="true">
            {time.map(([name, t]) => (
              <i key={name} style={{ flexGrow: t }} />
            ))}
          </div>
          <p className="key">
            {time.map(([name, t]) => (
              <span key={name}>
                <i /> {name} {(t / 60).toFixed(1)} min
              </span>
            ))}
          </p>
        </section>
      </div>

      <p className="small">
        Small test: {rewind.all.n} questions, {Math.round(r.video_minutes)} minutes of video. Claude
        marked the right answers, and no person has checked them yet. Two of the 6 before and after
        answers were partly luck.
      </p>
    </>
  );
}
