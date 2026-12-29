// The measured results. Only the demo shows them, because they are about our test footage and not
// about the recordings of whoever runs the app.

import { useEffect, useState } from "react";

import { report } from "./demo";

interface Share {
  hits: number;
  n: number;
}
type Kind = "all" | "absent" | "appearance" | "event" | "order";

export interface Report {
  clips: number;
  test_clips: number;
  video_minutes: number;
  right: Record<"clip" | "clip_cutoff" | "rewind", Record<Kind, Share>>;
  wrongly_refused: Share;
  agent_seconds: number;
  seconds_per_video_hour: Record<string, number>;
  skipping: {
    kept: number;
    yolo_ran_on: number;
    embed_s: number;
    embed_s_fixed: number;
    first: Share;
    first_fixed: Share;
  };
}

const share = (s: Share) => `${s.hits} of ${s.n}`;
const part = (s: Share) => s.hits / s.n;
const time = (s: number) => (s < 90 ? `${Math.round(s)} s` : `${(s / 60).toFixed(1)} min`);

const KINDS: [Kind, string][] = [
  ["order", "What came before or after"],
  ["absent", "Things that are not there"],
  ["event", "Something that happened"],
  ["appearance", "How something looked"],
];

export function Measured() {
  const [r, setReport] = useState<Report | null>(null);
  useEffect(() => {
    report.then(setReport);
  }, []);
  if (!r) return null;
  const { clip, rewind } = r.right;
  const steps = Object.entries(r.seconds_per_video_hour).filter(([name]) => name !== "total");
  const total = r.seconds_per_video_hour.total;
  const lost = clip.appearance.hits - rewind.appearance.hits;
  return (
    <section className="measured" id="measured">
      <div className="wide">
        <div className="block">
          <h2>
            Rewind answers {share(rewind.all)} test questions correctly. Plain CLIP search answers{" "}
            {clip.all.hits}.
          </h2>
          <p>
            Correct means the first result is right, or that it says "no match found" when the thing
            is not in the footage. These {r.test_clips} clips were not used to choose any setting.
          </p>
        </div>
        <div className="pair">
          {KINDS.map(([kind, name]) => (
            <div className="block" key={kind}>
              <h3>{name}</h3>
              <Bars
                rows={[
                  { name: "Plain CLIP", part: part(clip[kind]), text: share(clip[kind]) },
                  { name: "Rewind", part: part(rewind[kind]), text: share(rewind[kind]), best: true },
                ]}
              />
            </div>
          ))}
        </div>
        <p>
          The gain is in before and after questions and in saying no. It has a price: the "no match
          found" cut-off is too strict on new cameras. It hid the right answer to{" "}
          {r.wrongly_refused.hits} questions, which is why Rewind does worse on looks by {lost}. Those
          frames are still offered under "closest frames".
        </p>
        <div className="block">
          <h2>The bag detector found 9 of 11 bags left, with 6 false alarms</h2>
          <p>
            Checked by looking at every report on all {r.clips} clips. Three false alarms came from
            the crowded station hall and two from a meeting room as its light changed. It missed an
            instrument case in that same room, and a bag left just after the night camera
            brightened.
          </p>
        </div>
        <div className="pair">
          <div className="block">
            <h2>Time to process one hour of video</h2>
            <p>{time(total)} in all, on 4 processor cores with no graphics card.</p>
            <Bars
              rows={steps.map(([name, s]) => ({
                name: name[0].toUpperCase() + name.slice(1),
                part: s / total,
                text: time(s),
                best: s === Math.max(...steps.map(([, t]) => t)),
              }))}
            />
            <p className="small">
              A before or after question then takes the local AI about {Math.round(r.agent_seconds)}{" "}
              seconds. Other searches take well under a second.
            </p>
          </div>
          <div className="block">
            <h2>What skipping unchanged frames saves</h2>
            <p>
              It keeps {Math.round(100 * r.skipping.kept)}% of the frames, and YOLO sleeps through{" "}
              {Math.round(100 - 100 * r.skipping.yolo_ran_on)}% of the video.
            </p>
            <Bars
              rows={[
                { name: "CLIP on every frame", part: 1, text: time(r.skipping.embed_s_fixed) },
                {
                  name: "CLIP on changed frames",
                  part: r.skipping.embed_s / r.skipping.embed_s_fixed,
                  text: time(r.skipping.embed_s),
                  best: true,
                },
              ]}
            />
            <p className="small">
              Per hour of video. The first CLIP result was right for {share(r.skipping.first)}{" "}
              questions with skipping and {r.skipping.first_fixed.hits} without, over all {r.clips}{" "}
              clips. Something is happening in most of this footage. A quiet camera should save more.
            </p>
          </div>
        </div>
        <div className="block">
          <h2>What these numbers do not show</h2>
          <ul>
            <li>
              The set is small: {Math.round(r.video_minutes)} minutes of video and {rewind.all.n} test
              questions. The lead over plain CLIP could partly be luck.
            </li>
            <li>
              Two of the 6 right answers about before and after were partly luck: a false bag alarm
              happened close to the right time.
            </li>
            <li>
              Claude wrote the questions and marked the right times by looking at the clips, before
              running any search. A person should check them.
            </li>
            <li>
              Four of the test clips were looked at once while the left-bag detector was being
              written.
            </li>
            <li>A hosted AI model was not compared, because that needs a paid key.</li>
          </ul>
          <p className="small">
            Footage: 11 clips from the public ABODA abandoned-object dataset, and the pedestrian
            sample from OpenCV.
          </p>
        </div>
      </div>
    </section>
  );
}

function Bars({ rows }: { rows: { name: string; part: number; text: string; best?: boolean }[] }) {
  return (
    <div className="bars">
      {rows.map((r) => (
        <div key={r.name} className={r.best ? "best" : ""}>
          <span>{r.name}</span>
          <div>
            <i style={{ width: `max(2px, ${100 * r.part}%)` }} />
          </div>
          <b>{r.text}</b>
        </div>
      ))}
    </div>
  );
}
