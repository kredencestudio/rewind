import { useState } from "react";

import type { Moment } from "./api";
import { LANES, isObject, offset } from "./format";

interface Props {
  events: Moment[];
  playing: Moment | null;
  onPick: (m: Moment) => void;
}

export function EventLog({ events, playing, onPick }: Props) {
  const [lane, setLane] = useState("");
  const types = LANES.find((l) => l.name === lane)?.types;
  const shown = types ? events.filter((e) => types.includes(e.event_type ?? "")) : events;
  return (
    <section className="log">
      <div className="row">
        <h2>What was recorded</h2>
        <select
          id="lane"
          aria-label="Kind of event"
          value={lane}
          onChange={(e) => setLane(e.target.value)}
        >
          <option value="">Everything ({events.length})</option>
          {LANES.map((l) => (
            <option key={l.name}>{l.name}</option>
          ))}
        </select>
      </div>
      {shown.length === 0 && <p>Nothing of this kind.</p>}
      <ol>
        {shown.map((e) => (
          <li key={e.event_id}>
            <button
              className={isObject(e) ? "object" : ""}
              aria-pressed={playing?.event_id === e.event_id}
              onClick={() => onPick(e)}
            >
              <b>{offset(e.t)}</b> {e.text}
            </button>
          </li>
        ))}
      </ol>
    </section>
  );
}
