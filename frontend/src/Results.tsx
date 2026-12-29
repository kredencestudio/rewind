import type { Answer, Moment } from "./api";
import { clock, offset, plainName } from "./format";

interface Props {
  answer: Answer | null;
  busy: boolean;
  agent: boolean;
  playing: Moment | null;
  onPick: (m: Moment) => void;
}

export function Results({ answer, busy, agent, playing, onPick }: Props) {
  if (busy)
    return (
      <section className="results" aria-live="polite">
        <h2>Looking</h2>
        {agent && (
          <p>Questions about before and after go to the local AI agent, which can take a minute.</p>
        )}
      </section>
    );
  if (!answer)
    return (
      <section className="results">
        <h2>Results</h2>
        <p>
          Ask about how something looked, about something that happened, or about what came before
          or after it.
        </p>
      </section>
    );
  return (
    <section className="results" aria-live="polite">
      <h2>{answer.message}</h2>
      {answer.note && <p className="small">{answer.note}</p>}
      {answer.steps.length > 0 && (
        <details>
          <summary>How the agent got there</summary>
          <ol>
            {answer.steps.map((s, i) => (
              <li key={i}>{s}</li>
            ))}
          </ol>
        </details>
      )}
      <Clips moments={answer.moments} playing={playing} onPick={onPick} />
      {answer.closest.length > 0 && (
        <details>
          <summary>Closest frames, which are probably not it</summary>
          <Clips moments={answer.closest} playing={playing} onPick={onPick} />
        </details>
      )}
    </section>
  );
}

function Clips({
  moments,
  playing,
  onPick,
}: Pick<Props, "playing" | "onPick"> & { moments: Moment[] }) {
  return (
    <ol className="clips">
      {moments.map((m) => (
        <li key={`${m.video_id}-${m.t}-${m.event_id}`}>
          <button
            aria-pressed={playing?.video_id === m.video_id && playing.t === m.t}
            onClick={() => onPick(m)}
          >
            {m.thumb_url && <img src={m.thumb_url} alt="" loading="lazy" />}
            <span>
              <b>{offset(m.t)}</b> {plainName(m.video_name)}
              <br />
              {m.text}
              {m.clock_time && (
                <>
                  <br />
                  <small>{clock(m.clock_time)}</small>
                </>
              )}
            </span>
          </button>
        </li>
      ))}
    </ol>
  );
}
