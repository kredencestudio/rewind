import { type FormEvent, useState } from "react";

import { type Video, api, isDemo } from "./api";
import { clock, offset, plainName } from "./format";

interface Props {
  videos: Video[];
  selected: number | null;
  onSelect: (id: number) => void;
  onChanged: () => void;
}

export function Library({ videos, selected, onSelect, onChanged }: Props) {
  return (
    <section className="library">
      <h2>Recordings</h2>
      {!isDemo && <Upload onChanged={onChanged} />}
      <ul>
        {videos.map((v) => (
          <li key={v.id}>
            <button
              aria-pressed={v.id === selected}
              disabled={v.status !== "ready"}
              onClick={() => onSelect(v.id)}
            >
              <b>{plainName(v.name)}</b>
              <span>
                {v.camera}
                {v.started_at && `, ${clock(v.started_at)}`}
              </span>
              <State video={v} />
            </button>
            {v.status === "failed" && (
              <p>
                {v.error} <button onClick={() => api.retry(v.id).then(onChanged)}>Try again</button>
              </p>
            )}
          </li>
        ))}
      </ul>
    </section>
  );
}

function State({ video }: { video: Video }) {
  if (video.status === "ready") return <span>{offset(video.duration_s)} long</span>;
  if (video.status === "failed") return <span>Failed</span>;
  if (video.status === "queued") return <span>Waiting</span>;
  return (
    <span>
      Processing <progress value={video.progress ?? 0} />
    </span>
  );
}

function Upload({ onChanged }: { onChanged: () => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [camera, setCamera] = useState("");
  const [startedAt, setStartedAt] = useState("");
  const [sent, setSent] = useState<number | null>(null);
  const [problem, setProblem] = useState("");

  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!file) return;
    const form = e.currentTarget;
    setProblem("");
    setSent(0);
    try {
      await api.upload(file, camera, startedAt, setSent);
      form.reset();
      setFile(null);
      onChanged();
    } catch (error) {
      setProblem((error as Error).message);
    } finally {
      setSent(null);
    }
  }

  return (
    <form className="upload" onSubmit={submit}>
      <label>
        Video file
        <input
          id="file"
          type="file"
          accept="video/*,.avi,.mkv,.ts"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
        />
      </label>
      <label>
        Camera
        <input
          id="camera"
          value={camera}
          placeholder="Front door"
          onChange={(e) => setCamera(e.target.value)}
        />
      </label>
      <label>
        Recording started
        <input
          id="started"
          type="datetime-local"
          step="1"
          value={startedAt}
          onChange={(e) => setStartedAt(e.target.value)}
        />
      </label>
      <button disabled={!file || sent !== null}>
        {sent === null ? "Add recording" : `Sending ${Math.round(sent * 100)}%`}
      </button>
      {problem && <p role="alert">{problem}</p>}
    </form>
  );
}
