import { type FormEvent, useCallback, useEffect, useRef, useState } from "react";

import {
  type Answer,
  type Moment,
  type Suggestion,
  type Video,
  type Zone,
  api,
  isDemo,
} from "./api";
import { EventLog } from "./EventLog";
import { plainName } from "./format";
import { Insights } from "./Insights";
import { Library } from "./Library";
import { Player } from "./Player";
import { Results } from "./Results";

// Only the demo has test results: they are about our test footage, not the user's recordings.
const Measured = isDemo ? (await import("./Measured")).Measured : null;

const readView = () => (location.hash === "#insights" ? "insights" : "search");

export function App() {
  const [videos, setVideos] = useState<Video[]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const [scope, setScope] = useState<number | null>(null); // which video to search, or all
  const [events, setEvents] = useState<Moment[]>([]);
  const [zones, setZones] = useState<Zone[]>([]);
  const [suggestions, setSuggestions] = useState<Suggestion[]>([]);
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [playing, setPlaying] = useState<Moment | null>(null);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [view, setView] = useState(readView);
  const latest = useRef(0);
  const player = useRef<HTMLDivElement>(null);

  const refresh = useCallback(async () => {
    try {
      const list = await api.videos();
      setVideos(list);
      setSelected((now) => now ?? list.find((v) => v.status === "ready")?.id ?? null);
    } catch {
      setProblem("Rewind's server is not answering. Check that it is running.");
    }
  }, []);

  useEffect(() => {
    const follow = () => {
      setView(readView());
      scrollTo(0, 0);
    };
    addEventListener("hashchange", follow);
    return () => removeEventListener("hashchange", follow);
  }, []);

  useEffect(() => {
    refresh();
    api.suggestions().then((list) => {
      setSuggestions(list);
      if (isDemo) ask(list[0].question, list[0].video_id); // open with something to look at
    });
  }, [refresh]);

  const working = videos.some((v) => v.status === "queued" || v.status === "processing");
  useEffect(() => {
    if (!working) return;
    const timer = setInterval(refresh, 2000);
    return () => clearInterval(timer);
  }, [working, refresh]);

  const video = videos.find((v) => v.id === selected);
  const ready = video?.status === "ready";
  const cameraId = video?.camera_id;
  const reload = useCallback(async () => {
    if (selected === null || cameraId === undefined) return;
    const [e, z] = await Promise.all([api.events(selected), api.zones(cameraId)]);
    setEvents(e);
    setZones(z);
  }, [selected, cameraId]);
  useEffect(() => {
    let current = true;
    setEvents([]);
    setZones([]);
    if (ready && selected !== null && cameraId !== undefined)
      Promise.all([api.events(selected), api.zones(cameraId)]).then(
        ([e, z]) => {
          if (!current) return;
          setEvents(e);
          setZones(z);
        },
        () => setProblem("The events for this video could not be loaded."),
      );
    return () => {
      current = false;
    };
  }, [selected, cameraId, ready]);

  function show(moment: Moment, scroll = true) {
    setSelected(moment.video_id);
    setPlaying({ ...moment }); // a new object, so choosing the same moment again plays it again
    const box = player.current?.getBoundingClientRect();
    if (scroll && box && (box.top < 0 || box.top > innerHeight / 2))
      player.current?.scrollIntoView({ block: "start" });
  }

  async function ask(text: string, videoId: number | null) {
    if (!text.trim()) return;
    const mine = ++latest.current;
    setQuestion(text);
    setScope(videoId);
    setBusy(true);
    setProblem(null);
    setAnswer(null);
    try {
      const reply = await api.ask(text.trim(), videoId);
      if (mine !== latest.current) return; // a newer question has been asked since
      setAnswer(reply);
      const first = reply.moments[0];
      if (first) show(first, false);
      else if (videoId) setSelected(videoId);
    } catch (error) {
      if (mine === latest.current) setProblem((error as Error).message);
    } finally {
      if (mine === latest.current) setBusy(false);
    }
  }

  function submit(e: FormEvent) {
    e.preventDefault();
    ask(question, scope);
  }

  return (
    <>
      <header>
        <div className="wide">
          <div className="title">
            <h1>Rewind</h1>
            <nav>
              <a href="#search" aria-current={view === "search" ? "page" : undefined}>
                Search
              </a>
              <a href="#insights" aria-current={view === "insights" ? "page" : undefined}>
                Insights
              </a>
            </nav>
          </div>
          {view === "search" && (
            <>
              <form onSubmit={submit} role="search">
                <input
                  id="question"
                  type="search"
                  aria-label="Question"
                  placeholder="When did someone leave a bag?"
                  value={question}
                  maxLength={500}
                  onChange={(e) => setQuestion(e.target.value)}
                />
                <select
                  id="scope"
                  aria-label="Where to search"
                  value={scope ?? ""}
                  onChange={(e) => setScope(e.target.value ? Number(e.target.value) : null)}
                >
                  <option value="">All recordings</option>
                  {videos
                    .filter((v) => v.status === "ready")
                    .map((v) => (
                      <option key={v.id} value={v.id}>
                        {plainName(v.name)}
                      </option>
                    ))}
                </select>
                <button disabled={busy || !question.trim()}>{busy ? "Looking" : "Search"}</button>
              </form>
              <div className="suggestions">
                {suggestions.map((s) => (
                  <button
                    key={`${s.question}${s.video_id}`}
                    aria-pressed={question === s.question && scope === s.video_id}
                    onClick={() => ask(s.question, s.video_id)}
                  >
                    {s.question}
                  </button>
                ))}
              </div>
              {isDemo && (
                <p className="small">Demo with recorded real answers. Pick a question above.</p>
              )}
            </>
          )}
        </div>
      </header>

      {view === "insights" && (
        <main className="wide insights">
          <Insights
            videos={videos}
            onPick={(m) => {
              location.hash = "search";
              show(m, false);
            }}
          />
          {Measured && <Measured />}
        </main>
      )}
      <main className="wide" hidden={view !== "search"}>
        {problem && (
          <p className="problem" role="alert">
            {problem}
          </p>
        )}
        <div className="bench">
          <div ref={player}>
            {video && ready ? (
              <Player
                key={video.id}
                video={video}
                events={events}
                zones={zones}
                results={answer?.moments ?? []}
                playing={playing?.video_id === video.id ? playing : null}
                onPick={show}
                onZonesChanged={reload}
              />
            ) : (
              <p className="empty">
                {video
                  ? "This recording is not ready yet."
                  : "Add a recording below to get started."}
              </p>
            )}
          </div>
          {video && ready && <EventLog events={events} playing={playing} onPick={show} />}
          <Results
            answer={answer}
            busy={busy}
            agent={scope !== null}
            playing={playing}
            onPick={show}
          />
        </div>
        <Library
          videos={videos}
          selected={selected}
          onSelect={(id) => {
            setSelected(id);
            setPlaying(null);
          }}
          onChanged={refresh}
        />
      </main>
    </>
  );
}
