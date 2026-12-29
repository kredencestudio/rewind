// Plays back answers that the real backend gave, so the interface can be tried without a server.

import type { Answer, Api, Moment, Suggestion, Video, Zone } from "./api";
import type { Report } from "./Measured";

interface Recording {
  videos: Video[];
  events: Record<number, Moment[]>;
  zones: Record<number, Zone[]>;
  answers: (Suggestion & { answer: Answer })[];
  suggestions: Suggestion[];
  report: Report;
}

const load = <T,>(name: string): Promise<T> => fetch(`./demo/${name}.json`).then((r) => r.json());
const recording = load<Recording>("recording");
export const report = recording.then((r) => r.report);

const words = (text: string) => text.toLowerCase().replace(/[^a-z ]/g, "").split(/\s+/).join(" ").trim();
const off = () => Promise.reject(new Error("This needs the full app. The demo only plays back."));

// Loaded whole, because a page host may not support jumping to the middle of a file.
const files: Record<number, Promise<string>> = {};
const download = async (id: number) =>
  URL.createObjectURL(await (await fetch(`./demo/${id}.mp4`)).blob());

export const demo: Api = {
  videos: async () => (await recording).videos,
  events: async (id) => (await recording).events[id] ?? [],
  zones: async (id) => (await recording).zones[id] ?? [],
  suggestions: async () => (await recording).suggestions,
  fileUrl: (video) => (files[video.id] ??= download(video.id)),
  ask: async (question, videoId) => {
    const { answers } = await recording;
    const match = answers.find(
      (a) => words(a.question) === words(question) && a.video_id === videoId,
    );
    if (!match)
      throw new Error(
        "This demo has no server, so it can only answer the questions recorded for it. Pick one of the suggestions.",
      );
    return match.answer;
  },
  upload: off,
  retry: off,
  saveZone: off,
  deleteZone: off,
};
