// The one place that talks to the backend. The demo build swaps it for recorded answers from the
// real backend, so the rest of the interface is the same code in both.

export type Box = [number, number, number, number]; // left, top, right, bottom, each 0 to 1
export type Point = [number, number];

export interface Video {
  id: number;
  name: string;
  camera_id: number;
  camera: string;
  started_at: string | null;
  duration_s: number;
  status: "queued" | "processing" | "ready" | "failed";
  progress: number | null;
  error: string | null;
}

export interface Moment {
  kind: "event" | "frame";
  video_id: number;
  video_name: string;
  camera: string;
  t: number;
  t_end: number;
  clock_time: string | null;
  text: string;
  thumb_url: string | null;
  event_id: number | null;
  event_type: string | null;
  box: Box | null;
  margin: number | null;
}

export interface Answer {
  mode: "search" | "agent";
  found: boolean;
  message: string;
  moments: Moment[];
  closest: Moment[];
  steps: string[];
  note: string | null;
}

export interface Zone {
  id: number;
  name: string;
  polygon: Point[];
}

export interface Suggestion {
  question: string;
  video_id: number | null;
}

export interface Api {
  videos(): Promise<Video[]>;
  events(videoId: number): Promise<Moment[]>;
  zones(cameraId: number): Promise<Zone[]>;
  ask(question: string, videoId: number | null): Promise<Answer>;
  fileUrl(video: Video): Promise<string>;
  suggestions(): Promise<Suggestion[]>;
  upload(
    file: File,
    camera: string,
    startedAt: string,
    onSent: (part: number) => void,
  ): Promise<void>;
  retry(videoId: number): Promise<void>;
  saveZone(cameraId: number, name: string, polygon: Point[]): Promise<void>;
  deleteZone(id: number): Promise<void>;
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) throw new Error(await problem(response.status, await response.text()));
  return response.status === 204 ? (undefined as T) : response.json();
}

function problem(status: number, body: string): string {
  try {
    const { detail } = JSON.parse(body);
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) return detail.map((d) => d.msg).join(". ");
  } catch {
    // not JSON
  }
  return `The server answered with error ${status}`;
}

const post = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

const live: Api = {
  videos: () => call("/api/videos"),
  events: (id) => call(`/api/videos/${id}/events`),
  zones: (id) => call(`/api/cameras/${id}/zones`),
  ask: (question, video_id) => call("/api/ask", post({ question, video_id })),
  fileUrl: async (video) => `/api/videos/${video.id}/file`,
  suggestions: async () => [
    { question: "when did someone leave a bag?", video_id: null },
    { question: "a person in a red shirt", video_id: null },
  ],
  retry: (id) => call(`/api/videos/${id}/retry`, { method: "POST" }),
  saveZone: (id, name, polygon) => call(`/api/cameras/${id}/zones`, post({ name, polygon })),
  deleteZone: (id) => call(`/api/zones/${id}`, { method: "DELETE" }),
  upload: (file, camera, startedAt, onSent) =>
    new Promise((resolve, reject) => {
      const query = new URLSearchParams({ name: file.name, camera });
      if (startedAt) query.set("started_at", new Date(startedAt).toISOString());
      // fetch cannot report how much of a body has been sent.
      const request = new XMLHttpRequest();
      request.open("POST", `/api/videos?${query}`);
      request.upload.onprogress = (e) => onSent(e.loaded / e.total);
      request.onerror = () => reject(new Error("The upload was interrupted"));
      request.onload = async () =>
        request.status < 300
          ? resolve()
          : reject(new Error(await problem(request.status, request.responseText)));
      request.send(file);
    }),
};

export const isDemo = import.meta.env.MODE === "demo";
export const api: Api = isDemo ? (await import("./demo")).demo : live;
