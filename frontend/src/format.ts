import type { Moment } from "./api";

export function offset(seconds: number): string {
  const whole = Math.floor(seconds);
  const two = (n: number) => String(n).padStart(2, "0");
  const hours = Math.floor(whole / 3600);
  const rest = `${hours ? two(Math.floor(whole / 60) % 60) : Math.floor(whole / 60)}:${two(whole % 60)}`;
  return hours ? `${hours}:${rest}` : rest;
}

export function clock(iso: string): string {
  return new Date(iso).toLocaleString(undefined, {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export const LANES = [
  { name: "Objects", types: ["object_left", "object_removed"] },
  { name: "Zones", types: ["zone_entered"] },
  { name: "People", types: ["person_appeared", "person_gone"] },
];

export const isObject = (m: Moment) => LANES[0].types.includes(m.event_type ?? "");
export const plainName = (name: string) => name.replace(/\.\w+$/, "").replace(/-/g, " ");
