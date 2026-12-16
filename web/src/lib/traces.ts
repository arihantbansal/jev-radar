/**
 * Build-time loader: reads the recorded traces in ../data/traces and resolves their images to
 * hashed asset URLs. Only the page frontmatter imports this; the browser gets the slim SceneTrace.
 */
import type { Box, SceneTrace, StartEvent, TraceEvent } from "./types";

interface RecordedTrace {
  image: { path: string; width: number; height: number };
  target: { mode: "reference" | "query"; query: string | null; reference: string | null };
  model: string;
  events: TraceEvent[];
  result: { found: boolean };
  metrics: { calls: number; wall_ms: number; cost_usd: number };
  eval: { gt_box: Box | null; expected: string; pixel_error?: number | null; iou?: number };
}

const ROOT = "../../../";
const files = import.meta.glob<RecordedTrace>("../../../data/traces/*.json", { eager: true, import: "default" });
const images = import.meta.glob<string>(
  ["../../../assets/*.{jpg,png}", "../../../data/scenes/*.{jpg,png}", "../../../data/external/*.{jpg,png}"],
  { eager: true, query: "?url", import: "default" },
);

/** Display order, short names, optional credit, and whether external assets are optional. */
const SCENES: { key: string; label: string; credit?: string; optional?: boolean }[] = [
  { key: "wall", label: "Original" },
  { key: "absent", label: "Logo removed" },
  { key: "relocated", label: "Logo moved" },
  { key: "dashboard", label: "Dashboard" },
  { key: "dashboard-query", label: "Text search" },
  { key: "pip", label: "Where's Pip?", credit: "Scene by @dave8172 · Where's Pip? (quirkyagents.com)", optional: true },
];

function maybeImageUrl(path: string): string | undefined {
  return images[ROOT + path];
}

function imageUrl(path: string): string {
  const url = maybeImageUrl(path);
  if (!url) throw new Error(`Trace image ${path} is missing; run \`uv run jev-radar scenes\` or restore the missing asset from Git.`);
  return url;
}

function recorded(key: string): RecordedTrace {
  const t = files[`${ROOT}data/traces/${key}.json`];
  if (!t) throw new Error(`data/traces/${key}.json is missing; record it with \`uv run jev-radar bench ${key}\`.`);
  return t;
}

const unlabeled = Object.keys(files)
  .map(p => p.slice(p.lastIndexOf("/") + 1, -".json".length))
  .filter(k => !SCENES.some(s => s.key === k));
if (unlabeled.length) throw new Error(`Add a label for ${unlabeled.join(", ")} to SCENES in web/src/lib/traces.ts.`);

const available = SCENES.filter(s => {
  if (!s.optional) return true;
  const t = files[`${ROOT}data/traces/${s.key}.json`];
  if (!t) return false;
  if (!maybeImageUrl(t.image.path)) return false;
  if (t.target.mode === "reference" && !maybeImageUrl(t.target.reference ?? "")) return false;
  return true;
});

export const scenes: SceneTrace[] = available.map(({ key, label, credit }) => {
  const t = recorded(key);
  if (t.events[0]?.type !== "start") throw new Error(`data/traces/${key}.json must open with a start event.`);
  return {
    key,
    label,
    model: t.model,
    ...(credit ? { credit } : {}),
    image: { url: imageUrl(t.image.path), width: t.image.width, height: t.image.height },
    target: t.target.mode === "query" ? { query: t.target.query ?? "" } : { referenceUrl: imageUrl(t.target.reference ?? "") },
    gt: t.eval.gt_box,
    eval: { expected: t.eval.expected, pixelError: t.eval.pixel_error ?? null, iou: t.eval.iou ?? null },
    events: t.events as [StartEvent, ...TraceEvent[]],
  };
});

export const runs = available.map(({ key, label }) => {
  const t = recorded(key);
  return { key, label, found: t.result.found, ...t.metrics, pixelError: t.eval.pixel_error ?? null };
});

export const config = scenes[0].events[0].config;
