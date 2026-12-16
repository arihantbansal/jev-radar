/**
 * Pure replay model shared by the build (initial HTML) and the browser (every later step).
 * No DOM access here: given a trace and a step, say what the stage and the rail show.
 */
import type { Box, LockEvent, SceneTrace, SelectEvent, TraceEvent, VerifyEvent } from "./types";

export const PREVIEW_ASPECT = 6 / 5;

export const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
export const fmt = (v: number | null | undefined, digits = 2) => (v == null ? "–" : v.toFixed(digits));
export const callCount = (n: number) => `${n} ${n === 1 ? "call" : "calls"}`;

/** What one step of the search shows. */
export interface Frame {
  event: TraceEvent;
  /** The region in focus; null means the whole image with no outline. */
  focus: Box | null;
  siblings: Box[];
  candidate: { box: Box; ok: boolean } | null;
  rejects: Box[];
  lock: LockEvent | null;
  verify: VerifyEvent | null;
  select: SelectEvent | null;
  locks: LockEvent[];
}

/** Replays the trace once into one Frame per event, plus every node's rectangle. */
export function framesOf(t: SceneTrace): { frames: Frame[]; rects: Record<string, Box> } {
  const rects: Record<string, Box> = { n0: [0, 0, t.image.width, t.image.height] };
  let lock: LockEvent | null = null, verify: VerifyEvent | null = null, select: SelectEvent | null = null;
  const locks: LockEvent[] = [];
  const frames = t.events.map((e): Frame => {
    let focus: Box | null = null, siblings: Box[] = [], candidate: Frame["candidate"] = null, rejects: Box[] = [];
    switch (e.type) {
      case "select":
        select = e;
        if (e.path.length > 1) focus = rects[e.node] ?? null;
        break;
      case "expand":
        for (const c of e.children) rects[c.id] = c.rect;
        if (e.node !== "n0") focus = e.rect;
        siblings = e.children.map(c => c.rect);
        break;
      case "backtrack":
        focus = rects[e.dst] ?? null;
        break;
      case "lock":
        lock = e; verify = null; locks.push(e);
        focus = e.window; candidate = { box: e.box, ok: e.passed };
        break;
      case "explain_away":
        focus = lock?.window ?? null; candidate = { box: e.box, ok: false };
        break;
      case "verify":
        verify = e;
        focus = lock?.window ?? null; candidate = { box: e.box, ok: e.passed };
        break;
      case "result":
        if (e.found && e.box) { focus = lock?.window ?? null; candidate = { box: e.box, ok: true }; }
        else rejects = locks.map(l => l.box);
        break;
    }
    return { event: e, focus, siblings, candidate, rejects, lock, verify, select, locks: [...locks] };
  });
  return { frames, rects };
}

function describe(t: SceneTrace, f: Frame): { title: string; sentence: string; switching?: boolean } {
  const e = f.event;
  switch (e.type) {
    case "start":
      return {
        title: "Scanning the image",
        sentence: `Jev gets the full image and ${"query" in t.target ? "a short description" : "a reference picture"}, with a budget of ${callCount(e.config.max_calls)}.`,
      };
    case "select":
      return e.path.length > 1
        ? { title: "Comparing regions", sentence: "Jev zooms into the region that looks most promising." }
        : { title: "Scanning the image", sentence: "Jev begins with the whole image as a single region." };
    case "expand":
      return { title: "Comparing regions", sentence: `Jev splits this region into ${e.children.length} overlapping tiles and rates how likely each one is to hold the target.` };
    case "backtrack":
      return { title: "Comparing regions", sentence: "This branch scored lower than expected, so Jev returns to a region it had set aside.", switching: true };
    case "lock":
      return {
        title: "Checking a match",
        sentence: e.passed
          ? `At full resolution Jev draws a box around a likely match, with a presence score of ${fmt(e.present)}.`
          : `Up close this spot looks less convincing, with a presence score of ${fmt(e.present)}, so Jev moves on.`,
      };
    case "explain_away":
      return { title: "Checking a match", sentence: "Jev sets this spot aside and trusts overlapping regions a little less." };
    case "verify":
      return { title: "Testing the result", sentence: "Jev covers the box with nearby background to see whether the target disappears." };
    case "result": {
      if (e.found) return { title: "Target found", sentence: "Jev found the target, and covering it made the presence score collapse." };
      const k = f.locks.length;
      return {
        title: "No match found in budget",
        sentence: k
          ? `Jev checked ${k} possible ${k === 1 ? "match" : "matches"} and none held up before the call budget ran out.`
          : "No region looked strong enough to check closely, so Jev abstained.",
      };
    }
  }
}

/** A crop window of the preview's aspect, centered on `b`, large enough to show context. */
export function insetWindow(b: Box, W: number, H: number, aspect = PREVIEW_ASPECT): Box {
  const h = Math.min(Math.max(110, 6 * Math.max(b[2] - b[0], b[3] - b[1])), H, W / aspect), w = h * aspect;
  const x0 = clamp((b[0] + b[2]) / 2 - w / 2, 0, W - w), y0 = clamp((b[1] + b[3]) / 2 - h / 2, 0, H - h);
  return [x0, y0, x0 + w, y0 + h];
}

export type Rail = {
  title: string;
  sentence: string;
  switching: boolean;
  meta: string;
} & (
  | { mode: "region"; win: Box; box: { box: Box; ok: boolean } | null; left: string; right: string; mono: boolean }
  | { mode: "compare"; win: Box; box: Box; mask: Box; fill: string; drop: string; recrop: string; split: number }
  | { mode: "rejects"; items: { win: Box; box: Box; caption: string }[]; line: string }
);

export function railAt(t: SceneTrace, f: Frame): Rail {
  const e = f.event, W = t.image.width, H = t.image.height;
  const { title, sentence, switching = false } = describe(t, f);
  const base = { title, sentence, switching, meta: `${callCount(e.calls)} · ${(e.t_ms / 1000).toFixed(1)} s` };
  const V = f.verify, L = f.lock;

  if (V && L && (e.type === "verify" || (e.type === "result" && e.found))) {
    const win = insetWindow(V.box, W, H), from = L.present, to = V.blackout.present;
    return {
      ...base, mode: "compare", win, box: V.box, mask: V.blackout.mask,
      fill: `rgb(${V.blackout.fill.map(Number).join(", ")})`,
      drop: to < from
        ? `Presence score ${V.passed ? "fell" : "only fell"} from ${fmt(from)} to ${fmt(to)}.`
        : `Presence score stayed at ${fmt(to)} instead of falling from ${fmt(from)}.`,
      recrop: `Re-crop check: ${fmt(V.recrop.present)}`,
      // Rest the divider just right of the target so the uncovered target is visible at a glance.
      split: clamp(((V.box[2] - win[0]) / (win[2] - win[0])) * 100 + 12, 55, 90),
    };
  }
  if (e.type === "result" && !e.found) {
    return {
      ...base, mode: "rejects",
      items: f.locks.map(l => ({ win: insetWindow(l.box, W, H), box: l.box, caption: `Presence ${fmt(l.present)}` })),
      line: `No match found within ${callCount(e.calls)}.`,
    };
  }
  if (L && (e.type === "lock" || e.type === "explain_away")) {
    const ok = !!f.candidate?.ok;
    return {
      ...base, mode: "region", win: insetWindow(L.box, W, H), box: { box: L.box, ok },
      left: ok ? "Possible match" : "Not the target", right: `Presence ${fmt(L.present)}`, mono: false,
    };
  }
  const win = f.focus ?? [0, 0, W, H];
  return {
    ...base, mode: "region", win, box: null,
    left: f.focus ? "Current region" : "Whole image",
    right: `${Math.round(win[2] - win[0])} × ${Math.round(win[3] - win[1])} px`, mono: true,
  };
}

const pct = (v: number) => `${+(v * 100).toFixed(4)}%`;

/** Left, top, width, height of rectangle `r` (image px) as percentages of an element showing exactly `win`. */
export function geometry(r: Box, win: Box): [string, string, string, string] {
  const w = win[2] - win[0], h = win[3] - win[1];
  return [pct((r[0] - win[0]) / w), pct((r[1] - win[1]) / h), pct((r[2] - r[0]) / w), pct((r[3] - r[1]) / h)];
}

/** Inline style placing rectangle `r` (image px) inside an element that shows exactly `win`. */
export function place(r: Box, win: Box): string {
  const [l, t, w, h] = geometry(r, win);
  return `left:${l};top:${t};width:${w};height:${h}`;
}

/** Inline style that letterboxes a window of any aspect inside a view of `aspect` (width / height). */
export function fit(win: Box, aspect = PREVIEW_ASPECT): string {
  const ratio = (win[2] - win[0]) / (win[3] - win[1]);
  const [w, h] = ratio >= aspect ? [1, aspect / ratio] : [ratio / aspect, 1];
  return `left:${pct((1 - w) / 2)};top:${pct((1 - h) / 2)};width:${pct(w)};height:${pct(h)}`;
}

export const progress = (step: number, n: number) => (n > 1 ? (step / (n - 1)) * 100 : 0);
export const stepText = (step: number, n: number) => `Step ${step + 1} of ${n}`;
export const playLabel = (playing: boolean, step: number, n: number) =>
  playing ? "Pause" : step === 0 || step === n - 1 ? "Replay search" : "Resume";
