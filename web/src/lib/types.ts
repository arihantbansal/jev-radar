/** Shapes of the recorded trace events (written by src/jev_radar/locator.py) and of the player payload. */

export type Box = [number, number, number, number];

export interface Config {
  max_calls: number;
  max_locks: number;
  c: number;
  overlap: number;
  leaf_side: number;
  tau_present: number;
  tau_recrop: number;
  tau_match: number;
  tau_drop: number;
}

export interface UcbRow { node: string; q: number; bonus: number; ucb: number }
interface Base { t_ms: number; calls: number }

export interface StartEvent extends Base { type: "start"; config: Config }
export interface SelectEvent extends Base { type: "select"; node: string; path: string[]; ucb: UcbRow[][] }
export interface BacktrackEvent extends Base { type: "backtrack"; src: string; dst: string; pivot: string; q: number }
export interface ExpandEvent extends Base {
  type: "expand"; node: string; rect: Box;
  children: { id: string; rect: Box; belief: number }[];
  choice: Record<string, number>; nouls: Record<string, number>;
}
export interface LockEvent extends Base {
  type: "lock"; node: string; window: Box; box: Box;
  present: number; match: number; box_confidence: number; passed: boolean;
}
export interface VerifyEvent extends Base {
  type: "verify"; node: string; box: Box; passed: boolean;
  recrop: { present: number };
  blackout: { present: number; match: number; mask: Box; fill: [number, number, number] };
  present_drop: number; center_dist: number;
}
export interface ExplainAwayEvent extends Base { type: "explain_away"; node: string; box: Box; discounted: string[] }
export interface ResultEvent extends Base {
  type: "result"; found: boolean; reason: string;
  box: Box | null; center: [number, number] | null; confidence: number | null;
}

export type TraceEvent =
  | StartEvent | SelectEvent | BacktrackEvent | ExpandEvent
  | LockEvent | VerifyEvent | ExplainAwayEvent | ResultEvent;

/** Everything the browser needs for one scene; built at build time from data/traces/<key>.json. */
export interface SceneTrace {
  key: string;
  label: string;
  model: string;
  credit?: string;
  image: { url: string; width: number; height: number };
  target: { query: string } | { referenceUrl: string };
  gt: Box | null;
  eval: { expected: string; pixelError: number | null; iou: number | null };
  events: [StartEvent, ...TraceEvent[]];
}
