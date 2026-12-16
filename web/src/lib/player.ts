/** Browser side of the player: state, input wiring and DOM updates. All layout and motion live in CSS. */
import { clamp, fit, fmt, framesOf, geometry, place, playLabel, progress, railAt, stepText, type Frame, type Rail } from "./replay";
import type { Box, SceneTrace, TraceEvent } from "./types";

const STEP_MS: Record<TraceEvent["type"], number> = {
  start: 700, select: 650, backtrack: 1300, expand: 1100, lock: 1400, verify: 1800, explain_away: 700, result: 1800,
};
const HOLD_MS = 140;
const DRAG_PX = 4;

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

/** Element builder. Strings become text nodes, so trace data is never parsed as HTML. */
function h(tag: string, attrs: Record<string, string> = {}, ...children: (Node | string)[]): HTMLElement {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  el.append(...children);
  return el;
}
const mono = (s: string | number) => h("span", { class: "mono" }, String(s));
const rectText = (r: Box) => mono(r.map(Math.round).join(", "));
const kv = (rows: [string, Node | string][]) => h("dl", { class: "kv" }, ...rows.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]));
const table = (head: string[], rows: { on: boolean; cells: (Node | string)[] }[]) =>
  h("table", {},
    h("thead", {}, h("tr", {}, ...head.map((c, i) => h("th", i ? { class: "num" } : {}, c)))),
    h("tbody", {}, ...rows.map(r => h("tr", r.on ? { class: "on" } : {},
      ...r.cells.map((c, i) => h("td", { class: i === 0 ? "" : i === r.cells.length - 1 ? "num pick" : "num" }, c))))));

export function start(): void {
  const scenes: SceneTrace[] = JSON.parse($("traces").textContent ?? "[]");
  const byKey = new Map(scenes.map(s => [s.key, s]));
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");

  const stage = $("stage"), sceneImg = $<HTMLImageElement>("sceneImg"), focus = $("focus"), marks = $("marks"), gtBox = $("gt");
  const scrub = $("scrub"), timeline = $<HTMLInputElement>("timeline");
  const play = $<HTMLButtonElement>("play"), prev = $<HTMLButtonElement>("prev"), next = $<HTMLButtonElement>("next");
  const answer = $<HTMLInputElement>("answer"), cmp = $("cmp"), splitInput = $<HTMLInputElement>("split");
  const details = $<HTMLDetailsElement>("searchDetails");

  let cur = scenes[0], frames: Frame[] = [], rects: Record<string, Box> = {};
  let step = 0, playing = false, timer = 0, speed = 1, showAnswer = false;
  let split: number | null = null;
  const full = (): Box => [0, 0, cur.image.width, cur.image.height];

  /* ---------- rendering ---------- */
  function renderStage(f: Frame, animate: boolean, snap: boolean) {
    const all = full();
    focus.style.cssText = place(f.focus ?? all, all);
    focus.classList.toggle("whole", !f.focus);
    const boxes = f.siblings.map(b => h("div", { class: `box sib${animate ? " fade" : ""}`, style: place(b, all) }));
    if (f.candidate) {
      let style = place(f.candidate.box, all);
      if (snap && f.lock) {
        const [l, t, w, hh] = geometry(f.lock.window, all);
        style += `;--fl:${l};--ft:${t};--fw:${w};--fh:${hh}`;
      }
      boxes.push(h("div", { class: `box ${f.candidate.ok ? "ok" : "reject"}${snap ? " snap" : ""}`, style }));
    }
    for (const b of f.rejects) boxes.push(h("div", { class: "box reject", style: place(b, all) }));
    marks.replaceChildren(...boxes);
  }

  function cropOf(win: Box, box: Box, kind: string) {
    return h("div", { class: "view small" },
      h("div", { class: "crop", style: fit(win) },
        h("img", { class: "scene-img", src: cur.image.url, alt: "", style: place(full(), win) }),
        h("div", { class: `box ${kind}`, style: place(box, win) })));
  }

  function renderRail(r: Rail) {
    $("title").textContent = r.title;
    $("note").hidden = !r.switching;
    $("sentence").textContent = r.sentence;
    $("meta").textContent = r.meta;
    sceneImg.alt = `${cur.label} scene. ${r.title}.`;
    $("regionView").hidden = r.mode !== "region";
    $("cmpView").hidden = r.mode !== "compare";
    $("rejectView").hidden = r.mode !== "rejects";
    const imgStyle = (win: Box) => place(full(), win);

    if (r.mode === "region") {
      $("regionCrop").style.cssText = fit(r.win);
      $("regionImg").style.cssText = imgStyle(r.win);
      const box = $("regionBox");
      box.hidden = !r.box;
      if (r.box) { box.className = `box ${r.box.ok ? "ok" : "reject"}`; box.style.cssText = place(r.box.box, r.win); }
      $("regionL").textContent = r.left;
      $("regionR").textContent = r.right;
      $("regionR").classList.toggle("mono", r.mono);
    } else if (r.mode === "compare") {
      $("beforeImg").style.cssText = imgStyle(r.win);
      $("afterImg").style.cssText = imgStyle(r.win);
      $("beforeBox").style.cssText = place(r.box, r.win);
      $("mask").style.cssText = `${place(r.mask, r.win)};background:${r.fill}`;
      split ??= r.split;
      setSplit(split, false);
      $("drop").textContent = r.drop;
      $("recrop").textContent = r.recrop;
    } else {
      $("rejects").replaceChildren(...r.items.map(it =>
        h("figure", {}, cropOf(it.win, it.box, "reject"), h("figcaption", { class: "caption" }, it.caption))));
      $("rejects").hidden = !r.items.length;
      $("absentLine").textContent = r.line;
    }
  }

  function renderControls() {
    const n = frames.length;
    timeline.max = String(n - 1);
    timeline.value = String(step);
    timeline.setAttribute("aria-valuetext", stepText(step, n));
    scrub.style.cssText = `--p:${progress(step, n)}%;--segs:${Math.max(1, n - 1)}`;
    $("stepno").textContent = stepText(step, n);
    play.textContent = playLabel(playing, step, n);
    prev.disabled = step === 0;
    next.disabled = step === n - 1;
    answer.disabled = !cur.gt;
    answer.checked = showAnswer && !!cur.gt;
    $("answerLabel").title = cur.gt ? "" : "There is no target in this scene";
    gtBox.hidden = !answer.checked;
  }

  /** The math behind a step. Built only while the disclosure is open. */
  function renderDetails() {
    if (!details.open) return;
    const f = frames[step], e = f.event, cfg = cur.events[0].config, parts: Node[] = [];
    parts.push(h("div", { class: "caption" },
      `Step ${step + 1} of ${frames.length} · ${e.type.replace("_", " ")}`, ...("node" in e ? [" · ", mono(e.node)] : [])));
    if (e.type === "start") {
      parts.push(kv([["Image", mono(`${cur.image.width} × ${cur.image.height} px`)], ["Call budget", String(cfg.max_calls)], ["Exploration c", fmt(cfg.c)], ["Model", cur.model]]));
    } else if (e.type === "expand") {
      const best = Math.max(...e.children.map(c => c.belief));
      parts.push(table(["Tile", "Choice", "Noul", "Belief"], [
        ...e.children.map((c, i) => ({ on: c.belief === best, cells: [mono(c.id), fmt(e.choice[`t${i}`]), fmt(e.nouls[c.id]), fmt(c.belief)] })),
        { on: false, cells: ["None of these", fmt(e.choice.none), "–", "–"] },
      ]));
      parts.push(h("div", { class: "caption" }, "Belief = √(Noul × Choice / max Choice) × (1 − P(none)), then near-leaf explain-away discounts. Region ", rectText(e.rect), "."));
    } else if (e.type === "lock") {
      parts.push(kv([["Presence (Noul)", fmt(e.present)], ["Match (Score)", fmt(e.match)], ["Box confidence", fmt(e.box_confidence)], ["Kept", e.passed ? "Yes" : "No"], ["Window", rectText(e.window)], ["Box", rectText(e.box)]]));
    } else if (e.type === "verify") {
      parts.push(kv([["Re-crop presence", fmt(e.recrop.present)], ["Covered presence", fmt(e.blackout.present)], ["Presence drop", fmt(e.present_drop)], ["Covered match", fmt(e.blackout.match)], ["Re-crop center offset", `${fmt(e.center_dist)}× target`], ["Cover mask", rectText(e.blackout.mask)], ["Fused box", rectText(e.box)]]));
    } else if (e.type === "explain_away") {
      const tiles = e.discounted.length ? h("span", {}, ...e.discounted.flatMap((id, i) => (i ? [" ", mono(id)] : [mono(id)]))) : "None yet";
      parts.push(kv([["Rejected box", rectText(e.box)], ["Discounted tiles", tiles]]));
    } else if (e.type === "result") {
      const ev = cur.eval;
      parts.push(kv(e.found && e.box && e.center
        ? [["Center", mono(`${fmt(e.center[0], 1)}, ${fmt(e.center[1], 1)}`)], ["Confidence", fmt(e.confidence)], ["Box", rectText(e.box)],
          ["Pixel error", ev.pixelError != null ? mono(`${fmt(ev.pixelError, 1)} px`) : "–"], ["IoU", fmt(ev.iou, 3)]]
        : [["Reason", e.reason], ["Candidates checked", String(f.locks.length)], ["Expected", ev.expected]]));
    }
    const s = f.select;
    if ((e.type === "select" || e.type === "backtrack") && s?.ucb.length) {
      if (e.type === "backtrack") {
        parts.push(kv([["Leaving", mono(e.src)], ["Returning to", mono(e.dst)], ["Via", h("span", {}, mono(e.pivot), ` · Q ${fmt(e.q)}`)]]));
      }
      const rows = [...s.ucb[s.ucb.length - 1]].sort((a, b) => b.ucb - a.ucb);
      parts.push(table(["Region", "Q", "Bonus", "UCB"], rows.map(r => ({ on: r.node === s.node, cells: [mono(r.node), fmt(r.q), fmt(r.bonus), fmt(r.ucb)] }))));
      parts.push(h("div", { class: "caption" }, `UCB1-inspired score: Q + c·√(ln(N+1)/(n+1)), c = ${fmt(cfg.c)}.`,
        ...(rects[s.node] ? [" Region ", rectText(rects[s.node]), "."] : [])));
    } else if (e.type === "select") {
      parts.push(h("div", { class: "caption" }, "Region ", rectText(rects[e.node] ?? full()), "."));
    }
    $("detailBody").replaceChildren(...parts);
  }

  /* ---------- navigation ---------- */
  function go(i: number, animate = true) {
    const before = step;
    step = clamp(Math.round(i), 0, frames.length - 1);
    const f = frames[step];
    if (!animate) stage.classList.add("still");
    renderStage(f, animate, animate && step === before + 1 && f.event.type === "lock");
    renderRail(railAt(cur, f));
    renderControls();
    renderDetails();
    if (!animate) {
      void stage.offsetWidth; // commit the jump before transitions come back
      stage.classList.remove("still");
    }
  }

  function schedule() {
    clearTimeout(timer);
    if (!playing) return;
    timer = window.setTimeout(() => {
      if (step >= frames.length - 1) { setPlaying(false); return; }
      go(step + 1);
      schedule();
    }, STEP_MS[frames[step].event.type] / speed);
  }
  function setPlaying(p: boolean) {
    playing = p;
    if (p && step >= frames.length - 1) go(0);
    schedule();
    play.textContent = playLabel(playing, step, frames.length);
  }

  /** Show scene `key` at `at` (negative counts from the end; default: the finished run). */
  function load(key: string, at: number | null = null) {
    const t = byKey.get(key);
    if (!t) return;
    setPlaying(false);
    cur = t;
    ({ frames, rects } = framesOf(t));
    split = null;
    const n = frames.length;
    const s = at == null || Number.isNaN(at) ? n - 1 : at < 0 ? n + at : at;
    const radio = document.querySelector<HTMLInputElement>(`#scenes input[value="${CSS.escape(key)}"]`);
    if (radio) radio.checked = true;
    document.querySelectorAll<HTMLElement>("#runs tbody tr").forEach(tr => tr.classList.toggle("on", tr.dataset.key === key));
    sceneImg.width = t.image.width;
    sceneImg.height = t.image.height;
    document.querySelectorAll<HTMLImageElement>("#stage .scene-img, .rail .scene-img").forEach(img => { img.src = t.image.url; });
    const ref = $<HTMLImageElement>("refImg");
    ref.hidden = !("referenceUrl" in t.target);
    if ("referenceUrl" in t.target) ref.src = t.target.referenceUrl;
    $("refText").hidden = "query" in t.target;
    $("queryText").hidden = !("query" in t.target);
    $("queryText").textContent = "query" in t.target ? `“${t.target.query}”` : "";
    const cred = $("credit");
    cred.hidden = !t.credit;
    cred.textContent = t.credit ?? "";
    if (t.gt) gtBox.style.cssText = place(t.gt, full());
    go(s, false);
  }

  /** Deep link: #run=absent&step=12 (negative steps count from the end). */
  function fromHash(scroll: boolean) {
    const q = new URLSearchParams(location.hash.slice(1));
    const key = q.get("run");
    if (!key || !byKey.has(key)) return;
    load(key, q.has("step") ? Number(q.get("step")) : null);
    if (scroll) document.querySelector(".toolbar")?.scrollIntoView({ behavior: reduced.matches ? "auto" : "smooth", block: "start" });
  }

  /* ---------- before/after comparison ---------- */
  function setSplit(p: number, animate: boolean) {
    split = clamp(p, 0, 100);
    cmp.classList.toggle("anim", animate);
    cmp.style.setProperty("--split", `${split}%`);
    splitInput.value = String(split);
  }

  // A tap moves the divider, a drag follows the pointer, a still press covers the target until release.
  let press: { x: number; base: number; moved: boolean; held: boolean; timer: number } | null = null;
  splitInput.addEventListener("pointerdown", ev => {
    const base = split ?? 50;
    press = { x: ev.clientX, base, moved: false, held: false, timer: 0 };
    press.timer = window.setTimeout(() => { if (press && !press.moved) { press.held = true; setSplit(0, true); } }, HOLD_MS);
  });
  splitInput.addEventListener("pointermove", ev => {
    if (press && !press.held && !press.moved && Math.abs(ev.clientX - press.x) > DRAG_PX) press.moved = true;
  });
  splitInput.addEventListener("input", () => {
    if (!press) setSplit(Number(splitInput.value), true); // keyboard
    else if (press.moved) setSplit(Number(splitInput.value), false);
  });
  const release = () => {
    if (!press) return;
    clearTimeout(press.timer);
    if (press.held) setSplit(press.base, true);
    else if (!press.moved) setSplit(Number(splitInput.value), true);
    press = null;
  };
  // On the window: the press may end outside the comparison.
  addEventListener("pointerup", release);
  addEventListener("pointercancel", release);
  let keyBase: number | null = null;
  splitInput.addEventListener("keydown", ev => {
    if (ev.key === " " || ev.key === "Enter") {
      ev.preventDefault(); ev.stopPropagation();
      if (!ev.repeat) { keyBase = split; setSplit(0, true); }
    }
  });
  splitInput.addEventListener("keyup", ev => {
    if ((ev.key === " " || ev.key === "Enter") && keyBase != null) { setSplit(keyBase, true); keyBase = null; }
  });

  /* ---------- wiring ---------- */
  function selectScene(key: string) {
    load(key);
    history.replaceState(null, "", `#run=${key}`);
  }

  $("scenes").addEventListener("change", ev => selectScene((ev.target as HTMLInputElement).value));
  document.querySelectorAll<HTMLElement>("#runs tbody tr").forEach(tr => {
    tr.addEventListener("click", ev => {
      const k = tr.dataset.key;
      if (!k || !byKey.has(k)) return;
      ev.preventDefault();
      selectScene(k);
      document.querySelector(".toolbar")?.scrollIntoView({ behavior: reduced.matches ? "auto" : "smooth", block: "start" });
    });
  });
  $("speed").addEventListener("change", ev => { speed = Number((ev.target as HTMLInputElement).value); schedule(); });
  timeline.addEventListener("input", () => { setPlaying(false); go(Number(timeline.value)); });
  play.addEventListener("click", () => setPlaying(!playing));
  prev.addEventListener("click", () => { setPlaying(false); go(step - 1); });
  next.addEventListener("click", () => { setPlaying(false); go(step + 1); });
  answer.addEventListener("change", () => { showAnswer = answer.checked; gtBox.hidden = !answer.checked; });
  details.addEventListener("toggle", renderDetails);
  addEventListener("hashchange", () => fromHash(true));

  document.addEventListener("keydown", ev => {
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
    const t = ev.target as Element;
    if (t.closest("summary, textarea, select, input[type=text]")) return;
    // Ranges and radios own their arrow keys; checkboxes own Space.
    const ownsArrows = t.matches("input[type=range], input[type=radio]");
    if (ev.key === " ") {
      if (t.matches("input[type=checkbox]")) return;
      ev.preventDefault();
      if (!ev.repeat) setPlaying(!playing);
    } else if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
      if (ownsArrows) return;
      ev.preventDefault(); setPlaying(false); go(step + (ev.key === "ArrowRight" ? 1 : -1));
    } else if (/^[1-9]$/.test(ev.key) && scenes[Number(ev.key) - 1]) {
      selectScene(scenes[Number(ev.key) - 1].key);
    }
  });

  // Warm the cache for the other scenes once the first one is on screen.
  addEventListener("load", () => { for (const s of scenes) new Image().src = s.image.url; }, { once: true });

  ({ frames, rects } = framesOf(cur));
  step = frames.length - 1;
  split = $("cmpView").hidden ? null : Number(splitInput.value);
  if (location.hash) fromHash(false);
}
