"""UCB-Box: zero-segmentation visual search with Jev's Choice, Noul, Score and Box.

The image is never thresholded or segmented. Every judgment about where the
target is comes from Jev; code only owns geometry, bandit bookkeeping and policy.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageOps

from .client import MAX_SIDE, USD_PER_INPUT_TOKEN, Assets, CallRecord, JevBackend
from .quadtree import Node, Rect, SearchTree

SCORE_LEVELS = [
    "Nothing in the image resembles the target.",
    "Something shares a general look or a few elements with the target, but it is a different design or object.",
    "Something is very close to the target, with minor differences.",
    "The target itself is clearly present.",
]


@dataclass(frozen=True)
class Target:
    """What to look for: a reference picture, or a natural-language description."""

    reference: Image.Image | None = None
    query: str | None = None

    def __post_init__(self) -> None:
        if (self.reference is None) == (self.query is None):
            raise ValueError("give exactly one of reference or query")

    @property
    def mode(self) -> str:
        return "reference" if self.reference is not None else "query"

    @staticmethod
    def from_reference(img: Image.Image) -> Target:
        """Polarity-invariant strip: the reference beside its inverted grayscale twin."""
        img = img.convert("RGB")
        side = 400
        img = ImageOps.pad(img, (side, side), color=img.getpixel((0, 0)))
        inv = ImageOps.invert(ImageOps.grayscale(img)).convert("RGB")
        strip = Image.new("RGB", (2 * side, side))
        strip.paste(img, (0, 0))
        strip.paste(inv, (side, 0))
        return Target(reference=strip)

    def noun(self) -> str:
        if self.mode == "reference":
            return (
                "a copy of the target design shown in `reference` (left half: original colors; "
                "right half: the same design in inverted grayscale)"
            )
        return f"the target: {self.query}"

    def tolerance(self) -> str:
        if self.mode == "reference":
            return (
                "In the scene the copy is small and may be drawn in any color or tint, possibly as a thin outline. "
                "Objects that only share a general style or a few elements with it do not count; only the same design counts."
            )
        return "Only an object that fits this description counts."

    def state(self, assets: Assets) -> dict[str, Any]:
        if self.reference is None:
            return {"target_description": self.query}
        return {"reference": assets.add(self.reference, "ref")}


@dataclass
class Config:
    max_calls: int = 18
    max_locks: int = 4
    c: float = 0.35
    overlap: float = 0.3
    leaf_side: int = 300
    expand_long_side: int = 1024
    lock_scale: float = 3.0
    lock_pad: float = 0.12
    recrop_px: int = 720
    tau_present: float = 0.70
    tau_recrop: float = 0.60
    tau_match: float = 0.55
    tau_drop: float = 0.15
    center_tol: float = 1.0  # max lock-vs-recrop center distance, in target sizes
    q_floor: float = 0.15
    explain_away: float = 0.5  # belief multiplier for open tiles holding an already-rejected box


@dataclass
class Result:
    found: bool
    reason: str
    box: list[float] | None = None
    center: list[float] | None = None
    confidence: float | None = None
    node: str | None = None


def _expected(score: dict[str, Any]) -> float:
    return float(score["score"]) / (len(SCORE_LEVELS) - 1)


def _box_px(box: dict[str, float], window: Rect) -> list[float]:
    return [
        window.x0 + box["left"] * window.w,
        window.y0 + box["top"] * window.h,
        window.x0 + box["right"] * window.w,
        window.y0 + box["bottom"] * window.h,
    ]


def _center(b: list[float]) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def local_background(img: Image.Image, box: Rect, ring: int = 6) -> tuple[int, int, int]:
    """Median color of a thin ring around `box`: the fill for a counterfactual blackout."""
    arr = np.asarray(img.convert("RGB"))
    H, W = arr.shape[:2]
    x0, y0 = max(0, box.x0 - ring), max(0, box.y0 - ring)
    x1, y1 = min(W, box.x1 + ring), min(H, box.y1 + ring)
    patch = arr[y0:y1, x0:x1].reshape(-1, 3)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = (xx >= box.x0) & (xx < box.x1) & (yy >= box.y0) & (yy < box.y1)
    ring_px = patch[~inside.reshape(-1)]
    if ring_px.size == 0:
        return (0, 0, 0)
    med = np.median(ring_px, axis=0)
    return int(med[0]), int(med[1]), int(med[2])


def _scaled(img: Image.Image, scale: float) -> Image.Image:
    w, h = img.size
    scale = min(scale, MAX_SIDE / max(w, h))
    if abs(scale - 1.0) < 1e-3:
        return img
    return img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)


@dataclass
class Locator:
    backend: JevBackend
    image: Image.Image
    target: Target
    config: Config = field(default_factory=Config)
    on_event: Callable[[dict[str, Any]], None] | None = None

    def __post_init__(self) -> None:
        self.image = self.image.convert("RGB")
        W, H = self.image.size
        self.bounds = Rect(0, 0, W, H)
        self.tree = SearchTree(self.bounds, c=self.config.c, overlap=self.config.overlap, leaf_side=self.config.leaf_side)
        self.events: list[dict[str, Any]] = []
        self.calls: list[CallRecord] = []
        self._t0 = time.perf_counter()
        self._locks = 0
        self._calls_lock = Lock()
        self._rejected: list[list[float]] = []
        self._wall_ms: float | None = None

    # -- bookkeeping -------------------------------------------------------

    def _ask(self, purpose: str, state: Any, questions: dict, assets: Assets) -> dict[str, Any]:
        rec = self.backend.ask(purpose, state, questions, assets)
        with self._calls_lock:
            self.calls.append(rec)
        return rec.answers

    def _emit(self, type_: str, **data: Any) -> None:
        ev = {
            "type": type_,
            "t_ms": round((time.perf_counter() - self._t0) * 1000, 1),
            "calls": len(self.calls),
            "input_tokens": sum(c.input_tokens for c in self.calls),
            **data,
        }
        self.events.append(ev)
        if self.on_event:
            self.on_event(ev)

    # -- Jev judgments -----------------------------------------------------

    def expand(self, node: Node) -> tuple[list[Node], float]:
        """Choice over overlapping child tiles plus one companion Noul per tile, in one request."""
        rects = self.tree.child_rects(node)
        assets = Assets()
        state = self.target.state(assets)
        tiles = {}
        for i, r in enumerate(rects):
            crop = self.image.crop((r.x0, r.y0, r.x1, r.y1))
            tiles[f"t{i}"] = assets.add(_scaled(crop, max(1.0, self.config.expand_long_side / max(r.w, r.h))), f"t{i}")
        state["tiles"] = tiles
        noun, tol = self.target.noun(), self.target.tolerance()
        questions: dict[str, dict[str, Any]] = {
            "pick": {
                "type": "choice",
                "instructions": f"At most one tile in `tiles` contains {noun}. {tol} Which tile contains it?",
                "criteria": {k: f"The tile `tiles.{k}`" for k in tiles} | {"none": "No tile contains it."},
            }
        }
        for k in tiles:
            questions[f"has_{k}"] = {"type": "noul", "instructions": f"Does `tiles.{k}` contain {noun}? {tol}"}
        ans = self._ask(f"expand:{node.id}", state, questions, assets)
        probs = ans["pick"]["probabilities"]
        p_none = float(probs.get("none", 0.0))
        p_max = max(float(probs[k]) for k in tiles) or 1e-9
        nouls = [float(ans[f"has_{k}"]["noul"]) for k in tiles]
        rel = [float(probs[k]) / p_max for k in tiles]
        # Choice ranks the tiles against each other; the companion Noul judges each tile alone.
        beliefs = [math.sqrt(n * r) * (1 - p_none) for n, r in zip(nouls, rel)]
        beliefs = [b * self._discount(r) for b, r in zip(beliefs, rects)]
        kids = self.tree.expand(node, beliefs)
        self._emit(
            "expand",
            node=node.id,
            rect=node.rect.as_list(),
            children=[k.to_json() for k in kids],
            choice={k: round(float(v), 4) for k, v in probs.items()},
            choice_confidence=ans["pick"].get("confidence"),
            nouls=dict(zip([k.id for k in kids], nouls)),
        )
        return kids, max(beliefs)

    def _present_match_box(self, crop: Image.Image, purpose: str, with_box: bool = True) -> dict[str, Any]:
        assets = Assets()
        state = self.target.state(assets)
        state["crop"] = assets.add(crop, "crop")
        noun, tol = self.target.noun(), self.target.tolerance()
        questions: dict[str, dict[str, Any]] = {
            "present": {"type": "noul", "instructions": f"Does `crop` contain {noun}? {tol}"},
            "match": {
                "type": "score",
                "instructions": f"How closely does the best candidate in `crop` match {noun}? {tol}",
                "criteria": SCORE_LEVELS,
            },
        }
        if with_box:
            questions["loc"] = {"type": "box", "instructions": f"the single object in `crop` that is {noun}"}
        ans = self._ask(purpose, state, questions, assets)
        out = {"present": float(ans["present"]["noul"]), "match": round(_expected(ans["match"]), 4)}
        if with_box:
            out["box_frac"] = ans["loc"]["box"]
            out["box_confidence"] = float(ans["loc"]["confidence"])
        return out

    def lock(self, node: Node) -> dict[str, Any]:
        """Native-scale lock: upscale the leaf so the target is many pixels wide, then Box + Noul + Score."""
        cfg = self.config
        window = node.rect.pad(cfg.lock_pad, self.bounds)
        crop = _scaled(self.image.crop((window.x0, window.y0, window.x1, window.y1)), cfg.lock_scale)
        r = self._present_match_box(crop, f"lock:{node.id}")
        r["window"] = window.as_list()
        r["box"] = [round(v, 1) for v in _box_px(r["box_frac"], window)]
        r["passed"] = r["present"] >= cfg.tau_present and r["match"] >= cfg.tau_match
        return r

    def verify(self, node: Node, lk: dict[str, Any]) -> dict[str, Any]:
        """Re-crop agreement and counterfactual blackout, sent as two concurrent requests."""
        cfg = self.config
        b = lk["box"]
        bw, bh = b[2] - b[0], b[3] - b[1]
        size = max(bw, bh, 1.0)
        cx, cy = _center(b)
        side = int(min(max(170, 6 * size), self.bounds.w, self.bounds.h))
        x0 = int(min(max(0, cx - side / 2), self.bounds.w - side))
        y0 = int(min(max(0, cy - side / 2), self.bounds.h - side))
        rwin = Rect(x0, y0, x0 + side, y0 + side)
        recrop = _scaled(self.image.crop((x0, y0, x0 + side, y0 + side)), cfg.recrop_px / side)

        window = Rect(*lk["window"])
        mask = Rect(math.floor(b[0]), math.floor(b[1]), math.ceil(b[2]), math.ceil(b[3])).pad(0.25, self.bounds)
        fill = local_background(self.image, mask)
        blacked = self.image.copy()
        blacked.paste(fill, (mask.x0, mask.y0, mask.x1, mask.y1))
        blacked = _scaled(blacked.crop((window.x0, window.y0, window.x1, window.y1)), cfg.lock_scale)

        with ThreadPoolExecutor(2) as ex:
            f_re = ex.submit(self._present_match_box, recrop, f"recrop:{node.id}")
            f_bo = ex.submit(self._present_match_box, blacked, f"blackout:{node.id}", False)
            re, bo = f_re.result(), f_bo.result()
        re["window"] = rwin.as_list()
        re["box"] = [round(v, 1) for v in _box_px(re["box_frac"], rwin)]
        dist = math.dist(_center(lk["box"]), _center(re["box"])) / size
        drop = lk["present"] - bo["present"]
        match_drop = lk["match"] - bo["match"]
        passed = re["present"] >= cfg.tau_recrop and dist <= cfg.center_tol and drop >= cfg.tau_drop
        wl, wr = lk["box_confidence"], re["box_confidence"]
        fused = [(wl * p + wr * q) / (wl + wr or 1) for p, q in zip(lk["box"], re["box"])]
        return {
            "recrop": re,
            "blackout": {"mask": mask.as_list(), "fill": list(fill), **bo},
            "center_dist": round(dist, 3),
            "present_drop": round(drop, 4),
            "match_drop": round(match_drop, 4),
            "box": [round(v, 1) for v in fused],
            "passed": passed,
        }

    @staticmethod
    def _holds(rect: Rect, box: list[float]) -> bool:
        cx, cy = _center(box)
        return rect.x0 <= cx < rect.x1 and rect.y0 <= cy < rect.y1

    def _discount(self, rect: Rect) -> float:
        """Belief multiplier for a tile holding candidates already rejected (explained away)."""
        return self.config.explain_away ** sum(self._holds(rect, b) for b in self._rejected)

    def _reject(self, node: Node, path: list[Node], box: list[float]) -> None:
        node.status = "rejected"
        self.tree.backprop(path, 0.0)
        self._rejected.append(box)
        hit = []
        for n in self.tree.nodes.values():
            if n.status == "open" and self._holds(n.rect, box):
                n.belief *= self.config.explain_away
                hit.append(n.id)
        self._emit("explain_away", node=node.id, box=box, discounted=hit)

    # -- search loop -------------------------------------------------------

    def run(self) -> Result:
        cfg = self.config
        W, H = self.image.size
        self._emit("start", image=[W, H], mode=self.target.mode, query=self.target.query, config=asdict(cfg))
        result: Result | None = None
        while result is None:
            if len(self.calls) >= cfg.max_calls:
                result = Result(False, "call budget exhausted")
                break
            sel = self.tree.select()
            if sel is None:
                result = Result(False, "every branch explored and rejected")
                break
            path, tables = sel
            node = path[-1]
            back, pivot = self.tree.is_backtrack(node)
            self._emit(
                "select",
                node=node.id,
                path=[n.id for n in path],
                ucb=[[r.to_json() for r in rows] for rows in tables],
            )
            if back:
                self._emit("backtrack", src=self.tree.last_evaluated, dst=node.id, pivot=pivot, q=round(node.q, 4))
            if node is not self.tree.root and node.q < cfg.q_floor:
                result = Result(False, f"best remaining branch belief {node.q:.3f} is below the {cfg.q_floor} floor")
                break
            self.tree.last_evaluated = node.id
            if not self.tree.is_leaf(node):
                _, reward = self.expand(node)
                self.tree.backprop(path, reward)
                continue
            if self._locks >= cfg.max_locks:
                result = Result(False, f"{cfg.max_locks} lock attempts rejected")
                break
            self._locks += 1
            lk = self.lock(node)
            self._emit("lock", node=node.id, **{k: v for k, v in lk.items() if k != "box_frac"})
            if not lk["passed"]:
                self._reject(node, path, lk["box"])
                continue
            if len(self.calls) + 2 > cfg.max_calls:
                result = Result(False, "call budget exhausted before verification")
                break
            vf = self.verify(node, lk)
            self._emit(
                "verify",
                node=node.id,
                **{k: v for k, v in vf.items() if k not in ("recrop", "blackout")},
                recrop={k: v for k, v in vf["recrop"].items() if k != "box_frac"},
                blackout=vf["blackout"],
            )
            if vf["passed"]:
                node.status = "locked"
                conf = min(lk["present"], vf["recrop"]["present"])
                center = [round(v, 2) for v in _center(vf["box"])]
                result = Result(True, "locked and verified", vf["box"], center, round(conf, 4), node.id)
            else:
                self._reject(node, path, lk["box"])
        self._wall_ms = (time.perf_counter() - self._t0) * 1000
        self._emit("result", **asdict(result))
        return result

    def metrics(self) -> dict[str, Any]:
        tokens = sum(c.input_tokens for c in self.calls)
        return {
            "calls": len(self.calls),
            "wall_ms": round(self._wall_ms if self._wall_ms is not None else (time.perf_counter() - self._t0) * 1000, 1),
            "api_latency_ms": round(sum(c.latency_ms for c in self.calls), 1),
            "input_tokens": tokens,
            "output_tokens": sum(c.output_tokens for c in self.calls),
            "cost_usd": round(tokens * USD_PER_INPUT_TOKEN, 6),
            "locks": self._locks,
        }
