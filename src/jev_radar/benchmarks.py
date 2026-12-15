"""Benchmark scenes, ground truth, evaluation and the trace format.

Scene generators may use pixel masks to *build* test images (erasing and
pasting a target). The locator never sees these masks.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
SCENES = ROOT / "data" / "scenes"
TRACES = ROOT / "data" / "traces"
TRACE_SCHEMA = "jev-radar/trace@1"

WALL = ASSETS / "challenge.jpg"
LOGO = ASSETS / "typesafe_logo.png"
WALL_GT = (1176, 599, 1198, 629)  # the hidden outline logo on the challenge wall, (x0, y0, x1, y1)


@dataclass(frozen=True)
class Benchmark:
    key: str
    title: str
    image: Path
    gt: tuple[int, int, int, int] | None
    query: str | None = None  # None: search for the reference logo

    @property
    def reference(self) -> Path | None:
        return None if self.query else LOGO


def _scene_meta() -> dict[str, Any]:
    p = SCENES / "scenes.json"
    if not p.exists():
        raise FileNotFoundError("scenes not generated; run `uv run jev-radar scenes`")
    return json.loads(p.read_text())


def benchmarks() -> dict[str, Benchmark]:
    meta = _scene_meta()
    return {
        "wall": Benchmark("wall", "TypeSafe challenge wall", WALL, WALL_GT),
        "absent": Benchmark("absent", "Absent-target abstention wall", SCENES / "absent_wall.jpg", None),
        "relocated": Benchmark("relocated", "Relocated-logo hard wall", SCENES / "relocated_wall.jpg", tuple(meta["relocated"]["gt"])),
        "dashboard": Benchmark("dashboard", "Cluttered colorful dashboard", SCENES / "dashboard.png", tuple(meta["dashboard"]["logo_gt"])),
        "dashboard-query": Benchmark(
            "dashboard-query",
            "Dashboard, text query only",
            SCENES / "dashboard.png",
            tuple(meta["dashboard"]["rocket_gt"]),
            query="the tiny red rocket icon",
        ),
    }


# -- evaluation ------------------------------------------------------------


def iou(a: list[float] | tuple, b: list[float] | tuple) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def evaluate(found: bool, box: list[float] | None, gt: tuple[int, int, int, int] | None) -> dict[str, Any]:
    if gt is None:
        return {"gt_box": None, "expected": "abstain", "correct": not found}
    out: dict[str, Any] = {"gt_box": list(gt), "gt_center": [(gt[0] + gt[2]) / 2, (gt[1] + gt[3]) / 2], "expected": "found"}
    if not found or box is None:
        return out | {"correct": False, "iou": 0.0, "pixel_error": None}
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    err = math.dist((cx, cy), out["gt_center"])
    size = max(gt[2] - gt[0], gt[3] - gt[1])
    return out | {"iou": round(iou(box, gt), 4), "pixel_error": round(err, 2), "correct": err <= size}


# -- trace -----------------------------------------------------------------

REQUIRED_TRACE_KEYS = {
    "schema": str,
    "benchmark": str,
    "title": str,
    "image": dict,
    "target": dict,
    "events": list,
    "nodes": list,
    "calls": list,
    "result": dict,
    "metrics": dict,
    "eval": dict,
    "recorded_at": str,
}
EVENT_TYPES = {"start", "select", "backtrack", "expand", "lock", "verify", "explain_away", "result"}


def validate_trace(t: dict[str, Any]) -> None:
    """Raise ValueError naming the first broken field of a recorded trace."""
    for k, typ in REQUIRED_TRACE_KEYS.items():
        if not isinstance(t.get(k), typ):
            raise ValueError(f"trace field `{k}` must be {typ.__name__}")
    if t["schema"] != TRACE_SCHEMA:
        raise ValueError(f"trace schema is {t['schema']!r}; expected {TRACE_SCHEMA!r}")
    if t["events"][0]["type"] != "start" or t["events"][-1]["type"] != "result":
        raise ValueError("trace events must open with `start` and close with `result`")
    node_ids = {n["id"] for n in t["nodes"]}
    for ev in t["events"]:
        if ev["type"] not in EVENT_TYPES:
            raise ValueError(f"unknown event type {ev['type']!r}")
        if ev.get("node") is not None and ev["node"] not in node_ids:
            raise ValueError(f"event {ev['type']} names unknown node {ev['node']!r}")
    W, H = t["image"]["width"], t["image"]["height"]
    for n in t["nodes"]:
        x0, y0, x1, y1 = n["rect"]
        if not (0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H):
            raise ValueError(f"node {n['id']} rect {n['rect']} is outside the {W}x{H} image")
    m = t["metrics"]
    if m["calls"] != len(t["calls"]):
        raise ValueError(f"metrics.calls={m['calls']} but {len(t['calls'])} calls recorded")
    if m["input_tokens"] != sum(c["input_tokens"] for c in t["calls"]):
        raise ValueError("metrics.input_tokens does not equal the sum over calls")
    if t["result"]["found"] != (t["events"][-1]["found"]):
        raise ValueError("result.found disagrees with the final event")


def _rel(p: Path) -> str:
    p = p.resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def build_trace(bench: Benchmark, locator: Any, result: Any) -> dict[str, Any]:
    from dataclasses import asdict

    W, H = locator.image.size
    calls = [c.to_json() for c in locator.calls]
    model = calls[0]["model"] if calls else None
    return {
        "schema": TRACE_SCHEMA,
        "benchmark": bench.key,
        "title": bench.title,
        "image": {"path": _rel(bench.image), "width": W, "height": H},
        "target": {
            "mode": locator.target.mode,
            "query": bench.query,
            "reference": _rel(bench.reference) if bench.reference else None,
        },
        "model": model,
        "events": locator.events,
        "nodes": [n.to_json() for n in locator.tree.nodes.values()],
        "calls": calls,
        "result": asdict(result),
        "metrics": locator.metrics(),
        "eval": evaluate(result.found, result.box, bench.gt),
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


# -- scene generation --------------------------------------------------------


def _components(mask: np.ndarray) -> list[tuple[int, int, int, int, list[tuple[int, int]]]]:
    """4-connected components of a small boolean mask: (x0, y0, x1, y1, pixels)."""
    seen = np.zeros_like(mask, dtype=bool)
    out = []
    H, W = mask.shape
    for y in range(H):
        for x in range(W):
            if not mask[y, x] or seen[y, x]:
                continue
            stack, px = [(y, x)], []
            seen[y, x] = True
            while stack:
                cy, cx = stack.pop()
                px.append((cy, cx))
                for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                    if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            ys, xs = zip(*px)
            out.append((min(xs), min(ys), max(xs) + 1, max(ys) + 1, px))
    return out


def make_absent_wall(wall: Image.Image) -> Image.Image:
    out = wall.copy()
    x0, y0, x1, y1 = WALL_GT
    out.paste((0, 0, 0), (x0 - 2, y0 - 2, x1 + 2, y1 + 2))
    return out


def make_relocated_wall(wall: Image.Image, near: tuple[int, int] = (300, 250)) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Move the hidden logo into the top-left quadrant, replacing a decoy icon there."""
    arr = np.asarray(wall.convert("RGB")).copy()
    x0, y0, x1, y1 = WALL_GT
    patch = arr[y0:y1, x0:x1].copy()
    patch_mask = patch[..., 0] > 40
    arr[y0 - 2 : y1 + 2, x0 - 2 : x1 + 2] = 0

    win = 90
    wx0, wy0 = near[0] - win, near[1] - win
    sub = arr[wy0 : wy0 + 2 * win, wx0 : wx0 + 2 * win, 0] > 70
    cands = [c for c in _components(sub) if 24 <= c[2] - c[0] <= 36 and 24 <= c[3] - c[1] <= 36]
    if not cands:
        raise RuntimeError(f"no decoy icon to replace near {near}")
    cx0, cy0, cx1, cy1, _ = min(cands, key=lambda c: math.dist(((c[0] + c[2]) / 2, (c[1] + c[3]) / 2), (win, win)))
    # Erase the decoy (with a 2px halo for anti-aliased edges), then paste the logo pixels at its center.
    arr[wy0 + cy0 - 2 : wy0 + cy1 + 2, wx0 + cx0 - 2 : wx0 + cx1 + 2] = 0
    ccx, ccy = wx0 + (cx0 + cx1) // 2, wy0 + (cy0 + cy1) // 2
    ph, pw = patch.shape[:2]
    dx0, dy0 = ccx - pw // 2, ccy - ph // 2
    region = arr[dy0 : dy0 + ph, dx0 : dx0 + pw]
    region[patch_mask] = patch[patch_mask]
    return Image.fromarray(arr), (dx0, dy0, dx0 + pw, dy0 + ph)


def _logo_mask(size: tuple[int, int]) -> Image.Image:
    """The TypeSafe logo strokes as an alpha mask (dark strokes on the pink source)."""
    src = np.asarray(Image.open(LOGO).convert("L"))
    m = Image.fromarray(((src < 90) * 255).astype(np.uint8))
    m = m.crop(m.getbbox())
    return m.resize(size, Image.LANCZOS)


def _icon(d: ImageDraw.ImageDraw, kind: str, cx: float, cy: float, s: float, col: tuple, rng: random.Random) -> None:
    r = s / 2
    if kind == "circle":
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col)
    elif kind == "ring":
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=col, width=max(2, int(s / 7)))
    elif kind == "square":
        d.rounded_rectangle((cx - r, cy - r, cx + r, cy + r), radius=r / 3, fill=col)
    elif kind in ("hex", "hex_outline"):
        pts = [(cx + r * math.cos(math.pi / 6 + k * math.pi / 3), cy + r * math.sin(math.pi / 6 + k * math.pi / 3)) for k in range(6)]
        if kind == "hex":
            d.polygon(pts, fill=col)
        else:
            d.polygon(pts, outline=col, width=2)
    elif kind == "cube":
        pts = [(cx + r * math.cos(math.pi / 6 + k * math.pi / 3), cy + r * math.sin(math.pi / 6 + k * math.pi / 3)) for k in range(6)]
        d.polygon(pts, outline=col, width=2)
        for k in (1, 3, 5):
            d.line((cx, cy, *pts[k]), fill=col, width=2)
    elif kind == "star":
        pts = []
        for k in range(10):
            rr = r if k % 2 == 0 else r * 0.45
            a = -math.pi / 2 + k * math.pi / 5
            pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
        d.polygon(pts, fill=col)
    elif kind == "triangle":
        d.polygon([(cx, cy - r), (cx + r, cy + r * 0.8), (cx - r, cy + r * 0.8)], fill=col)
    elif kind == "diamond":
        d.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=col)
    elif kind == "plus":
        t = s / 5
        d.rectangle((cx - t, cy - r, cx + t, cy + r), fill=col)
        d.rectangle((cx - r, cy - t, cx + r, cy + t), fill=col)
    elif kind == "heart":
        q = r / 2
        d.ellipse((cx - r, cy - r * 0.7, cx, cy + q * 0.3), fill=col)
        d.ellipse((cx, cy - r * 0.7, cx + r, cy + q * 0.3), fill=col)
        d.polygon([(cx - r * 0.95, cy - q * 0.1), (cx + r * 0.95, cy - q * 0.1), (cx, cy + r)], fill=col)
    elif kind == "gear":
        for k in range(8):
            a = k * math.pi / 4
            d.line((cx, cy, cx + r * math.cos(a), cy + r * math.sin(a)), fill=col, width=max(3, int(s / 5)))
        d.ellipse((cx - r * 0.7, cy - r * 0.7, cx + r * 0.7, cy + r * 0.7), fill=col)
        d.ellipse((cx - r * 0.25, cy - r * 0.25, cx + r * 0.25, cy + r * 0.25), fill=(20, 24, 40))
    elif kind == "bolt":
        d.polygon([(cx + r * 0.2, cy - r), (cx - r * 0.6, cy + r * 0.1), (cx, cy + r * 0.1), (cx - r * 0.2, cy + r), (cx + r * 0.6, cy - r * 0.1), (cx, cy - r * 0.1)], fill=col)
    elif kind == "flower":
        for k in range(6):
            a = k * math.pi / 3
            px, py = cx + r * 0.5 * math.cos(a), cy + r * 0.5 * math.sin(a)
            d.ellipse((px - r * 0.38, py - r * 0.38, px + r * 0.38, py + r * 0.38), fill=col)
    elif kind == "bell":
        d.pieslice((cx - r * 0.8, cy - r, cx + r * 0.8, cy + r * 0.9), 180, 360, fill=col)
        d.rectangle((cx - r * 0.8, cy - r * 0.1, cx + r * 0.8, cy + r * 0.55), fill=col)
        d.ellipse((cx - r * 0.2, cy + r * 0.55, cx + r * 0.2, cy + r * 0.95), fill=col)
    elif kind == "rocket":
        _rocket(d, cx, cy, s, col)
    else:
        raise ValueError(f"unknown icon kind {kind!r}")


def _rocket(d: ImageDraw.ImageDraw, cx: float, cy: float, s: float, col: tuple) -> tuple[int, int, int, int]:
    r = s / 2
    body = [(cx, cy - r), (cx + r * 0.32, cy - r * 0.45), (cx + r * 0.32, cy + r * 0.45), (cx - r * 0.32, cy + r * 0.45), (cx - r * 0.32, cy - r * 0.45)]
    d.polygon(body, fill=col)
    d.polygon([(cx - r * 0.32, cy + r * 0.05), (cx - r * 0.7, cy + r * 0.6), (cx - r * 0.32, cy + r * 0.45)], fill=col)
    d.polygon([(cx + r * 0.32, cy + r * 0.05), (cx + r * 0.7, cy + r * 0.6), (cx + r * 0.32, cy + r * 0.45)], fill=col)
    d.ellipse((cx - r * 0.14, cy - r * 0.35, cx + r * 0.14, cy - r * 0.07), fill=(235, 240, 255))
    d.polygon([(cx - r * 0.2, cy + r * 0.45), (cx + r * 0.2, cy + r * 0.45), (cx, cy + r)], fill=(255, 190, 60))
    return (round(cx - r * 0.7), round(cy - r), round(cx + r * 0.7), round(cy + r))


PALETTE = [
    (255, 99, 132), (54, 162, 235), (255, 206, 86), (75, 192, 192), (153, 102, 255), (255, 159, 64),
    (46, 204, 113), (231, 76, 60), (52, 73, 94), (241, 196, 15), (26, 188, 156), (155, 89, 182),
    (236, 112, 99), (93, 173, 226), (88, 214, 141), (245, 176, 65), (175, 122, 197), (72, 201, 176),
]
ICON_KINDS = ["circle", "ring", "square", "hex", "hex_outline", "cube", "star", "triangle", "diamond", "plus", "heart", "gear", "bolt", "flower", "bell"]


def make_dashboard(seed: int = 7) -> tuple[Image.Image, dict[str, list[int]], int]:
    """A busy 1600x900 analytics dashboard hiding a tinted logo and a red rocket."""
    rng = random.Random(seed)
    W, H = 1600, 900
    yy, xx = np.mgrid[0:H, 0:W]
    base = np.stack([24 + 30 * xx / W, 28 + 20 * yy / H, 58 + 40 * (1 - yy / H)], axis=-1)
    base += np.random.default_rng(seed).normal(0, 6, base.shape)
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).convert("RGB")
    d = ImageDraw.Draw(img)
    icons = 0

    def icon(kind: str, cx: float, cy: float, s: float, col: tuple) -> None:
        nonlocal icons
        _icon(d, kind, cx, cy, s, col, rng)
        icons += 1

    # header
    for x in range(W):
        t = x / W
        d.line((x, 0, x, 62), fill=(int(120 + 100 * t), int(60 + 80 * (1 - t)), int(200 - 60 * t)))
    d.rounded_rectangle((20, 16, 180, 46), radius=8, fill=(255, 255, 255))
    d.rounded_rectangle((520, 14, 1000, 48), radius=17, fill=(40, 30, 70))
    for i in range(9):
        icon(rng.choice(ICON_KINDS), 1060 + i * 52, 31, 24, rng.choice(PALETTE))
    # sidebar
    d.rectangle((0, 62, 200, H), fill=(18, 20, 38))
    for i in range(15):
        y = 96 + i * 53
        icon(rng.choice(ICON_KINDS), 34, y, 24, rng.choice(PALETTE))
        d.rounded_rectangle((60, y - 7, 60 + rng.randint(70, 125), y + 7), radius=7, fill=(70, 78, 110))
    # cards
    cols, rows = 4, 3
    gx0, gy0, gw, gh, gap = 220, 82, 1360, 800, 16
    cw, ch = (gw - gap * (cols - 1)) / cols, (gh - gap * (rows - 1)) / rows
    cards = []
    for r in range(rows):
        for c in range(cols):
            x0, y0 = gx0 + c * (cw + gap), gy0 + r * (ch + gap)
            cards.append((x0, y0, x0 + cw, y0 + ch))
    for k, (x0, y0, x1, y1) in enumerate(cards):
        tone = PALETTE[k % len(PALETTE)]
        bg = tuple(int(0.18 * v + 0.82 * b) for v, b in zip(tone, (30, 34, 60)))
        d.rounded_rectangle((x0, y0, x1, y1), radius=14, fill=bg)
        for i in range(int(x1 - x0) - 28):
            t = i / (x1 - x0)
            d.line((x0 + 14 + i, y0 + 8, x0 + 14 + i, y0 + 13), fill=tuple(int(v * (0.6 + 0.4 * t)) for v in tone))
        d.rounded_rectangle((x0 + 16, y0 + 24, x0 + 16 + rng.randint(80, 150), y0 + 38), radius=7, fill=(210, 215, 235))
        d.text((x1 - 70, y0 + 22), f"{rng.randint(10, 990)}.{rng.randint(0, 9)}k", fill=(235, 238, 250))
        chart = k % 4
        cx0, cy0, cx1, cy1 = x0 + 18, y0 + 52, x1 - 18, y1 - 64
        if chart == 0:
            n = 12
            bw = (cx1 - cx0) / n
            for i in range(n):
                hgt = rng.uniform(0.15, 1.0) * (cy1 - cy0)
                d.rectangle((cx0 + i * bw + 3, cy1 - hgt, cx0 + (i + 1) * bw - 3, cy1), fill=PALETTE[(k + i) % len(PALETTE)])
        elif chart == 1:
            for s_i in range(3):
                pts = [(cx0 + i * (cx1 - cx0) / 20, cy0 + rng.uniform(0.1, 0.9) * (cy1 - cy0)) for i in range(21)]
                d.line(pts, fill=PALETTE[(k + 3 * s_i) % len(PALETTE)], width=3)
        elif chart == 2:
            ccx, ccy, rr = (cx0 + cx1) / 2 - 50, (cy0 + cy1) / 2, min(cx1 - cx0, cy1 - cy0) / 2.2
            a = 0
            for i in range(6):
                span = rng.uniform(30, 90)
                d.pieslice((ccx - rr, ccy - rr, ccx + rr, ccy + rr), a, a + span, fill=PALETTE[(k + i) % len(PALETTE)])
                a += span
            d.pieslice((ccx - rr, ccy - rr, ccx + rr, ccy + rr), a, 360, fill=(90, 100, 140))
            d.ellipse((ccx - rr * 0.55, ccy - rr * 0.55, ccx + rr * 0.55, ccy + rr * 0.55), fill=bg)
            for i in range(5):
                d.rounded_rectangle((ccx + rr + 20, cy0 + 10 + i * 22, ccx + rr + 20 + rng.randint(40, 90), cy0 + 20 + i * 22), radius=5, fill=PALETTE[(k + i) % len(PALETTE)])
        else:
            n = 9
            sx, sy = (cx1 - cx0) / n, (cy1 - cy0) / 5
            for i in range(n):
                for j in range(5):
                    v = rng.random()
                    d.rectangle((cx0 + i * sx + 1, cy0 + j * sy + 1, cx0 + (i + 1) * sx - 1, cy0 + (j + 1) * sy - 1), fill=(int(40 + 200 * v), int(60 + 120 * (1 - v)), int(160 - 60 * v)))
        # icon row along the card bottom
        for i in range(6):
            kind = rng.choice(ICON_KINDS + ["rocket"])
            col = rng.choice(PALETTE)
            if kind == "rocket" and col[0] > 200 and col[1] < 120:
                col = (54, 162, 235)  # keep decoy rockets away from red
            icon(kind, x0 + 30 + i * (cw - 60) / 5, y1 - 30, rng.choice([20, 24, 28]), col)
        # extra scattered glyphs over the card body
        for _ in range(3):
            icon(rng.choice(ICON_KINDS), rng.uniform(cx0 + 10, cx1 - 10), rng.uniform(cy0 + 10, cy1 - 10), rng.choice([14, 18, 22]), rng.choice(PALETTE))
    # red decoys that are not rockets
    for kind, (px, py) in zip(["star", "heart", "triangle", "bolt"], [(700, 160), (1450, 300), (980, 720), (420, 540)]):
        icon(kind, px, py, 22, (231, 40, 50))

    # targets: a tinted, tiny logo and a tiny red rocket
    lw, lh = 22, 32
    lx, ly = int(cards[6][0] + 0.62 * cw), int(cards[6][1] + 0.38 * ch)
    d.rounded_rectangle((lx - 8, ly - 8, lx + lw + 8, ly + lh + 8), radius=6, fill=(34, 40, 70))
    img.paste(Image.new("RGB", (lw, lh), (255, 140, 26)), (lx, ly), _logo_mask((lw, lh)))
    rocket = _rocket(d, cards[9][0] + 0.71 * cw, cards[9][1] + 0.30 * ch, 26, (225, 30, 45))
    icons += 2
    return img, {"logo_gt": [lx, ly, lx + lw, ly + lh], "rocket_gt": list(rocket)}, icons


def generate_scenes() -> dict[str, Any]:
    SCENES.mkdir(parents=True, exist_ok=True)
    wall = Image.open(WALL).convert("RGB")
    make_absent_wall(wall).save(SCENES / "absent_wall.jpg", quality=95)
    rel, rel_gt = make_relocated_wall(wall)
    rel.save(SCENES / "relocated_wall.jpg", quality=95)
    dash, dash_gt, n_icons = make_dashboard()
    dash.save(SCENES / "dashboard.png", optimize=True)
    meta = {
        "absent": {"gt": None, "erased": list(WALL_GT)},
        "relocated": {"gt": list(rel_gt), "moved_from": list(WALL_GT)},
        "dashboard": dash_gt | {"icons": n_icons, "size": [1600, 900]},
    }
    (SCENES / "scenes.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def load_trace(path: Path) -> dict[str, Any]:
    t = json.loads(path.read_text())
    validate_trace(t)
    return t
