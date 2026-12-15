"""A scripted stand-in for Jev at the backend seam.

Scenes are black with a pure-green target square and optional pure-yellow decoys.
The fake inspects each image it is sent and answers like a well-behaved but
fooled-by-decoys model: decoys win the coarse Choice, then fail the lock Score.
"""

from __future__ import annotations

import base64
import io
import re
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from jev_radar.client import Assets, CallRecord

GREEN = (0, 255, 0)
YELLOW = (255, 255, 0)


def scene(size=(1600, 900), target=None, decoys=()) -> Image.Image:
    img = Image.new("RGB", size, (0, 0, 0))
    d = ImageDraw.Draw(img)
    if target:
        d.rectangle([target[0], target[1], target[2] - 1, target[3] - 1], fill=GREEN)
    for b in decoys:
        d.rectangle([b[0], b[1], b[2] - 1, b[3] - 1], fill=YELLOW)
    return img


def _decode(entry: dict[str, str]) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(entry["data_base64"]))).convert("RGB")).astype(int)


def _mask(a: np.ndarray, col: tuple[int, int, int]) -> np.ndarray:
    return (np.abs(a - np.array(col)).sum(-1) < 90)


def _bbox_frac(m: np.ndarray) -> dict[str, float]:
    ys, xs = np.nonzero(m)
    H, W = m.shape
    return {"left": float(xs.min() / W), "right": float((xs.max() + 1) / W), "top": float(ys.min() / H), "bottom": float((ys.max() + 1) / H)}


class FakeJev:
    def __init__(self, decoy_choice_weight: float = 2.0) -> None:
        self.decoy_w = decoy_choice_weight
        self.calls: list[CallRecord] = []

    def _resolve(self, text: str, state: dict[str, Any], assets: Assets) -> np.ndarray:
        path = re.search(r"`([a-z_]+(?:\.[a-z0-9_]+)?)`", text.replace("`reference`", "")).group(1)
        node: Any = state
        for part in path.split("."):
            node = node[part]
        return _decode(assets.entries[node])

    def _kind(self, a: np.ndarray) -> str:
        if _mask(a, GREEN).sum() > 4:
            return "target"
        if _mask(a, YELLOW).sum() > 4:
            return "decoy"
        return "empty"

    def ask(self, purpose: str, state: Any, questions: dict[str, dict[str, Any]], assets: Assets) -> CallRecord:
        for ref in assets.entries:
            if ref not in str(state) and ref not in str(questions):
                raise AssertionError(f"asset {ref} is not referenced; Jev would return 400")
        answers: dict[str, Any] = {}
        for qid, q in questions.items():
            if q["type"] == "choice":
                weights = {}
                for k, desc in q["criteria"].items():
                    if k == "none":
                        continue
                    kind = self._kind(self._resolve(desc, state, assets))
                    weights[k] = {"target": 1.0, "decoy": self.decoy_w, "empty": 0.05}[kind]
                weights["none"] = 0.3
                z = sum(weights.values())
                probs = {k: round(v / z, 4) for k, v in weights.items()}
                answers[qid] = {"type": "choice", "choice": max(probs, key=probs.get), "confidence": 0.5, "probabilities": probs}
                continue
            a = self._resolve(q["instructions"], state, assets)
            kind = self._kind(a)
            if q["type"] == "noul":
                answers[qid] = {"type": "noul", "noul": {"target": 0.9, "decoy": 0.8, "empty": 0.2}[kind]}
            elif q["type"] == "score":
                answers[qid] = {"type": "score", "score": {"target": 2.8, "decoy": 1.2, "empty": 0.2}[kind], "confidence": 0.6}
            elif q["type"] == "box":
                m = _mask(a, GREEN) if kind == "target" else _mask(a, YELLOW)
                box = _bbox_frac(m) if m.any() else {"left": 0.4, "right": 0.6, "top": 0.4, "bottom": 0.6}
                answers[qid] = {"type": "box", "box": box, "confidence": 0.8 if m.any() else 0.1}
        rec = CallRecord(purpose, 1.0, 1000, 10, "fake-jev", questions, answers)
        self.calls.append(rec)
        return rec
