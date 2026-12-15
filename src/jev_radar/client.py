"""Thin HTTP client for TypeSafe System One (Jev) with image assets and call accounting."""

from __future__ import annotations

import base64
import io
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from PIL import Image

API_URL = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-latest"
USD_PER_INPUT_TOKEN = 0.042 / 1_000_000  # Jev 1.14: $0.042 per Mtok input, output free
MIN_SIDE, MAX_SIDE = 280, 1568


class JevError(RuntimeError):
    pass


def fit_for_jev_with_box(img: Image.Image) -> tuple[Image.Image, tuple[float, float, float, float]]:
    """Scale (and if extreme-aspect, pad) an image into Jev's 280..1568 px per-side window.

    Returns ``(fitted, (u0, v0, u1, v1))`` where the tuple is the normalized content box
    inside ``fitted`` (``(0, 0, 1, 1)`` when no padding was needed).
    """
    w, h = img.size
    if max(w, h) > MAX_SIDE:
        scale = MAX_SIDE / max(w, h)
        w, h = max(1, min(MAX_SIDE, round(w * scale))), max(1, min(MAX_SIDE, round(h * scale)))
        img = img.resize((w, h), Image.LANCZOS)
    if min(w, h) < MIN_SIDE:
        scale = min(MIN_SIDE / min(w, h), MAX_SIDE / max(w, h))
        if scale > 1.0:
            w = max(1, min(MAX_SIDE, round(w * scale)))
            h = max(1, min(MAX_SIDE, round(h * scale)))
            img = img.resize((w, h), Image.LANCZOS)
    if min(img.size) < MIN_SIDE:
        pw, ph = max(MIN_SIDE, img.width), max(MIN_SIDE, img.height)
        ox, oy = (pw - img.width) // 2, (ph - img.height) // 2
        canvas = Image.new("RGB", (pw, ph), (0, 0, 0))
        canvas.paste(img, (ox, oy))
        return canvas, (ox / pw, oy / ph, (ox + img.width) / pw, (oy + img.height) / ph)
    return img, (0.0, 0.0, 1.0, 1.0)


def fit_for_jev(img: Image.Image) -> Image.Image:
    """Scale (and if extreme-aspect, pad) an image into Jev's 280..1568 px per-side window."""
    return fit_for_jev_with_box(img)[0]


class Assets:
    """Collects images for one request and hands out unique reference strings."""

    def __init__(self) -> None:
        self.entries: dict[str, dict[str, str]] = {}

    def add(self, img: Image.Image, name: str = "img") -> str:
        img = fit_for_jev(img.convert("RGB"))
        buf = io.BytesIO()
        img.save(buf, "PNG", compress_level=1)
        ref = f"{name}-{uuid.uuid4().hex[:12]}"
        self.entries[ref] = {
            "type": "image",
            "format": "png",
            "data_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
        }
        return ref


@dataclass
class CallRecord:
    purpose: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    model: str
    questions: dict[str, dict[str, Any]]
    answers: dict[str, Any]

    @property
    def cost_usd(self) -> float:
        return self.input_tokens * USD_PER_INPUT_TOKEN

    def to_json(self) -> dict[str, Any]:
        return {
            "purpose": self.purpose,
            "latency_ms": round(self.latency_ms, 1),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 8),
            "model": self.model,
            "questions": {k: {"type": q["type"]} for k, q in self.questions.items()},
            "answers": self.answers,
        }


class JevBackend(Protocol):
    def ask(self, purpose: str, state: Any, questions: dict[str, dict[str, Any]], assets: Assets) -> CallRecord: ...


@dataclass
class JevClient:
    """Real backend. Reads the key from TYPESAFE_API_KEY only."""

    timeout_s: float = 90.0
    max_retries: int = 3
    max_retry_wait_s: float = 10.0

    def __post_init__(self) -> None:
        key = os.environ.get("TYPESAFE_API_KEY")
        if not key:
            raise JevError("TYPESAFE_API_KEY is not set; export it before running live")
        self._http = httpx.Client(
            timeout=self.timeout_s,
            headers={
                "Authorization": f"Bearer {key}",
                "TypeSafe-Danger-Zone-Images": "true",
                "Content-Type": "application/json",
            },
        )

    def ask(self, purpose: str, state: Any, questions: dict[str, dict[str, Any]], assets: Assets) -> CallRecord:
        body = {"model": MODEL, "state": state, "questions": questions, "assets": assets.entries}
        deadline = time.perf_counter() + self.timeout_s
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            resp = self._http.post(API_URL, json=body)
            latency = (time.perf_counter() - t0) * 1000
            if resp.status_code in (429, 500, 502, 503, 504, 529) and attempt < self.max_retries:
                raw_wait = resp.headers.get("retry-after")
                try:
                    wait = float(raw_wait) if raw_wait is not None else float(2 ** attempt)
                except ValueError:
                    wait = float(2 ** attempt)
                remaining = deadline - time.perf_counter()
                wait = min(self.max_retry_wait_s, max(0.0, wait))
                if remaining <= wait:
                    raise JevError(f"Jev HTTP {resp.status_code} exceeded total call deadline ({self.timeout_s}s)")
                time.sleep(wait)
                continue
            if resp.status_code != 200:
                raise JevError(f"Jev returned HTTP {resp.status_code}: {resp.text[:400]}")
            data = resp.json()
            usage = data.get("usage", {})
            return CallRecord(
                purpose=purpose,
                latency_ms=latency,
                input_tokens=int(usage.get("input_tokens", 0)),
                output_tokens=int(usage.get("output_tokens", 0)),
                model=data.get("model", MODEL),
                questions=questions,
                answers=data["answers"],
            )
        raise JevError("unreachable")
