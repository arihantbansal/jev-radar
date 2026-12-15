"""Overlapping spatial quadtree with UCB1 selection and backtracking.

Pure geometry and bandit bookkeeping: no Jev calls happen here, so the search
policy is testable with scripted beliefs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

NodeStatus = Literal["open", "expanded", "rejected", "locked"]


@dataclass(frozen=True)
class Rect:
    x0: int
    y0: int
    x1: int
    y1: int

    def __post_init__(self) -> None:
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError(f"empty rect {self}")

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2)

    def contains(self, other: Rect) -> bool:
        return self.x0 <= other.x0 and self.y0 <= other.y0 and other.x1 <= self.x1 and other.y1 <= self.y1

    def pad(self, frac: float, bounds: Rect) -> Rect:
        dx, dy = round(self.w * frac), round(self.h * frac)
        return Rect(
            max(bounds.x0, self.x0 - dx),
            max(bounds.y0, self.y0 - dy),
            min(bounds.x1, self.x1 + dx),
            min(bounds.y1, self.y1 + dy),
        )

    def as_list(self) -> list[int]:
        return [self.x0, self.y0, self.x1, self.y1]


def _axis_positions(start: int, length: int, n: int, overlap: float) -> list[tuple[int, int]]:
    if n == 1:
        return [(start, start + length)]
    size = length / (n - (n - 1) * overlap)
    stride = (length - size) / (n - 1)
    spans = []
    for i in range(n):
        a = round(start + i * stride)
        b = start + length if i == n - 1 else round(start + i * stride + size)
        spans.append((a, b))
    return spans


def split_counts(rect: Rect) -> tuple[int, int]:
    """Grid shape that keeps children close to square."""
    ratio = rect.w / rect.h
    if ratio >= 1.5:
        return 3, 2
    if ratio <= 1 / 1.5:
        return 2, 3
    return 2, 2


def split(rect: Rect, overlap: float = 0.3) -> list[Rect]:
    """Split into an overlapping grid; neighbors share `overlap` of a child's size.

    Any target no larger than the shared band on each axis lies wholly inside at
    least one child, so a target on a seam is never cut in half.
    """
    nx, ny = split_counts(rect)
    xs = _axis_positions(rect.x0, rect.w, nx, overlap)
    ys = _axis_positions(rect.y0, rect.h, ny, overlap)
    return [Rect(x0, y0, x1, y1) for (y0, y1) in ys for (x0, x1) in xs]


def seam_band(rect: Rect, overlap: float = 0.3) -> tuple[int, int]:
    """Smallest shared band between neighboring children, per axis (px)."""
    kids = split(rect, overlap)
    nx, ny = split_counts(rect)
    bx = min((kids[i].x1 - kids[i + 1].x0) for i in range(nx - 1)) if nx > 1 else rect.w
    by = min((kids[j * nx].y1 - kids[(j + 1) * nx].y0) for j in range(ny - 1)) if ny > 1 else rect.h
    return bx, by


@dataclass
class Node:
    id: str
    parent: str | None
    depth: int
    rect: Rect
    belief: float  # prior belief the target lies here, in [0, 1]
    visits: int = 0
    reward_sum: float = 0.0
    status: NodeStatus = "open"
    children: list[str] = field(default_factory=list)

    @property
    def q(self) -> float:
        # The prior counts as one pseudo-observation, so a fresh node's value is its belief.
        return (self.belief + self.reward_sum) / (1 + self.visits)

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "parent": self.parent,
            "depth": self.depth,
            "rect": self.rect.as_list(),
            "belief": round(self.belief, 4),
            "q": round(self.q, 4),
            "visits": self.visits,
            "status": self.status,
            "children": self.children,
        }


@dataclass
class UcbRow:
    node: str
    q: float
    bonus: float

    @property
    def ucb(self) -> float:
        return self.q + self.bonus

    def to_json(self) -> dict:
        return {"node": self.node, "q": round(self.q, 4), "bonus": round(self.bonus, 4), "ucb": round(self.ucb, 4)}


class SearchTree:
    def __init__(self, root: Rect, c: float = 0.35, overlap: float = 0.3, leaf_side: int = 300, q_floor: float = 0.0) -> None:
        self.c = c
        self.overlap = overlap
        self.leaf_side = leaf_side
        self.q_floor = q_floor
        self.nodes: dict[str, Node] = {"n0": Node("n0", None, 0, root, belief=1.0)}
        self.root = self.nodes["n0"]
        self.last_evaluated: str | None = None

    def is_leaf(self, node: Node) -> bool:
        return max(node.rect.w, node.rect.h) <= self.leaf_side

    def exhausted(self, node: Node) -> bool:
        if node.status in ("rejected", "locked"):
            return True
        if node.status == "open" and node is not self.root and node.q < self.q_floor:
            return True
        if node.status == "expanded":
            return all(self.exhausted(self.nodes[c]) for c in node.children)
        return False

    def ucb_rows(self, parent: Node) -> list[UcbRow]:
        log_n = math.log(parent.visits + 1)
        rows = []
        for cid in parent.children:
            ch = self.nodes[cid]
            if self.exhausted(ch):
                continue
            rows.append(UcbRow(cid, ch.q, self.c * math.sqrt(log_n / (ch.visits + 1))))
        return rows

    def select(self) -> tuple[list[Node], list[list[UcbRow]]] | None:
        """Descend by UCB1 to an unexpanded node. None when everything is exhausted."""
        if self.exhausted(self.root):
            return None
        node, path, tables = self.root, [self.root], []
        while node.status == "expanded":
            rows = self.ucb_rows(node)
            if not rows:
                return None
            tables.append(rows)
            best = max(rows, key=lambda r: (r.ucb, r.q))
            node = self.nodes[best.node]
            path.append(node)
        return path, tables

    def expand(self, node: Node, beliefs: list[float]) -> list[Node]:
        rects = split(node.rect, self.overlap)
        if len(beliefs) != len(rects):
            raise ValueError(f"expected {len(rects)} beliefs for {node.id}, got {len(beliefs)}")
        kids = []
        for i, (r, b) in enumerate(zip(rects, beliefs)):
            kid = Node(f"{node.id}.{i}", node.id, node.depth + 1, r, belief=min(1.0, max(0.0, b)))
            self.nodes[kid.id] = kid
            kids.append(kid)
        node.children = [k.id for k in kids]
        node.status = "expanded"
        return kids

    def backprop(self, path: list[Node], reward: float) -> None:
        for n in path:
            n.visits += 1
            n.reward_sum += reward

    def child_rects(self, node: Node) -> list[Rect]:
        return split(node.rect, self.overlap)

    def is_backtrack(self, target: Node) -> tuple[bool, str | None]:
        """A selection backtracks when it leaves the subtree of the last evaluated node."""
        last = self.last_evaluated
        if last is None or target.id == last or target.id.startswith(last + "."):
            return False, None
        a, b = last.split("."), target.id.split(".")
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        return True, ".".join(a[:k])
