import math

from PIL import Image

from jev_radar.benchmarks import Benchmark, build_trace, validate_trace
from jev_radar.client import CallRecord, fit_for_jev
from jev_radar.locator import Config, Locator, Target
from jev_radar.quadtree import Rect, SearchTree

from .fakejev import FakeJev, scene

REF = Image.new("RGB", (400, 400), (0, 255, 0))


def run(img, **cfg):
    loc = Locator(FakeJev(), img, Target.from_reference(REF), Config(**cfg))
    return loc, loc.run()


def test_finds_target_without_decoys():
    tgt = (1180, 600, 1202, 630)
    loc, res = run(scene(target=tgt))
    assert res.found
    cx, cy = res.center
    assert math.dist((cx, cy), (1191, 615)) < 4
    kinds = [e["type"] for e in loc.events]
    assert kinds[0] == "start" and kinds[-1] == "result"
    assert kinds.count("lock") == 1 and len(loc.calls) <= 7


def test_decoy_lures_search_then_ucb_backtracks_to_target():
    # The fake prefers the decoy's tile at every level; its lock fails the Score gate.
    loc, res = run(scene(target=(1180, 600, 1202, 630), decoys=[(300, 200, 322, 230)]))
    assert res.found
    assert math.dist(res.center, (1191, 615)) < 4
    locks = [e for e in loc.events if e["type"] == "lock"]
    assert not locks[0]["passed"] and locks[-1]["passed"]
    assert any(e["type"] == "backtrack" for e in loc.events)


def test_abstains_when_only_decoys_exist():
    loc, res = run(scene(decoys=[(300, 200, 322, 230), (1300, 700, 1322, 730)]), max_locks=3)
    assert not res.found
    assert res.box is None
    assert sum(e["type"] == "lock" for e in loc.events) <= 3


def test_abstains_on_empty_scene_without_exhausting_budget():
    loc, res = run(scene(), max_calls=12)
    assert not res.found
    assert len(loc.calls) <= 12


def test_counterfactual_blackout_must_drop_presence():
    # Force blackout presence to remain unchanged (0.85 -> 0.85) and assert verification rejects it.
    class StubbornBlackoutJev(FakeJev):
        def ask(self, purpose, state, questions, assets):
            rec = super().ask(purpose, state, questions, assets)
            if purpose.startswith("blackout:"):
                rec.answers["present"]["noul"] = 0.85
            return rec

    img = scene(target=(1180, 600, 1202, 630))
    loc = Locator(StubbornBlackoutJev(), img, Target.from_reference(REF), Config(max_locks=2))
    res = loc.run()
    verifies = [e for e in loc.events if e["type"] == "verify"]
    assert verifies, "expected at least one verification"
    assert all(not v["passed"] for v in verifies)
    assert not res.found


def test_pruning_below_floor_never_abstains_while_higher_q_branch_remains():
    # Root expands into two leaves: one below q_floor (0.10) with high exploration bonus
    # and one above q_floor (0.50). Selection must skip the below-floor leaf instead of abstaining.
    tree = SearchTree(Rect(0, 0, 500, 500), c=2.0, leaf_side=300, q_floor=0.15)
    kids = tree.expand(tree.root, [0.10, 0.50, 0.05, 0.05])
    tree.root.visits = 20
    kids[1].visits = 10
    kids[1].reward_sum = 5.0  # Q ≈ 0.50, lower exploration bonus than unvisited kids[0]
    sel = tree.select()
    assert sel is not None
    path, _ = sel
    assert path[-1].id == kids[1].id


def test_invalid_or_zero_confidence_box_fails_closed():
    class BadBoxJev(FakeJev):
        def ask(self, purpose, state, questions, assets):
            rec = super().ask(purpose, state, questions, assets)
            if purpose.startswith("lock:"):
                rec.answers["loc"] = {"type": "box", "box": {"left": 0.0, "top": 0.0, "right": 0.0, "bottom": 0.0}, "confidence": 0.0}
            return rec

    loc = Locator(BadBoxJev(), scene(target=(1180, 600, 1202, 630)), Target.from_reference(REF), Config(max_locks=1))
    res = loc.run()
    assert not res.found


def test_fit_for_jev_handles_rounding_and_extreme_aspect_ratios():
    for w, h in ((2070, 1500), (10, 500), (800, 20), (100, 100)):
        out = fit_for_jev(Image.new("RGB", (w, h), (10, 20, 30)))
        assert 280 <= min(out.size) and max(out.size) <= 1568


def test_trace_from_mocked_run_validates(tmp_path):
    img = scene(target=(1180, 600, 1202, 630))
    p = tmp_path / "s.png"
    img.save(p)
    loc, res = run(img)
    trace = build_trace(Benchmark("t", "test", p, (1180, 600, 1202, 630)), loc, res)
    validate_trace(trace)
    assert trace["eval"]["correct"] and trace["eval"]["iou"] > 0.5


def test_reference_strip_is_polarity_invariant():
    strip = Target.from_reference(Image.new("RGB", (400, 400), (20, 20, 20))).reference
    assert strip.size == (800, 400)
    left, right = strip.getpixel((10, 10)), strip.getpixel((410, 10))
    assert left[0] < 50 and right[0] > 200


def test_lock_window_upscales_leaf_to_native_scale():
    loc = Locator(FakeJev(), scene(target=(1180, 600, 1202, 630)), Target.from_reference(REF))
    node = loc.tree.root
    node.rect  # root
    leaf = type(node)("x", None, 3, Rect(1100, 550, 1340, 741), 0.9)
    lk = loc.lock(leaf)
    x0, y0, x1, y1 = lk["window"]
    assert Rect(x0, y0, x1, y1).contains(Rect(1180, 600, 1202, 630))
    assert lk["passed"]


def test_rejected_candidate_discounts_near_leaf_tiles_only():
    img = scene(decoys=[(300, 200, 322, 230)])
    loc = Locator(FakeJev(), img, Target.from_reference(REF))
    # Root tiles are wider than 2 * leaf_side (600 px) so explain-away does not suppress whole root branches
    root_kids, _ = loc.expand(loc.tree.root)
    assert all(not loc._can_explain_away(k.rect) for k in root_kids)
    # Near-leaf tiles containing the rejected decoy ARE discounted
    near_leaf = Rect(150, 100, 450, 350)
    assert loc._can_explain_away(near_leaf)
    assert loc._discount(near_leaf) == 1.0
    loc._reject(loc.tree.root, [], [300, 200, 322, 230], box_valid=True)
    assert loc._discount(near_leaf) == 0.5
    assert loc._discount(Rect(900, 500, 1200, 750)) == 1.0
