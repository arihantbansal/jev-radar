import math

from PIL import Image

from jev_radar.benchmarks import Benchmark, build_trace, validate_trace
from jev_radar.locator import Config, Locator, Target
from jev_radar.quadtree import Rect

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
    # A target the fake still "sees" after blackout (two adjacent copies) fails verification.
    img = scene(target=(1180, 600, 1202, 630))
    img.paste((0, 255, 0), (1250, 600, 1262, 630))
    loc, res = run(img, max_locks=2)
    verifies = [e for e in loc.events if e["type"] == "verify"]
    assert verifies, "expected at least one verification"
    for v in verifies:
        if v["blackout"]["present"] >= v["recrop"]["present"]:
            assert not v["passed"]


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


def test_rejected_candidate_discounts_tiles_expanded_later():
    img = scene(decoys=[(300, 200, 322, 230)])
    fresh = Locator(FakeJev(), img, Target.from_reference(REF))
    kids_fresh, _ = fresh.expand(fresh.tree.root)
    burned = Locator(FakeJev(), img, Target.from_reference(REF))
    burned._reject(burned.tree.root, [], [300, 200, 322, 230])  # as if this decoy failed a lock
    kids_burned, _ = burned.expand(burned.tree.root)
    for a, b in zip(kids_fresh, kids_burned):
        holds = a.rect.x0 <= 311 < a.rect.x1 and a.rect.y0 <= 215 < a.rect.y1
        assert b.belief == (a.belief * 0.5 if holds else a.belief)
    assert any(a.rect.x0 <= 311 < a.rect.x1 and a.rect.y0 <= 215 < a.rect.y1 for a in kids_fresh)
