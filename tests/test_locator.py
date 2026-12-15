import base64
from io import BytesIO

import pytest
from PIL import Image

from jev_radar.client import CallRecord
from jev_radar.locator import Config, Locator, Target
from jev_radar.quadtree import Rect

TARGET = (1180, 600, 1202, 630)
DECOY = (300, 200, 322, 230)


class FakeJev:
    """Read the actual crops. Red decoys beat green targets on Choice but fail Score."""

    def ask(self, purpose, state, questions, assets):
        def detect(ref):
            img = Image.open(BytesIO(base64.b64decode(assets.entries[ref]["data_base64"])))
            assert 280 <= min(img.size) and max(img.size) <= 1568
            for channel, kind in (("G", "target"), ("R", "decoy")):
                bounds = img.getchannel(channel).point(lambda v: 255 if v > 127 else 0).getbbox()
                if bounds:
                    x0, y0, x1, y1 = bounds
                    return kind, {
                        "left": x0 / img.width, "top": y0 / img.height,
                        "right": x1 / img.width, "bottom": y1 / img.height,
                    }
            return "empty", None

        presence = {"target": 0.9, "decoy": 0.8, "empty": 0.05}
        if "tiles" in state:
            kinds = {k: detect(ref)[0] for k, ref in state["tiles"].items()}
            weights = {"target": 1.0, "decoy": 2.0, "empty": 0.05}
            votes = {k: weights[v] for k, v in kinds.items()} | {"none": 0.3}
            total = sum(votes.values())
            answers = {f"has_{k}": {"noul": presence[v]} for k, v in kinds.items()}
            answers["pick"] = {"probabilities": {k: v / total for k, v in votes.items()}}
        else:
            kind, box = detect(state["crop"])
            answers = {
                "present": {"noul": presence[kind]},
                "match": {"score": {"target": 2.8, "decoy": 1.2, "empty": 0.2}[kind]},
            }
            if "loc" in questions:
                answers["loc"] = {"box": box, "confidence": 0.8}
        return CallRecord(purpose, 1, 1000, 10, "fake-jev", questions, answers)


def run(target=None, decoy=None, size=(1600, 900), backend=None, **config):
    image = Image.new("RGB", size)
    if target:
        image.paste("lime", target)
    if decoy:
        image.paste("red", decoy)
    ref = Target.from_reference(Image.new("RGB", (400, 400), "lime"))
    loc = Locator(backend or FakeJev(), image, ref, Config(**config))
    return loc, loc.run()


def test_backtracks_past_decoy_and_finds_target():
    loc, result = run(TARGET, DECOY)
    locks = [e for e in loc.events if e["type"] == "lock"]
    assert locks[0]["box"] == pytest.approx(DECOY, abs=1) and not locks[0]["passed"]
    assert any(e["type"] == "backtrack" and e["src"] == locks[0]["node"] for e in loc.events)
    assert result.found and result.box == pytest.approx(TARGET, abs=1)


def test_padded_lock_maps_off_center_target_back_to_original_pixels():
    target = (200, 4, 218, 12)
    _, result = run(target, size=(280, 32))
    assert result.found and result.box == pytest.approx(target, abs=1)


def test_empty_scene_abstains_after_root_split():
    loc, result = run()
    assert not result.found and result.box is None
    assert len(loc.calls) == 1


def test_decoy_only_abstains_and_discounts_only_nearby_small_tiles():
    loc, result = run(decoy=DECOY, max_locks=1)
    assert not result.found and result.box is None
    assert any(e["type"] == "explain_away" and e["discounted"] for e in loc.events)
    assert loc._discount(Rect(150, 100, 450, 350)) == 0.5
    assert loc._discount(Rect(900, 500, 1200, 750)) == 1.0
    assert loc._discount(Rect(0, 0, 667, 529)) == 1.0


@pytest.mark.parametrize(("stage", "answer", "override"), [
    ("lock", "loc", {"box": {"left": 0.7, "right": 0.3, "top": 0.1, "bottom": 0.9}}),
    ("lock", "loc", {"confidence": 0}),
    ("blackout", "present", {"noul": 0.85}),
    ("blackout", "match", {"score": float("nan")}),
])
def test_abstains_on_bad_box_or_blackout(stage, answer, override):
    class FaultyJev(FakeJev):
        def ask(self, purpose, state, questions, assets):
            rec = super().ask(purpose, state, questions, assets)
            if purpose.startswith(stage + ":"):
                rec.answers[answer].update(override)
            return rec

    loc, result = run((90, 80, 112, 110), size=(200, 200), backend=FaultyJev())
    event = "lock" if stage == "lock" else "verify"
    assert any(e["type"] == event and not e["passed"] for e in loc.events)
    assert not result.found and result.box is None
