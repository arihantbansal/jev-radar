import copy
import json

import pytest

from jev_radar.benchmarks import ROOT, TRACES, evaluate, iou, validate_trace

RECORDED = sorted(TRACES.glob("*.json"))


def test_recorded_benchmarks_are_present():
    names = {p.stem for p in RECORDED}
    assert {"wall", "absent", "relocated", "dashboard"} <= names


@pytest.mark.parametrize("path", RECORDED, ids=lambda p: p.stem)
def test_recorded_trace_is_valid(path):
    t = json.loads(path.read_text())
    validate_trace(t)
    assert t["model"].startswith("jev-")
    assert all(c["input_tokens"] > 0 for c in t["calls"]), "recorded traces must come from live Jev calls"


@pytest.mark.parametrize("path", RECORDED, ids=lambda p: p.stem)
def test_recorded_eval_matches_result(path):
    t = json.loads(path.read_text())
    gt = tuple(t["eval"]["gt_box"]) if t["eval"]["gt_box"] else None
    assert evaluate(t["result"]["found"], t["result"]["box"], gt) == t["eval"]


@pytest.mark.parametrize("path", RECORDED, ids=lambda p: p.stem)
def test_recorded_trace_images_exist(path):
    # The web build (web/src/lib/traces.ts) imports these files by their trace-relative paths.
    t = json.loads(path.read_text())
    for rel in (t["image"]["path"], t["target"]["reference"]):
        assert rel is None or (ROOT / rel).is_file(), f"{path.name} points at missing {rel}"


def test_validator_names_the_broken_field():
    t = json.loads(RECORDED[0].read_text())
    bad = copy.deepcopy(t)
    bad["metrics"]["calls"] += 1
    with pytest.raises(ValueError, match="metrics.calls"):
        validate_trace(bad)
    bad = copy.deepcopy(t)
    bad["nodes"][0]["rect"] = [0, 0, 99999, 10]
    with pytest.raises(ValueError, match="outside"):
        validate_trace(bad)


def test_iou_and_abstain_eval():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert evaluate(False, None, None)["correct"] is True
    assert evaluate(True, [0, 0, 5, 5], None)["correct"] is False
