from PIL import Image
import pytest

from jev_radar.benchmarks import TRACES, benchmarks, evaluate, load_trace
from jev_radar.client import CallRecord
from jev_radar.locator import Config, Locator, Target


class _ReplayClient:
    """Feeds recorded Jev answers back through the current Locator offline."""

    def __init__(self, calls: list[dict]):
        self._by_purpose = {c["purpose"]: c for c in calls}
        self._idx = 0
        self._calls = calls

    def ask(self, purpose, state, questions, assets):
        rec = self._by_purpose.get(purpose, self._calls[self._idx])
        self._idx += 1
        return CallRecord(
            purpose=purpose,
            latency_ms=rec["latency_ms"],
            input_tokens=rec["input_tokens"],
            output_tokens=rec["output_tokens"],
            model=rec["model"],
            questions=questions,
            answers=rec["answers"],
        )


def test_recorded_runs_agree_with_ground_truth_and_call_totals():
    for name, bench in benchmarks().items():
        trace = load_trace(TRACES / f"{name}.json")
        result, calls = trace["result"], trace["calls"]
        assert trace["model"].startswith("jev-"), name
        assert trace["events"][-1]["found"] == result["found"], name
        assert trace["eval"] == evaluate(result["found"], result["box"], bench.gt), name
        assert trace["metrics"]["calls"] == len(calls) > 0, name
        assert trace["metrics"]["input_tokens"] == sum(c["input_tokens"] for c in calls) > 0, name


def test_recorded_answers_replay_same_decisions_in_current_locator():
    for name, bench in benchmarks().items():
        trace = load_trace(TRACES / f"{name}.json")
        w, h = trace["image"]["width"], trace["image"]["height"]
        img = Image.new("RGB", (w, h), (0, 0, 0))
        target = Target(query=bench.query) if bench.query else Target.from_reference(Image.new("RGB", (64, 64), (255, 255, 255)))
        loc = Locator(_ReplayClient(trace["calls"]), img, target, Config())
        res = loc.run()
        assert res.found == trace["result"]["found"], name
        assert len(loc.calls) == len(trace["calls"]), name
        if res.found:
            assert res.box == pytest.approx(trace["result"]["box"], abs=0.2), name
            assert res.center == pytest.approx(trace["result"]["center"], abs=0.2), name
