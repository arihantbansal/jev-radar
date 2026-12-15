from jev_radar.benchmarks import TRACES, benchmarks, evaluate, load_trace


def test_recorded_runs_agree_with_ground_truth_and_call_totals():
    for name, bench in benchmarks().items():
        trace = load_trace(TRACES / f"{name}.json")
        result, calls = trace["result"], trace["calls"]
        assert trace["model"].startswith("jev-"), name
        assert trace["events"][-1]["found"] == result["found"], name
        assert trace["eval"] == evaluate(result["found"], result["box"], bench.gt), name
        assert trace["metrics"]["calls"] == len(calls) > 0, name
        assert trace["metrics"]["input_tokens"] == sum(c["input_tokens"] for c in calls) > 0, name
