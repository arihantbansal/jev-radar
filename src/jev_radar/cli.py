"""jev-radar command line: live search with streaming terminal output."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import benchmarks as B
from .client import JevClient
from .locator import Config, Locator, Target

console = Console(highlight=False)


def _bar(p: float, width: int = 12) -> str:
    n = round(max(0.0, min(1.0, p)) * width)
    return "█" * n + "·" * (width - n)


def _prefix(ev: dict[str, Any]) -> str:
    tok = ev.get("input_tokens", 0)
    return f"[dim]{ev['t_ms'] / 1000:6.2f}s │ {ev['calls']:2d} calls │ {tok / 1000:6.1f}k tok[/]"


def render_event(ev: dict[str, Any]) -> None:
    t = ev["type"]
    if t == "start":
        w, h = ev["image"]
        what = f"query: [bold]{ev['query']}[/]" if ev["mode"] == "query" else "reference image (polarity-invariant strip)"
        console.print(
            Panel(
                f"[bold cyan]JEV RADAR[/] · UCB-Box bandit quadtree · zero segmentation\n"
                f"scene {w}×{h} · target = {what}\n"
                f"budget {ev['config']['max_calls']} calls · UCB c={ev['config']['c']} · overlap {ev['config']['overlap']:.0%}",
                border_style="cyan",
            )
        )
    elif t == "select":
        top = ev["ucb"][-1] if ev["ucb"] else []
        best = max(top, key=lambda r: r["ucb"]) if top else None
        tail = f" (Q {best['q']:.2f} + bonus {best['bonus']:.2f} = UCB {best['ucb']:.2f})" if best else ""
        console.print(f"{_prefix(ev)} [white]select[/] [bold]{ev['node']}[/]{tail}")
    elif t == "backtrack":
        console.print(f"{_prefix(ev)} [bold magenta]↩ BACKTRACK[/] {ev['src']} → [bold]{ev['dst']}[/] via {ev['pivot']} (Q {ev['q']:.2f})")
    elif t == "expand":
        x0, y0, x1, y1 = ev["rect"]
        console.print(f"{_prefix(ev)} [cyan]expand[/] {ev['node']} [{x1 - x0}×{y1 - y0}] Choice+Noul over {len(ev['children'])} overlapping tiles · none={ev['choice'].get('none', 0):.2f}")
        tab = Table(box=None, show_header=True, header_style="dim", padding=(0, 1))
        for col in ("tile", "rect", "Choice p", "Noul", "belief"):
            tab.add_column(col)
        best = max(ev["children"], key=lambda c: c["belief"])["id"]
        for i, ch in enumerate(ev["children"]):
            r = ch["rect"]
            style = "bold green" if ch["id"] == best else ""
            tab.add_row(
                f"[{style}]{ch['id']}[/]" if style else ch["id"],
                f"{r[0]},{r[1]} {r[2] - r[0]}×{r[3] - r[1]}",
                f"{ev['choice'].get(f't{i}', 0):.2f}",
                f"{ev['nouls'][ch['id']]:.2f}",
                f"{_bar(ch['belief'])} {ch['belief']:.2f}",
            )
        console.print(tab)
    elif t == "lock":
        verdict = "[bold green]PASS[/]" if ev["passed"] else "[bold red]REJECT[/]"
        b = ev["box"]
        console.print(
            f"{_prefix(ev)} [yellow]◎ lock[/] {ev['node']} window {ev['window']} ×3 · Noul {ev['present']:.2f} · Score {ev['match']:.2f} · "
            f"Box ({b[0]:.0f},{b[1]:.0f})-({b[2]:.0f},{b[3]:.0f}) conf {ev['box_confidence']:.2f} → {verdict}"
        )
    elif t == "verify":
        verdict = "[bold green]VERIFIED[/]" if ev["passed"] else "[bold red]REJECT[/]"
        rc, bo = ev["recrop"], ev["blackout"]
        console.print(
            f"{_prefix(ev)} [yellow]⟳ re-crop[/] Noul {rc['present']:.2f} · center Δ {ev['center_dist']:.2f}× target · "
            f"[yellow]■ blackout[/] Noul {bo['present']:.2f} (drop {ev['present_drop']:+.2f}) · Score drop {ev['match_drop']:+.2f} → {verdict}"
        )
    elif t == "explain_away":
        if ev["discounted"]:
            console.print(f"{_prefix(ev)} [dim]explain-away: halved belief of {len(ev['discounted'])} open tiles holding the rejected box[/]")
    elif t == "result":
        if ev["found"]:
            b, c = ev["box"], ev["center"]
            console.print(
                Panel(
                    f"[bold green]FOUND[/] center ({c[0]:.1f}, {c[1]:.1f}) · box ({b[0]:.0f},{b[1]:.0f})-({b[2]:.0f},{b[3]:.0f}) · confidence {ev['confidence']:.2f}",
                    border_style="green",
                )
            )
        else:
            console.print(Panel(f"[bold yellow]ABSTAIN[/] target not found — {ev['reason']}", border_style="yellow"))


def _summary(trace: dict[str, Any]) -> None:
    m, e = trace["metrics"], trace["eval"]
    tab = Table(title=f"{trace['title']} · {trace.get('model')}", show_header=False)
    tab.add_row("calls", str(m["calls"]))
    tab.add_row("wall time", f"{m['wall_ms'] / 1000:.2f}s (sum of API latency {m['api_latency_ms'] / 1000:.2f}s)")
    tab.add_row("input tokens", f"{m['input_tokens']:,}")
    tab.add_row("cost", f"${m['cost_usd']:.5f}")
    if e.get("expected") == "abstain":
        tab.add_row("expected", "abstain")
    elif "iou" in e:
        tab.add_row("ground truth", f"{e['gt_box']} center {e['gt_center']}")
        tab.add_row("IoU / pixel error", f"{e['iou']:.3f} / {e['pixel_error']} px" if e["pixel_error"] is not None else "missed")
    tab.add_row("correct", "[bold green]yes[/]" if e["correct"] else "[bold red]no[/]")
    console.print(tab)


def _config(args: argparse.Namespace) -> Config:
    return Config(max_calls=args.max_calls)


def cmd_locate(args: argparse.Namespace) -> int:
    img = Image.open(args.image)
    target = Target(query=args.query) if args.query else Target.from_reference(Image.open(args.ref))
    loc = Locator(JevClient(), img, target, _config(args), on_event=render_event)
    res = loc.run()
    m = loc.metrics()
    console.print(f"[dim]{m['calls']} calls · {m['input_tokens']:,} input tokens · ${m['cost_usd']:.5f} · {m['wall_ms'] / 1000:.2f}s[/]")
    if args.json:
        print(json.dumps({"found": res.found, "box": res.box, "center": res.center, "reason": res.reason, "metrics": m}))
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    benches = B.benchmarks()
    names = list(benches) if args.name == "all" else [args.name]
    for name in names:
        bench = benches[name]
        target = Target(query=bench.query) if bench.query else Target.from_reference(Image.open(bench.reference))
        loc = Locator(JevClient(), Image.open(bench.image), target, _config(args), on_event=render_event)
        res = loc.run()
        trace = B.build_trace(bench, loc, res)
        out = Path(args.out) / f"{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(trace, indent=1) + "\n")  # write first: a live run is never lost to a bad check
        B.validate_trace(trace)
        _summary(trace)
        console.print(f"[dim]trace → {out}[/]")
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    trace = B.load_trace(Path(args.trace))
    for ev in trace["events"]:
        render_event(ev)
    _summary(trace)
    return 0


def cmd_scenes(_: argparse.Namespace) -> int:
    meta = B.generate_scenes()
    console.print_json(json.dumps(meta))
    return 0


def cmd_bundle(args: argparse.Namespace) -> int:
    traces = {}
    for p in sorted(Path(args.traces).glob("*.json")):
        traces[p.stem] = B.load_trace(p)
    out = Path(args.out)
    out.write_text("// Generated by `jev-radar bundle` from data/traces/*.json. Do not edit.\nwindow.JEV_TRACES = " + json.dumps(traces, separators=(",", ":")) + ";\n")
    console.print(f"bundled {len(traces)} traces → {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jev-radar", description="Find a tiny target in any large image with Jev, no segmentation.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("locate", help="search one image live")
    p.add_argument("image")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ref", help="reference picture of the target")
    g.add_argument("--query", help="natural-language description of the target")
    p.add_argument("--max-calls", type=int, default=Config.max_calls)
    p.add_argument("--json", action="store_true", help="also print the result as JSON")
    p.set_defaults(fn=cmd_locate)

    p = sub.add_parser("bench", help="run a recorded benchmark live and write its trace")
    p.add_argument("name", choices=["wall", "absent", "relocated", "dashboard", "dashboard-query", "all"])
    p.add_argument("--out", default=str(B.TRACES))
    p.add_argument("--max-calls", type=int, default=Config.max_calls)
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("replay", help="replay a recorded trace in the terminal (offline)")
    p.add_argument("trace")
    p.set_defaults(fn=cmd_replay)

    p = sub.add_parser("scenes", help="regenerate the benchmark scenes")
    p.set_defaults(fn=cmd_scenes)

    p = sub.add_parser("bundle", help="bundle traces for the offline web visualizer")
    p.add_argument("--traces", default=str(B.TRACES))
    p.add_argument("--out", default=str(B.ROOT / "web" / "traces.js"))
    p.set_defaults(fn=cmd_bundle)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
