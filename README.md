# Jev Radar (`UCB-Box`)

Find a tiny target in any large image with TypeSafe's Jev, without segmenting the image.

Segmentation-and-label pipelines work cleanly on uniform-background icon sheets, but break on cluttered colorful scenes, dashboards, or crowds. Jev Radar never thresholds, labels or color-filters the scene. It treats the search as best-arm identification over an overlapping spatial quadtree. Jev supplies every judgment about *where*. Code owns the geometry, the bandit bookkeeping and the decision policy.

The same CLI, with the same frozen thresholds, finds the outline logo on the pink challenge wall, abstains when the logo is erased, follows the logo when it is moved, finds an orange logo on a colorful analytics dashboard, finds "the tiny red rocket icon" from a text query alone, and finds Pip in `@dave8172`'s external 521-person, 26-decoy hard-mode crowd scene after rejecting a decoy and backtracking across the root.

## Live results

These are single recorded live runs against `jev-latest`, which resolved to `jev-1.14.0`. Traces are in `data/traces/`. Cost is input tokens × $0.042/Mtok (output tokens are free).

| Benchmark | Target | Result | Calls | Wall time | Input tokens | Cost | Pixel error | IoU |
|---|---|---|---:|---:|---:|---:|---:|---:|
| TypeSafe challenge wall, 1671×941 | reference logo | found center (1185.3, 619.2) | 6 | 9.49 s | 45,868 | $0.00193 | 5.4 px | 0.600 |
| Absent-target wall (logo erased) | reference logo | **abstained**: correct | 18 | 20.34 s | 166,837 | $0.00701 | – | – |
| Relocated-logo wall (moved to top-left) | reference logo | found center (285.9, 270.0) | 6 | 8.53 s | 45,879 | $0.00193 | 7.1 px | 0.572 |
| Cluttered dashboard, 1600×900, 138 icons | reference logo | found center (1119.6, 483.2) | 6 | 3.83 s | 44,648 | $0.00187 | 16.4 px | 0.300 |
| Same dashboard, bonus | text: "the tiny red rocket icon" | found center (797.1, 703.1) | 6 | 4.54 s | 38,064 | $0.00160 | 0.1 px (0.8 px rasterized) | 0.793 |
| Where's Pip? hard-1, 1536×1536, 521 people, 26 decoys *(by [@dave8172](https://quirkyagents.com/wizard/projects/wheres-pip/play/))* | reference Pip (28×48 px) | found center (1288.4, 158.7) after 1 decoy reject + root backtrack | 12 | 8.20 s | 112,807 | $0.00474 | 10.8 px | 0.544 |

All six recorded runs are correct. "Correct" means the center lies within one target size of the ground-truth center for a present target, and `FOUND=False` for the absent wall.

- **Challenge wall.** The ground-truth box is (1176, 599)–(1198, 629), center (1187, 614). The given answer is (1186, 614).
- **External crowd benchmark (`pip`).** Run with frozen thresholds on `hard-1.png` + `pip.png` from `@dave8172`'s public [Where's Pip? You vs Jev](https://quirkyagents.com/wizard/projects/wheres-pip/play/) game (521 people, 26 lookalike decoys; note that `@dave8172`'s own page already includes a Jev solver — we use his hard-mode crowd scene here as a third-party stress test with ground truth from his upstream `scenes.json`). Jev initially descended into the wrong root quadrant (`n0.0`), rejected a decoy lock (`Noul 0.65 < 0.70`), discounted overlapping tiles, and UCB exploration backtracked across the root to `n0.1` to lock and verify Pip (`Noul 0.83 → 0.16` under blackout). Out of respect for upstream rights, the two Where's Pip PNGs are not redistributed in Git; run `uv run jev-radar fetch-pip` to download them locally into `data/external/` (gitignored) for live re-runs or viewing the 6th scene in Radar Replay.
- **Historical trace note.** The four earlier positive traces (`wall`, `relocated`, `dashboard`, `dashboard-query`) were recorded before the below-floor UCB display prune was added; `absent` and `pip` were recorded after. `tests/test_traces.py` replays all six traces' recorded Jev answers offline through the current `Locator` and verifies identical calls, decisions, and boxes.
- **Substantiated trace spend.** The 6 committed live traces total **454,103 input tokens ($0.01907)** across 54 Jev calls. *(Separately observed during development before final trace capture, not committed as traces: additional tuning, an earlier absent run, and an initial blind Pip test totaled ≈$0.036.)*
- **Rocket bounds note.** The metadata box reports 0.11 px center error; measured against actual Pillow-rasterized changed pixels `(787, 689)–(806, 716)`, center error is **0.81 px**.
- **Wall time.** Wall time can be lower than summed API latency because the two verification requests run concurrently.

## How it works

```
scene ──► root tile (whole image)
           │
           ▼
   ┌──────────── UCB1-inspired descent ──────────────┐
   │ child = argmax  Q + c·√(ln(N_parent+1)/(n + 1)) │◄────────────┐
   │ (open leaves with Q < 0.15 pruned before pick)  │             │
   └─────────────────────────────────────────────────┘             │
           │ unexpanded, large                 │ leaf (≤300 px)    │
           ▼                                   ▼                   │
  EXPAND (1 request)                 LOCK (1 request, ×3 upscale)  │
  split into 2×2 / 3×2 / 2×3 tiles    Noul  present?               │
  with 30% overlap                    Score how close a match?     │
  Choice  clearest complete tile?     Box   where?                 │
  Noul    per tile, companion          │ pass: valid Box,          │
  belief = √(Noul·Choice/max)·(1−none) │ Noul ≥ .70 ∧ Score ≥ .55  │
           │                           ▼                           │
           │                      VERIFY (2 concurrent requests)   │
           │                        re-crop  Box + Noul, centered  │
           │                        blackout same window, box      │
           │                                 filled with local bg  │
           │                        pass: re-crop Noul ≥ .60,      │
           │                              centers agree,           │
           │                              Noul drops ≥ .15         │
           │                         │ pass ──► FOUND              │
           │                         │ fail ──► reject leaf,       │
           │                         │          near-leaf discount │
           └── backprop reward ──────┴─────────────────────────────┘
               (max child belief, or 0 for a rejected leaf)
     ABSTAIN when no open leaf has Q ≥ 0.15, 4 locks fail, or 18 calls are spent
```

- **Overlapping quadtree** (`quadtree.py`). Each node splits into a grid that keeps children near-square: `3×2` for wide tiles, `2×3` for tall tiles, `2×2` otherwise. Neighbors share 30% of a child's size. Any target smaller than that shared band lies wholly inside at least one child, so a target on a seam is never cut in half. The tests check that targets fit across seam intersections.
- **UCB1-inspired bandit over space** (`quadtree.py`). Every node keeps a prior belief, a visit count and a reward sum. Q starts at the belief, which counts as one pseudo-observation. Open leaves below `q_floor` (`0.15`) are pruned during selection so a low-belief branch with a high exploration bonus cannot trigger premature abstention while higher-belief branches remain. When zooming in disappoints, the low reward pulls Q down along the path and UCB jumps to the best remaining sibling (`backtrack`).
- **All four primitives** (`locator.py`):
  - **Choice** picks the clearest complete occurrence across overlapping tiles (explicitly allowing duplicates and `none`).
  - A companion **Noul** per tile judges each tile on its own.
  - **Score** grades how closely the best candidate matches, on four described levels.
  - **Box** gives the edges (validated for ordered normalized edges and positive confidence before fusion).
- **Native-scale lock.** A 400 px tile left at native size gave Box confidence 0.30 in an early probe. Leaves have maximum side `≤ 300 px`, padded 12% and upscaled ×3 before the lock question, so a 22×30 px logo becomes about 66×90 px.
- **Counterfactual blackout.** The predicted box, padded 25%, is filled with the median color of a thin ring around it, and the same window is asked again. A real target makes presence collapse:

  | Benchmark | Noul before | Noul after blackout | Drop |
  |---|---:|---:|---:|
  | wall | 0.72 | 0.35 | +0.37 |
  | relocated | 0.73 | 0.19 | +0.54 |
  | dashboard | 0.87 | 0.07 | +0.80 |
  | rocket | 0.98 | 0.07 | +0.91 |
  | pip | 0.83 | 0.16 | +0.67 |

- **Near-leaf explain-away.** When a leaf lock is rejected, open **near-leaf tiles** (`max side ≤ 2 × leaf_side`) containing the rejected box's center have their belief halved, and tiles expanded later over rejected box centers start discounted (at most to 0.25×), reducing repeated re-locks of the same decoy without suppressing large root branches that might hold a real target elsewhere.
- **Polarity-invariant reference.** The reference is sent as a strip: the logo beside its inverted grayscale twin. The instructions say the copy may appear "in any color or tint, possibly as a thin outline", which covers the dark-on-pink logo versus the pink-outline-on-black target without hardcoding any color. In query mode the description replaces the reference.

### What "zero segmentation" does and does not mean

The locator never thresholds pixels, labels components or filters by color. Two honest caveats:

1. The blackout fill is the median RGB of a 6 px ring around the predicted box. That is a pixel statistic, not a detector.
2. The benchmark *scene generators* in `benchmarks.py` use pixel masks to erase and move the logo when building test images. The locator never sees those masks.

## Honest limits

- **Thresholds were tuned on probes of the challenge wall only.** The probes were the target crop versus two hexagon decoys. The dashboard, the text query, and the external `Where's Pip?` hard-mode scene were held out and run with frozen thresholds.
- **The challenge-wall margin is thin.** On the wall, the target's lock Noul was 0.72 against a 0.70 gate. Decoy locks on the recorded absent wall scored **0.54–0.62**. A different Jev release could cross that line.
- **UCB exploration is exercised on decoys, not easy single-descent runs.** On the 4 original/synthetic positive runs (`wall`, `relocated`, `dashboard`, `dashboard-query`), Jev picks the right branch immediately and pure greedy descent (`c = 0`) takes the same 6 calls with 0 backtracks. UCB exploration earns its keep when Jev gets misdirected by decoys: on `Where's Pip?` hard mode, `n0.0.2.1.2` fails its decoy lock and UCB's exploration bonus jumps straight out of `n0.0` (bypassing higher-`Q` siblings inside `n0.0`) to `n0.1` and finds Pip.
- **Jev's Box runs slightly tall and low on these targets.** That shows on the wall (+5 px in y) and the dashboard, where IoU is 0.30 and the predicted center `y=483.2` sits 0.2 px below the ground-truth bottom edge `483` (passing the declared 1-target-size center-distance tolerance, though slightly outside the box). No offset is applied, because it would overfit.
- **Abstention is budget-constrained, not exhaustive.** The absent run expands all 6 root branches, backtracks 11 times, and rejects 4 decoy locks across 18 calls ($0.00701) before stopping with 26 open nodes still above `q_floor = 0.15`. Abstaining costs ~3× a clean find, and cannot prove absence outside the call/lock budget.
- **One run per benchmark is recorded.** This is a demonstration, not a statistical evaluation. (The `Where's Pip?` blind test also succeeded on an earlier unrecorded CLI run: 11 calls, $0.00420, center `(1285.7, 164.1)`.)

## Reproduce

```bash
uv sync
uv run pytest -q                                # offline search, verification and 6-trace locator replay
uv run jev-radar scenes                         # regenerate data/scenes (deterministic)
uv run jev-radar fetch-pip                      # optional: download @dave8172's Where's Pip? hard-1 into data/external/

export TYPESAFE_API_KEY=...                     # read from the environment only
uv run jev-radar bench wall                     # or: absent | relocated | dashboard | dashboard-query | pip | all
uv run jev-radar locate path/to/image.jpg --ref path/to/target.png
uv run jev-radar locate path/to/image.jpg --query "the tiny red rocket icon"

uv run jev-radar replay data/traces/wall.json   # re-print a recorded run, no API calls

cd web && pnpm install
pnpm dev                                        # Radar Replay at http://localhost:4321, live-reloads traces
pnpm build && pnpm preview                      # type-check, build web/dist, serve it
```

Both challenge assets are tracked in Git. To recover a missing file, run `git restore assets/challenge.jpg` or `git restore assets/typesafe_logo.png`.

## Radar Replay visualizer

`web/` is a small Astro site with no UI framework. At build time it reads `data/traces/*.json` and the scene images directly (`web/src/lib/traces.ts`), so a freshly recorded trace shows up on the next build with no export step. If you have fetched `@dave8172`'s optional Where's Pip? assets with `uv run jev-radar fetch-pip`, Radar Replay automatically includes the 6th scene with visible creator credit; otherwise it builds cleanly with the 5 self-contained scenes. The first scene's finished state is rendered into the HTML; one short script (`web/src/lib/player.ts`) drives playback, and CSS draws the regions, boxes and comparison. `web/dist/` is static and works from any file server, with no network access.

- It opens on the finished Original run. Switch scenes with the selector or the keys 1–6.
- Scrub the timeline, step with the arrow keys, or press Replay search (Space) to watch the search play at a fixed step tempo (not real-time API pacing; each run's actual wall time is shown in the rail and summary table).
- The stage dims everything outside the active region. Candidate boxes are pink, rejected ones are dashed, and Show answer draws the exact ground-truth box.
- After verification, drag the before/after divider or press and hold it to cover the target and see how far the presence score falls.
- Search details shows the UCB1-inspired table, Choice/Noul expansion scores and coordinates for each step.
- Deep links work, for example `http://localhost:4321/#run=absent&step=-1`. Rows in the results table link to their scene.

## Layout

```
src/jev_radar/
  client.py      HTTP client for POST /v1/systemone, image assets, per-call token and latency records
  quadtree.py    overlapping split geometry, UCB1 selection, backprop, backtrack detection
  locator.py     Choice/Noul expansion, native-scale Box lock, re-crop + blackout verification, search loop
  benchmarks.py  ground truth, scene generators, evaluator, trace writer and replay loader
  cli.py         locate | bench | replay | scenes, with streaming rich output
tests/           mocked-Jev tests: geometry, seam coverage, UCB, backtracking, explain-away, abstention, traces
data/scenes/     generated benchmark scenes and their ground truth (scenes.json)
data/traces/     recorded live runs
web/             Astro replay visualizer (src/lib: trace loader, pure replay model, player)
```
