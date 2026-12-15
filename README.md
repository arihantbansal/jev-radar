# Jev Radar (`UCB-Box`)

Find a tiny target in any large image with TypeSafe's Jev, without segmenting the image.

Most solutions to the Jev logo challenge threshold the black background (`red > 96`), label connected components, and score each blob. That works only on the challenge wall. Jev Radar never thresholds, labels or color-filters the scene. It treats the search as best-arm identification over an overlapping spatial quadtree. Jev supplies every judgment about *where*. Code owns the geometry, the bandit bookkeeping and the decision policy.

The same CLI, with the same thresholds, finds the outline logo on the pink challenge wall, abstains when the logo is erased, follows the logo when it is moved, finds an orange logo on a colorful analytics dashboard, and finds "the tiny red rocket icon" from a text query alone.

## Live results

These are single recorded live runs against `jev-latest`, which resolved to `jev-1.14.0`. Traces are in `data/traces/`. Cost is input tokens × $0.042/Mtok (output tokens are free).

| Benchmark | Target | Result | Calls | Wall time | Input tokens | Cost | Pixel error | IoU |
|---|---|---|---:|---:|---:|---:|---:|---:|
| TypeSafe challenge wall, 1671×941 | reference logo | found center (1185.3, 619.2) | 6 | 9.49 s | 45,868 | $0.00193 | 5.4 px | 0.601 |
| Absent-target wall (logo erased) | reference logo | **abstained**: correct | 14 | 19.37 s | 131,711 | $0.00553 | – | – |
| Relocated-logo wall (moved to top-left) | reference logo | found center (285.9, 270.0) | 6 | 8.53 s | 45,879 | $0.00193 | 7.1 px | 0.572 |
| Cluttered dashboard, 1600×900, 138 icons | reference logo | found center (1119.6, 483.2) | 6 | 3.83 s | 44,648 | $0.00187 | 16.4 px | 0.300 |
| Same dashboard, bonus | text: "the tiny red rocket icon" | found center (797.1, 703.1) | 6 | 4.54 s | 38,064 | $0.00160 | 0.1 px | 0.793 |

All five recorded runs are correct. "Correct" means the center lies within one target size of the ground-truth center for a present target, and `FOUND=False` for the absent wall.

- **Challenge wall.** The ground-truth box is (1176, 599)–(1198, 629), center (1187, 614). The given answer is (1186, 614).
- **Development runs.** Every live run during development was also correct: wall 2/2, absent 3/3, relocated 2/2, dashboard 1/1, query 1/1. The absent wall abstained after 12, 18 and 14 calls in its three runs, because Jev's probabilities vary slightly from run to run.
- **Total spend.** About $0.031, including probes and re-runs.
- **Wall time.** Wall time can be lower than summed API latency because the two verification requests run concurrently.

## How it works

```
scene ──► root tile (whole image)
           │
           ▼
   ┌───────────────── UCB1 descent ─────────────────┐
   │ child = argmax  Q + c·√(ln N_parent / (n + 1)) │◄─────────────┐
   └────────────────────────────────────────────────┘              │
           │ unexpanded, large                 │ leaf (≤300 px)    │
           ▼                                   ▼                   │
  EXPAND (1 request)                 LOCK (1 request, ×3 upscale)  │
  split into 2×2 / 3×2 tiles          Noul  present?               │
  with 30% overlap                    Score how close a match?     │
  Choice  which tile? (+ none)        Box   where?                 │
  Noul    per tile, companion          │ pass: Noul ≥ .70 ∧ Score ≥ .55
  belief = √(Noul·Choice/max)·(1−none) ▼                           │
           │                      VERIFY (2 concurrent requests)   │
           │                        re-crop  Box + Noul, centered  │
           │                        blackout same window, box      │
           │                                 filled with local bg  │
           │                        pass: re-crop Noul ≥ .60,      │
           │                              centers agree,           │
           │                              Noul drops ≥ .15         │
           │                         │ pass ──► FOUND              │
           │                         │ fail ──► reject leaf,       │
           │                         │          explain-away       │
           └── backprop reward ──────┴─────────────────────────────┘
               (max child belief, or 0 for a rejected leaf)
     ABSTAIN when best remaining belief < 0.15, 4 locks fail, or 18 calls are spent
```

- **Overlapping quadtree** (`quadtree.py`). Each node splits into a grid that keeps children near-square: 3×2 for wide tiles, 2×2 otherwise. Neighbors share 30% of a child's size. Any target smaller than that shared band lies wholly inside at least one child, so a target on a seam is never cut in half. The challenge logo sits on a root seam, and the tests check this property.
- **Bandit over space** (`quadtree.py`). Every node keeps a prior belief, a visit count and a reward sum. Q starts at the belief, which counts as one pseudo-observation. When zooming in disappoints, the low reward pulls Q down along the whole path. UCB1 then jumps to the best sibling branch, and the trace records this as a `backtrack`. Greedy zooming would stay stuck under a false positive.
- **All four primitives** (`locator.py`):
  - **Choice** ranks the overlapping tiles against each other, with a `none` option.
  - A companion **Noul** per tile judges each tile on its own.
  - **Score** grades how closely the best candidate matches, on four described levels.
  - **Box** gives the edges.
- **Native-scale lock.** A 400 px tile left at native size gave Box confidence 0.30 in an early probe. Leaves are therefore at most ~240×190 px, padded 12% and upscaled ×3 before the lock question, so a 22×30 px logo becomes about 66×90 px.
- **Counterfactual blackout.** The predicted box, padded 25%, is filled with the median color of a thin ring around it, and the same window is asked again. A real target makes presence collapse:

  | Benchmark | Noul before | Noul after blackout | Drop |
  |---|---:|---:|---:|
  | wall | 0.72 | 0.35 | +0.37 |
  | relocated | 0.73 | 0.19 | +0.54 |
  | dashboard | 0.87 | 0.07 | +0.80 |
  | rocket | 0.98 | 0.07 | +0.91 |

- **Explain-away.** A rejected candidate probably drove the beliefs of every overlapping tile that contains it. Those tiles, including ones created later, have their belief halved, so the search does not re-lock the same decoy through a neighboring leaf.
- **Polarity-invariant reference.** The reference is sent as a strip: the logo beside its inverted grayscale twin. The instructions say the copy may appear "in any color or tint, possibly as a thin outline", which covers the dark-on-pink logo versus the pink-outline-on-black target without hardcoding any color. In query mode the description replaces the reference.

### What "zero segmentation" does and does not mean

The locator never thresholds pixels, labels components or filters by color. Two honest caveats:

1. The blackout fill is the median RGB of a 6 px ring around the predicted box. That is a pixel statistic, not a detector.
2. The benchmark *scene generators* in `benchmarks.py` use pixel masks to erase and move the logo when building test images. The locator never sees those masks.

## Honest limits

- **Thresholds were tuned on probes of the challenge wall only.** The probes were the target crop versus two hexagon decoys. The dashboard and the text query were held out.
- **The challenge-wall margin is thin.** On the wall, the target's lock Noul was 0.72 against a 0.70 gate. Decoy locks on the absent wall scored 0.38–0.68. A different Jev release could cross that line.
- **Jev's Box runs slightly tall and low on these targets.** That shows on the wall (+5 px in y) and the dashboard, where IoU is 0.30 but the center is inside the logo's footprint. No offset is applied, because it would overfit.
- **Abstaining costs more than finding.** The absent run spends 14 calls exploring every root branch before it gives up. That is the price of not hallucinating, and it is still $0.0055.
- **One run per benchmark is recorded.** This is a demonstration, not a statistical evaluation.

## Reproduce

```bash
uv sync
uv run pytest                                   # offline: geometry, UCB, backtracking, abstention, traces
uv run jev-radar scenes                         # regenerate data/scenes (deterministic)

export TYPESAFE_API_KEY=...                     # read from the environment only
uv run jev-radar bench wall                     # or: absent | relocated | dashboard | dashboard-query | all
uv run jev-radar locate path/to/image.jpg --ref path/to/target.png
uv run jev-radar locate path/to/image.jpg --query "the tiny red rocket icon"

uv run jev-radar replay data/traces/wall.json   # re-print a recorded run, no API calls
uv run jev-radar bundle                         # data/traces/*.json -> web/traces.js
open web/index.html                             # offline Radar Replay visualizer
```

`scripts/fetch_assets.py` restores `assets/challenge.jpg` and `assets/typesafe_logo.png` from a local copy and checks their SHA-256 hashes.

## Radar Replay visualizer

`web/index.html` works from `file://` with no server and no network. It loads the bundled traces from `web/traces.js` and the scene images by relative path.

- Switch between the five recorded runs with the tabs or the keys 1–5.
- Step through events with the arrow keys, or play them as an animation.
- The stage shows quadtree subdivisions, a belief heatmap, the UCB1 table (Q versus exploration bonus), backtracking pulses, the lock window and the Box snap.
- The insets show the counterfactual blackout before and after, with a presence-drop chart.
- Live counters show calls, tokens, spend and elapsed time for each step.
- Deep links work, for example `web/index.html#run=absent&step=-1`.

## Layout

```
src/jev_radar/
  client.py      HTTP client for POST /v1/systemone, image assets, per-call token and latency records
  quadtree.py    overlapping split geometry, UCB1 selection, backprop, backtrack detection
  locator.py     Choice/Noul expansion, native-scale Box lock, re-crop + blackout verification, search loop
  benchmarks.py  ground truth, scene generators, evaluator, trace schema and validator
  cli.py         locate | bench | replay | scenes | bundle, with streaming rich output
tests/           mocked-Jev tests: geometry, seam coverage, UCB, backtracking, explain-away, abstention, traces
data/scenes/     generated benchmark scenes and their ground truth (scenes.json)
data/traces/     recorded live runs
web/             offline replay visualizer
```
