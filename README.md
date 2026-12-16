# Jev Radar

Zero-segmentation visual search over large images using TypeSafe Jev.

![Jev Radar replaying the search and counterfactual blackout on the challenge wall](docs/wall.webp)

Jev Radar never thresholds pixels, filters colors, or segments blobs. It searches any image with an overlapping spatial quadtree and a UCB bandit using all four Jev primitives (`choice`, `noul`, `score`, `box`), then checks every lock with a counterfactual blackout test: cover the predicted box with the surrounding background color and ask Jev again. If the target is real, Jev's presence score has to drop.

## How it works

1. **Expand (`choice + noul`):** split the active region into overlapping tiles so targets on seams stay intact, then score them in one Jev call.
2. **Select (`UCB`):** zoom into promising tiles while keeping an exploration bonus so failed branches backtrack to other quadrants.
3. **Lock (`noul + score + box`):** once a tile is small enough, upscale it and ask Jev for presence, match score, and a bounding box.
4. **Verify (re-crop + blackout):** re-center on the box and simultaneously test a blacked-out copy. If presence doesn't collapse, reject the lock, discount overlapping tiles, and keep searching.

References are sent beside their inverted grayscale twin so dark-on-light logos match light-on-dark outlines without color rules.

## What works

All recorded runs used the same frozen thresholds on `jev-1.14.0` (traces in `data/traces/`, ~$0.02 total):

- **TypeSafe challenge wall:** found in 6 calls; blackout drops presence `0.72 → 0.35`.
- **Logo erased:** rejects 4 decoys across all 6 root regions and abstains within budget.
- **Relocated logo, cluttered dashboard & text-only search:** finds the moved logo, a tinted logo on a 138-icon dashboard, and `"the tiny red rocket icon"` from text alone (6 calls each).
- **Where's Pip? hard mode:** on `@dave8172`'s 521-person, 26-decoy crowd scene, Jev gets fooled by a top-left decoy, rejects it, backtracks across the root, and verifies Pip (`0.83 → 0.16`).

## Run it

```bash
uv sync
uv run pytest -q                                # offline search, verification + trace replay
uv run jev-radar replay data/traces/wall.json   # replay a run in the terminal

cd web && pnpm install && pnpm build && pnpm preview   # Radar Replay UI
```

Live search on any image:

```bash
export TYPESAFE_API_KEY=...
uv run jev-radar locate path/to/image.jpg --ref path/to/target.png
uv run jev-radar locate path/to/image.jpg --query "the tiny red rocket icon"
```

## Notes

- Abstention is budget-constrained (18 calls / 4 lock checks), not exhaustive, and the challenge-wall lock margin is thin (`0.72` vs `0.70` gate).
- On the 4 easy positive scenes Jev descends straight to the target; UCB backtracking is exercised on decoys (`absent` and `pip`).
- `Where's Pip?` (`hard-1.png`, `pip.png`, and ground truth) is by `@dave8172` ([play page](https://quirkyagents.com/wizard/projects/wheres-pip/play/)). The images aren't redistributed in Git — run `uv run jev-radar fetch-pip` to download them locally into `data/external/` if you want to replay that scene in the web UI.
- Code is MIT ([`LICENSE`](LICENSE)).
