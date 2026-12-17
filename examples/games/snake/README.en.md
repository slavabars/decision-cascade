# Snake: the head decides when to follow the cycle

**English** · [Русский](README.md)

Classic snake on a 10×10 grid: food appears on free cells, and the win condition is
to fill the whole board (97 apples from a starting length of 3). A board with an even
height has a Hamiltonian cycle: if the body stays a continuous arc along it, the
snake will eat the whole board. But following the cycle is conservative, while a
greedy shortcut to food is shorter — and sometimes cuts through the body. The
`need_safe` head predicts whether the cheap shortcut and the safe move diverge, and
only then switches to the cycle route.

![Demo: the head enables the safe shortcut where the greedy move diverges from it](demo.gif)

*14-second GIF (seed 1005, recording sped up ×4): 97 points, board cleared, length 100, 43% escalations.*

## Quick start

The trained heads are published in the [`snake-v1`](https://github.com/slavabars/decision-cascade/releases/tag/snake-v1) release ([`snake-v1-weights.tar.gz`](https://github.com/slavabars/decision-cascade/releases/download/snake-v1/snake-v1-weights.tar.gz)). The script checks `checkpoints/packs/snake/metadata.json` and `heads.pt`, downloads and SHA-256-verifies the archive if it is missing, and launches a game:

```bash
# once, if .venv is not set up yet (root README, "Environment setup")
bash scripts/bootstrap-user.sh
bash examples/games/snake/quickstart.sh
```

By default the game runs in animated demo mode on seed 1005 with threshold 0.1; other flags go to `play.py` (e.g. `--seed 11`, `--size 12x8`, `--milestone 300`, `--delay 0`). To download only the heads: `bash examples/games/snake/fetch_heads.sh`. A rerun does not download the pack again. Override the release URL with `SNAKE_PACK_URL` or the target directory with `PACK`.

## Why this is here

This is the second arcade game after the maze, but with a different cost of a
decision: there are no lives and no randomness — one wrong move can seal the exit and
loop the snake. On the other hand, the board and rules are deterministic, and the
safe policy provably clears the board.

The roles are separated honestly:

| Who | What it does |
| --- | --- |
| greedy `cheap_move` | Manhattan shortcut to food without a cycle check: cheap, but cuts itself |
| safe `safe_move` | the same shortcut, but only forward along the cycle to the food and before the tail; otherwise a cycle step |
| the `need_safe` head | predicts whether the cheap and safe moves diverge |
| the cascade | at `need_safe ≥ 0.1` pays for the safe move, otherwise takes the greedy one |

An escalation is the share of conservative moves: the safe shortcut follows the
cycle instead of cutting through. The cost is visible in the escalation share, and
quality is measured by wins and points.

## Installation

The game needs nothing beyond the project itself. Recording a GIF needs the binaries:

```bash
# https://github.com/asciinema/asciinema/releases
# https://github.com/asciinema/agg/releases
```

## The full loop

```bash
# 0. heads: check or download the trained pack from the snake-v1 release
bash examples/games/snake/fetch_heads.sh

# 1. data: 24 games with the safe policy and 5% noise, the label is whether the
#    cheap and safe moves diverge (~11k positions, seconds)
.venv/bin/python -m examples.games.snake.dataset --out data/snake/snake.jsonl

# 2. the head: the standard train_benchmark and temperature gate
#    (steps 1–2 are for retraining; step 0 is enough to play)
.venv/bin/python -m examples.games.snake.train \
  --data data/snake/snake.jsonl --out checkpoints/packs/snake

# 3. evaluation: wins, deaths and escalation share over 20 held-out episodes
.venv/bin/python -m examples.games.snake.evaluate --pack checkpoints/packs/snake

# 4. one game
.venv/bin/python -m examples.games.snake.play \
  --pack checkpoints/packs/snake --seed 1005

# 5. GIF recording (it downloads the heads too)
bash examples/games/snake/record.sh
```

The board size is set with `--size WxH` (even height, e.g. `12x8` or `8x8`); for a
new size, regenerate the dataset and train the head with the same `--size`. The
default 10×10 board needs no extra flags.

## What counts as a metric

The label is not invented by a human: `need_safe = 1` if the greedy and safe moves
differ in that position. This is exactly the event worth paying for a conservative
move for, so training and evaluation use the same criterion.

Dataset: 24 games, 11,274 positions, `need_safe = 1` in 53% (splits 6764/2255/2255).
Training: `feature_dim=256`, 2000 steps, `lr=0.1`, temperature 1.0 (the "do no harm"
gate kept it unchanged).

| Metric (test, n=2255) | Value |
| --- | ---: |
| Share of positions with `need_safe = 1` | 53% |
| Accuracy | 0.995 |
| Brier | 0.0047 |
| ECE (10 bins) | **0.0049** |

Features are a 5×5 window around the head, food and tail offsets, reachable area,
exits, length, and the geometry of the greedy move along the cycle (slack, forward
distance, whether it matches the cycle step, number of candidates in the window).

## Cost against quality

20 episodes (seeds 1000..1019, held out), 10×10 board, 6000-step limit:

| Policy | Wins | Deaths | Score | Escalations |
| --- | ---: | ---: | ---: | ---: |
| greedy | 0/20 | 20 | 23.4 | 0% |
| **cascade 0.1** | **20/20** | 0 | **97.0** | **41%** |
| safe | 20/20 | 0 | 97.0 | 100% |

The maximum is 97 points (100 cells minus the starting length of 3). The cascade
clears the board on all 20 seeds, paying for a conservative move on 41% of steps;
59% of moves are cheap greedy shortcuts. The unguarded greedy policy dies after 23
apples on average.

The 0.1 threshold is chosen with a margin: on the safe trajectories of these seeds
the minimum predicted probability among positions with `need_safe = 1` is about
0.135. A lower threshold switches to the safe route more often; a higher one risks
missing a dangerous shortcut, and a single missed guard is enough to get stuck. For
your own data or another board size, tune the threshold again from the same table.

## Limitations

- This is **not** reinforcement learning: the head is linear, trained on labels of
  policy divergence, and the policies themselves are a greedy shortcut and a cycle
  walk.
- A Hamiltonian cycle exists only for an even height; other sizes require
  regenerating the dataset and the head with `--size`.
- Accuracy of 0.995 is not 100%: new seeds and board sizes may contain misses, which
  is why the threshold is chosen from a measured margin rather than by eye.
- One GIF shows one game, not a distribution; the numbers in the table come from 20
  episodes on held-out seeds.
