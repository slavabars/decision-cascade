# Dino: the head decides when to call the simulator

**English** · [Русский](README.md)

Chrome Dinosaur Game in a real browser: cacti and pterodactyls rush toward the dinosaur, and a cascade chooses one of three actions — `run`, `jump`, `duck`. The `action` head acts on its own while confident; below the `0.999` threshold the simulator takes over and rolls the world 40 frames ahead for each action.

![Demo: the cascade plays the dinosaur game, night falls near the end](demo.gif)

*20 seconds of browser recording (starting at speed 25): 744 points, 0 crashes, 50% escalations; night mode turns on at 700 points.*

## Quick start

The trained heads are published in the [`dino-v1`](https://github.com/slavabars/decision-cascade/releases/tag/dino-v1) release ([`dino-v1-weights.tar.gz`](https://github.com/slavabars/decision-cascade/releases/download/dino-v1/dino-v1-weights.tar.gz)). The script checks `checkpoints/packs/dino/metadata.json`, downloads and SHA-256-verifies the archive if it is missing, and launches the browser game:

```bash
.venv/bin/pip install "decision-cascade[dino]"
bash examples/games/dino/quickstart.sh
```

The browser window is visible by default; use `--headless` for no window and `--start-speed 25` to test the maximum speed. To download only the heads: `bash examples/games/dino/fetch_heads.sh`. A rerun does not download the pack again. Override the release URL with `DINO_PACK_URL` or the target directory with `PACK`.

## Why this is here

This is the third game after chess and the maze, and the most real-time one: a decision is needed every frame, and a mistake means an instant crash. The roles are separated as honestly as in the other examples:

| Who | What it does |
| --- | --- |
| the `action` head | a linear `Choice` over a text state: `run` / `jump` / `duck` |
| features | speed, gap and time-to-collision, obstacle type and height, dinosaur altitude and velocity, second cactus |
| simulator | a copy of the game world; tries `run` / `jump` / `duck` for 40 frames |
| cascade | the head when `confidence >= 0.999`, otherwise escalate to the simulator |

The label is not invented by a human: the simulator rolls the world 40 frames forward with each action and picks the one that survives; among safe actions it prefers `run`, and for the nearest pterodactyl it prefers `duck`. The head learns to predict that choice from features rather than memorize pixels.

## Installation

The game and simulator need only the project itself. The browser and GIF recording additionally need Playwright and ffmpeg:

```bash
.venv/bin/pip install "decision-cascade[dino]"
.venv/bin/playwright install chromium ffmpeg   # if there is no system Chrome
```

The browser runner first tries system Chrome, then Playwright's bundled Chromium. Building the GIF needs system `ffmpeg` (`ffmpeg -version`).

## The full loop

```bash
# 0. heads: check or download the trained pack from the dino-v1 release
bash examples/games/dino/fetch_heads.sh

# 1. data: 100 episodes of 2500 frames, starting speeds 6..25,
#    label is the action that survives for 40 frames (~40k examples, ~5 minutes)
.venv/bin/python -m examples.games.dino.dataset --out data/dino/dino.jsonl

# 2. the head: the standard train_benchmark and temperature calibration
#    (steps 1–2 are for retraining; step 0 is enough to play)
.venv/bin/python -m examples.games.dino.train \
  --data data/dino/dino.jsonl --out checkpoints/packs/dino

# 3. evaluation in the simulator (fast, no browser)
.venv/bin/python -m examples.games.dino.play_sim \
  --pack checkpoints/packs/dino --episodes 10 --max-frames 5000

# 4. one browser game (0 seconds = until Ctrl+C)
.venv/bin/python -m examples.games.dino.play_browser \
  --pack checkpoints/packs/dino --start-speed 25 --duration 120

# 5. record a GIF from the browser (it downloads the heads too)
bash examples/games/dino/record.sh
```

In the browser the game runs indefinitely until `Ctrl+C`; after a crash it restarts automatically. In a normal run the speed grows from 6 to 25 in about 5 minutes, so `--start-speed 25` is there to test the maximum right away.

## What counts as a metric

Dataset: 100 episodes × 2500 frames, 40,425 balanced examples (`run` 28,875, `jump` 3,895, `duck` 7,655). A 70/15/15 split, `feature_dim=2048`, 10,000 steps, `lr=0.05`, temperature 1.19.

| Metric (test, n=6064) | Value |
| --- | ---: |
| Accuracy | 0.979 |
| NLL | 0.067 |
| Validation accuracy (n=6064) | 0.981 |

Cascade and fallback evaluation:

| Mode | Conditions | Result |
| --- | --- | ---: |
| the `head` alone | simulator, start speed 25, 3×2000 frames | 3/3 crashes, 65 frames on average |
| cascade `0.999` | simulator, start speed 20, 3×4000 frames | 0 crashes, score 2200, 27% escalations |
| cascade `0.999` | simulator, start speed 25, 5×5000 frames | 0 crashes, score 3125, 29% escalations |
| cascade `0.999` | browser, start speed 25, 120 seconds | 0 crashes, score 4490, 39% escalations |

The head alone crashes almost immediately at speed 25: the data does not cover every borderline combination, and a one-frame mistake at that speed costs a life. That is why the default threshold is high: the cascade trusts the head only when it is almost certain and otherwise pays for the 40-frame rollout. This is visible in the GIF: the head makes about half the decisions and the simulator handles the hard ones.

## How the game works

- The open-source Chrome Dinosaur Game extracted from Chromium is used (BSD license, `game/LICENSE`). Our part is the agent, simulator, features, labeling, cascade and recording.
- The maximum speed is raised from 13 to 25. So that a jump can land before the next obstacle at high speed, obstacles spawn at `max(600, speed * 48)` pixels.
- Night mode is restored: the extracted `index.css` lacked the `.inverted` rule; now at 700, 1400, ... points the background turns black and the canvas is inverted.
- The browser uses a deterministic 60 Hz clock and holds the jump key until landing; state is read from `Runner`, actions are sent as Space / ArrowDown.

## Limitations

- This is **not** reinforcement learning: the head is linear and learns from simulator actions, while the simulator itself is a plain 40-frame search over three actions.
- The simulator and features are written for this specific game; the numbers do not transfer to other arcades.
- `0.999` is a chosen threshold, not a universal constant: lowering it makes the head act on its own more often, but at speed 25 the crash risk grows.
- One GIF shows one recording, not a distribution; the table numbers come from the simulator and browser on our machine.
