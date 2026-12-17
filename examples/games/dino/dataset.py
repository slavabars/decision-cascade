"""Сбор размеченных позиций: состояние -> «что делать дальше».

Партии играются смешанной политикой: обычно безопасный просчёт, иногда
случайное действие (``epsilon``), чтобы в данных были и опасные позиции, и
поздние прыжки. Метка — действие, которое выживает по просчёту (см. oracle.py).
Редкие классы (jump/duck) не выбрасываются, а «run» прореживается — иначе
линейная голова выучила бы «всегда бежать».
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from examples.games.dino.features import ACTIONS, observation_from_sim, text_state
from examples.games.dino.oracle import DEFAULT_HORIZON, oracle_action
from examples.games.dino.sim import Sim


def generate(
    *,
    episodes: int = 100,
    frames: int = 2500,
    horizon: int = DEFAULT_HORIZON,
    stride: int = 1,
    epsilon: float = 0.08,
    seed: int = 0,
    balance: float = 2.5,
    progress: bool = True,
) -> list[dict]:
    rng = random.Random(seed)
    examples: list[dict] = []
    start_speeds = tuple(float(speed) for speed in range(6, 26))
    for episode in range(episodes):
        start_speed = rng.choice(start_speeds)
        sim = Sim(seed=seed * 10_000 + episode, start_speed=start_speed)
        for frame in range(frames):
            if sim.crashed:
                start_speed = rng.choice(start_speeds)
                sim = Sim(
                    seed=seed * 10_000 + episode * 1000 + frame,
                    start_speed=start_speed,
                )
            state = text_state(observation_from_sim(sim))
            label = oracle_action(sim, horizon)
            if frame >= 8 and frame % stride == 0:
                examples.append(
                    {
                        "id": f"e{episode:03d}-f{frame:05d}",
                        "state": state,
                        "labels": {"action": label},
                        "score": sim.score,
                        "speed": round(sim.speed, 3),
                    }
                )
            if rng.random() < epsilon:
                action = rng.choice(ACTIONS)
            else:
                action = label
            sim.step(action)
        if progress:
            counts = {a: 0 for a in ACTIONS}
            for example in examples:
                counts[example["labels"]["action"]] += 1
            print(
                f"эпизод {episode + 1}/{episodes}: {len(examples)} примеров "
                f"{counts}",
                flush=True,
            )

    rare = [ex for ex in examples if ex["labels"]["action"] != "run"]
    common = [ex for ex in examples if ex["labels"]["action"] == "run"]
    keep = min(len(common), int(len(rare) * balance)) if rare else len(common)
    if keep < len(common):
        common = rng.sample(common, keep)
    balanced = common + rare
    rng.shuffle(balanced)
    return balanced


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/dino/dino.jsonl"))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--frames", type=int, default=2500)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--epsilon", type=float, default=0.08)
    parser.add_argument("--seeds", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--balance", type=float, default=2.5)
    args = parser.parse_args(argv)

    examples = generate(
        episodes=args.episodes,
        frames=args.frames,
        horizon=args.horizon,
        stride=args.stride,
        epsilon=args.epsilon,
        seed=args.seed,
        balance=args.balance,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")
    counts = {a: 0 for a in ACTIONS}
    for example in examples:
        counts[example["labels"]["action"]] += 1
    print(f"-> {args.out}: {len(examples)} примеров, {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
