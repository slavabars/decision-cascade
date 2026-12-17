"""Оценка и демо в локальном симуляторе Chrome Dinosaur Game."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from examples.games.dino.agent import DEFAULT_PACK, CascadeAgent
from examples.games.dino.features import observation_from_sim
from examples.games.dino.oracle import DEFAULT_HORIZON
from examples.games.dino.sim import BASE_SPEED, DINO_X, VIEW_W, Sim

CLEAR = "\x1b[2J\x1b[H"
DIM = "\x1b[90m"
BOLD = "\x1b[1m"
GREEN = "\x1b[32m"
YELLOW = "\x1b[33m"
RED = "\x1b[31m"
RESET = "\x1b[0m"


def render(sim: Sim, width: int = 60) -> str:
    cells = [" "] * width
    scale = width / VIEW_W
    x = min(width - 1, int(DINO_X * scale))
    cells[x] = "R" if sim.jumping else ("D" if sim.ducking else "d")
    for obstacle in sim.obstacles:
        ox = int(obstacle.x * scale)
        for offset in range(max(1, int(obstacle.w * scale))):
            pos = ox + offset
            if 0 <= pos < width:
                cells[pos] = "^" if obstacle.type == "PTERODACTYL" else "|"
    return "".join(cells)


def play(
    *,
    pack: Path = DEFAULT_PACK,
    episodes: int = 20,
    max_frames: int = 5000,
    threshold: float = 0.999,
    mode: str = "cascade",
    seed: int = 0,
    start_speed: float = BASE_SPEED,
    horizon: int = DEFAULT_HORIZON,
    demo: bool = False,
    delay: float = 0.03,
) -> dict:
    agent = CascadeAgent(pack, threshold=threshold, mode=mode, horizon=horizon)
    scores, lengths, crashes = [], [], 0
    started = time.perf_counter()
    for episode in range(episodes):
        sim = Sim(seed=seed * 1000 + episode, start_speed=start_speed)
        frames = 0
        while not sim.crashed and frames < max_frames:
            obs = observation_from_sim(sim)
            action, info = agent.decide(obs, sim)
            sim.step(action)
            frames += 1
            if demo:
                print(CLEAR, end="")
                print(f"{BOLD}decision-cascade · dino{RESET}")
                print(render(sim))
                source = info.get("source", "?")
                color = GREEN if source == "head" else YELLOW if source == "escalated" else DIM
                confidence = info.get("confidence")
                conf_text = "-" if confidence is None else f"{confidence:.2f}"
                print(
                    f"{color}action={action:<4} source={source:<9} "
                    f"conf={conf_text}{RESET}"
                )
                print(
                    f"{DIM}score {sim.score} · speed {sim.speed:.1f} · "
                    f"frame {frames}/{max_frames}{RESET}"
                )
                time.sleep(delay)
        if sim.crashed:
            crashes += 1
        scores.append(sim.score)
        lengths.append(frames)
        if not demo:
            print(
                f"эпизод {episode + 1}/{episodes}: score={sim.score} "
                f"frames={frames} speed={sim.speed:.2f}",
                flush=True,
            )

    elapsed = time.perf_counter() - started
    return {
        "mean_score": sum(scores) / max(1, len(scores)),
        "max_score": max(scores) if scores else 0,
        "mean_frames": sum(lengths) / max(1, len(lengths)),
        "crashes": crashes,
        "episodes": episodes,
        "seconds": elapsed,
        **agent.stats(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-frames", type=int, default=5000)
    parser.add_argument("--threshold", type=float, default=0.999)
    parser.add_argument(
        "--mode",
        choices=("cascade", "head", "oracle", "heuristic"),
        default="cascade",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start-speed", type=float, default=BASE_SPEED)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--delay", type=float, default=0.03)
    args = parser.parse_args(argv)

    stats = play(
        pack=args.pack,
        episodes=1 if args.demo else args.episodes,
        max_frames=args.max_frames,
        threshold=args.threshold,
        mode=args.mode,
        seed=args.seed,
        start_speed=args.start_speed,
        horizon=args.horizon,
        demo=args.demo,
        delay=args.delay,
    )
    print(
        f"\n{BOLD}Итог ({args.mode}): средний счёт {stats['mean_score']:.0f}, "
        f"лучший {stats['max_score']}, средняя длина {stats['mean_frames']:.0f} "
        f"кадров, падений {stats['crashes']}/{stats['episodes']}, "
        f"эскалаций {stats['escalation_share']:.0%}{RESET}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
