"""Обучение головы динозавра штатными средствами decision-cascade.

Используются те же ``train_benchmark`` и подбор температуры, что у остальных
наборов проекта. Температура меняет только уверенность, не argmax, и
применяется лишь если NLL на отложенном val улучшился.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from api.server.service import HashStateEncoder
from eval.benchmark.core import encode_examples, train_benchmark
from eval.datasets.text_dataset import split_examples
from src.sampler.questions import build_prompt, questions_signature
from training.recipe.calibrate_temperature import fit_temperature

from examples.games.dino.features import ACTIONS
from examples.games.dino.specs import DINO_QUESTIONS, DINO_SPECS


def _logits(heads, encoder, examples):
    prompts = [build_prompt(ex["state"], DINO_SPECS["action"]) for ex in examples]
    with torch.no_grad():
        return heads.heads["action"].logits(encoder.encode(prompts))


def _report(heads, encoder, examples) -> dict:
    mapping = {action: i for i, action in enumerate(ACTIONS)}
    targets = torch.tensor([mapping[ex["labels"]["action"]] for ex in examples])
    logits = _logits(heads, encoder, examples)
    probs = torch.softmax(logits, dim=-1)
    predicted = probs.argmax(dim=-1)
    accuracy = float((predicted == targets).float().mean())
    nll = float(torch.nn.functional.cross_entropy(logits, targets))
    confusion = {a: {b: 0 for b in ACTIONS} for a in ACTIONS}
    for pred, target in zip(predicted.tolist(), targets.tolist()):
        confusion[ACTIONS[target]][ACTIONS[pred]] += 1
    return {
        "accuracy": accuracy,
        "nll": nll,
        "confusion": confusion,
        "n": len(examples),
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/dino/dino.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/packs/dino"))
    parser.add_argument("--dim", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    examples = [
        json.loads(line)
        for line in args.data.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    splits = split_examples(examples, val_fraction=0.15, test_fraction=0.15, seed=args.seed)
    encoder = HashStateEncoder(args.dim)
    heads, _ = train_benchmark(
        DINO_SPECS,
        splits["train"],
        encoder,
        train_steps=args.steps,
        lr=args.lr,
        seed=args.seed,
    )

    before = _report(heads, encoder, splits["val"])
    targets = torch.tensor(
        [{a: i for i, a in enumerate(ACTIONS)}[ex["labels"]["action"]] for ex in splits["val"]]
    )
    temperature = fit_temperature(_logits(heads, encoder, splits["val"]), targets, noul=False)
    heads.set_temperatures({"action": temperature})
    after = _report(heads, encoder, splits["val"])
    if after["nll"] > before["nll"]:
        temperature = 1.0
        heads.set_temperatures({"action": temperature})
        after = before

    metrics = {}
    for name in ("val", "test"):
        report = _report(heads, encoder, splits[name])
        report["temperature"] = temperature
        metrics[name] = report

    args.out.mkdir(parents=True, exist_ok=True)
    heads.save_checkpoint(args.out / "heads.pt")
    signature = questions_signature(DINO_SPECS)
    heads.save_checkpoint(args.out / f"{signature}.pt")
    metadata = {
        "schema_version": "1",
        "encoder": "hash",
        "feature_dim": args.dim,
        "specs": "dino",
        "dataset_name": "dino",
        "questions": DINO_QUESTIONS,
        "actions": list(ACTIONS),
        "questions_signature": signature,
        "splits": {name: len(part) for name, part in splits.items()},
        "temperature": {"action": temperature},
        "metrics": metrics,
        "train_steps": args.steps,
        "seed": args.seed,
    }
    (args.out / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"temp={temperature:.2f} | val nll {before['nll']:.4f} -> {after['nll']:.4f}"
    )
    for name in ("val", "test"):
        item = metrics[name]
        print(f"  {name:<4} acc={item['accuracy']:.3f} nll={item['nll']:.4f} (n={item['n']})")
        for actual in ACTIONS:
            print(f"    {actual:>5}: {item['confusion'][actual]}")
    print(f"пак -> {args.out}")
    return metadata


if __name__ == "__main__":
    main()
