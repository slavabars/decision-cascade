"""Публичный leaderboard бенчмарка: манифест -> проверка -> Markdown.

Leaderboard не запускает участников сам: он принимает **артефакты прогонов**
(JSON от ``eval.competitors.run``) и манифест, в котором записано, кто это,
на каком наборе, каким энкодером/паком и какой командой получено. Это делает
таблицу воспроизводимой: хеш файла, набор и число примеров проверяются, а
числа берутся только из реального прогона.

    python -m eval.competitors.leaderboard --manifest docs/leaderboard.json \\
        --out docs/leaderboard.md
    python -m eval.competitors.leaderboard --manifest docs/leaderboard.json --check

``kind`` различает источник: ``local`` — наши головы, ``remote`` — реальный
внешний сервис, ``baseline`` — self-hosted модель-стенд (``eval.competitors.serve``),
``cascade`` — каскад, ``mock`` — детерминированный mock. Стенд и mock нельзя
выдавать за вендора: это базлайны для сравнения конвейера.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

KINDS = ("local", "remote", "baseline", "cascade", "mock")
REQUIRED_FIELDS = (
    "participant",
    "kind",
    "spec",
    "n",
    "run",
    "report",
    "sha256",
    "model",
    "created_at",
    "command",
)
KIND_LABELS = {
    "ru": {
        "local": "локальные головы",
        "remote": "внешний сервис",
        "baseline": "self-hosted базлайн",
        "cascade": "каскад",
        "mock": "mock",
    },
    "en": {
        "local": "local heads",
        "remote": "remote service",
        "baseline": "self-hosted baseline",
        "cascade": "cascade",
        "mock": "mock",
    },
}


class LeaderboardError(ValueError):
    """Манифест или артефакт не прошёл проверку."""


@dataclass(frozen=True)
class Submission:
    participant: str
    kind: str
    spec: str
    n: int
    run: str
    report: str
    sha256: str
    model: str
    created_at: str
    command: str
    notes: str = ""


@dataclass(frozen=True)
class Row:
    submission: Submission
    accuracy: float
    brier: float
    ece: float
    p50: float
    p95: float
    escalation_rate: float


def _string(raw: dict[str, Any], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise LeaderboardError(f"{key}: expected a non-empty string")
    return value.strip()


def _number(raw: dict[str, Any], key: str) -> float:
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LeaderboardError(f"{key}: expected a number")
    value = float(value)
    if not math.isfinite(value):
        raise LeaderboardError(f"{key}: expected a finite number")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_run(manifest: Path, run: str) -> Path:
    candidate = Path(run)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise LeaderboardError(f"run must stay inside the manifest directory: {run}")
    resolved = (manifest.parent / candidate).resolve()
    if not resolved.is_relative_to(manifest.parent.resolve()):
        raise LeaderboardError(f"run escapes the manifest directory: {run}")
    if not resolved.is_file():
        raise LeaderboardError(f"run file does not exist: {run}")
    return resolved


def _submission(raw: object, manifest: Path) -> Submission:
    if not isinstance(raw, dict):
        raise LeaderboardError("each submission must be an object")
    for field in REQUIRED_FIELDS:
        if field not in raw:
            raise LeaderboardError(f"submission is missing {field!r}")
    participant = _string(raw, "participant")
    kind = _string(raw, "kind")
    if kind not in KINDS:
        raise LeaderboardError(f"{participant}: unknown kind {kind!r}")
    spec = _string(raw, "spec")
    n_raw = raw.get("n")
    if isinstance(n_raw, bool) or not isinstance(n_raw, int) or n_raw <= 0:
        raise LeaderboardError(f"{participant}: n must be a positive integer")
    run = _string(raw, "run")
    report = _string(raw, "report")
    sha256 = _string(raw, "sha256").lower()
    if len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
        raise LeaderboardError(f"{participant}: sha256 must be 64 hex characters")
    model = _string(raw, "model")
    created_at = _string(raw, "created_at")
    try:
        date.fromisoformat(created_at)
    except ValueError as exc:
        raise LeaderboardError(
            f"{participant}: created_at must be YYYY-MM-DD"
        ) from exc
    command = _string(raw, "command")
    notes = raw.get("notes", "")
    if not isinstance(notes, str):
        raise LeaderboardError(f"{participant}: notes must be a string")
    path = _resolve_run(manifest, run)
    if _sha256(path) != sha256:
        raise LeaderboardError(f"{participant}: sha256 does not match {run}")
    return Submission(
        participant=participant,
        kind=kind,
        spec=spec,
        n=n_raw,
        run=run,
        report=report,
        sha256=sha256,
        model=model,
        created_at=created_at,
        command=command,
        notes=notes,
    )


def load_manifest(path: Path) -> list[Submission]:
    """Прочитать и проверить манифест; ошибка — ``LeaderboardError``."""
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise LeaderboardError(f"cannot read manifest {path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("v") != 1:
        raise LeaderboardError("manifest must be an object with v=1")
    raw_submissions = payload.get("submissions")
    if not isinstance(raw_submissions, list) or not raw_submissions:
        raise LeaderboardError("manifest must contain a non-empty submissions list")
    submissions = [_submission(raw, path) for raw in raw_submissions]
    seen: set[tuple[str, str]] = set()
    for submission in submissions:
        key = (submission.spec, submission.participant)
        if key in seen:
            raise LeaderboardError(
                f"duplicate participant {submission.participant!r} for {submission.spec}"
            )
        seen.add(key)
    return submissions


def _report(submission: Submission, manifest: Path) -> dict[str, Any]:
    path = _resolve_run(manifest, submission.run)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise LeaderboardError(f"cannot read run {submission.run}: {exc}") from exc
    if payload.get("specs") != submission.spec:
        raise LeaderboardError(
            f"{submission.participant}: run specs {payload.get('specs')!r} "
            f"!= manifest {submission.spec!r}"
        )
    if payload.get("n") != submission.n:
        raise LeaderboardError(
            f"{submission.participant}: run n {payload.get('n')!r} "
            f"!= manifest {submission.n}"
        )
    reports = payload.get("reports")
    if not isinstance(reports, list):
        raise LeaderboardError(f"{submission.run}: no reports list")
    for report in reports:
        if isinstance(report, dict) and report.get("name") == submission.report:
            return report
    raise LeaderboardError(
        f"{submission.run}: no report {submission.report!r}"
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _row(submission: Submission, report: dict[str, Any]) -> Row:
    accuracy = _number(report, "overall_accuracy")
    if not 0.0 <= accuracy <= 1.0:
        raise LeaderboardError(
            f"{submission.participant}: overall_accuracy must be in [0, 1]"
        )
    questions = report.get("questions") or {}
    if not isinstance(questions, dict):
        raise LeaderboardError(f"{submission.participant}: questions must be an object")
    brier = _mean(
        [
            float(item["brier"])
            for item in questions.values()
            if isinstance(item, dict) and isinstance(item.get("brier"), (int, float))
        ]
    )
    ece = _mean(
        [
            float(item["ece"])
            for item in questions.values()
            if isinstance(item, dict) and isinstance(item.get("ece"), (int, float))
        ]
    )
    latency = report.get("latency_ms")
    if not isinstance(latency, dict):
        raise LeaderboardError(f"{submission.participant}: latency_ms must be an object")
    p50 = _number(latency, "p50")
    p95 = _number(latency, "p95")
    escalation = _number(report, "escalation_rate")
    return Row(
        submission=submission,
        accuracy=accuracy,
        brier=brier,
        ece=ece,
        p50=p50,
        p95=p95,
        escalation_rate=escalation,
    )


def collect_rows(submissions: list[Submission], manifest: Path) -> list[Row]:
    return [_row(submission, _report(submission, manifest)) for submission in submissions]


def _table(rows: list[Row], *, lang: str) -> list[str]:
    labels = KIND_LABELS[lang]
    head = (
        "| # | Участник | Тип | Accuracy | Brier | ECE | p50, мс | p95, мс | Эскалации | Модель |"
        if lang == "ru"
        else "| # | Participant | Kind | Accuracy | Brier | ECE | p50, ms | p95, ms | Escalations | Model |"
    )
    lines = [head, "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for index, row in enumerate(rows, start=1):
        lines.append(
            f"| {index} | {row.submission.participant} | "
            f"{labels[row.submission.kind]} | {row.accuracy:.3f} | "
            f"{row.brier:.3f} | {row.ece:.3f} | {row.p50:.1f} | "
            f"{row.p95:.1f} | {row.escalation_rate * 100:.1f}% | "
            f"{row.submission.model} |"
        )
    return lines


def render(rows: list[Row], *, lang: str = "ru") -> str:
    if lang not in KIND_LABELS:
        raise LeaderboardError(f"unknown language {lang!r}")
    if lang == "ru":
        lines = [
            "# Leaderboard",
            "",
            "[English](en/leaderboard.md)",
            "",
            (
                "Таблица собрана из реальных прогонов `eval.competitors.run`; "
                "каждая строка проверена по манифесту (`docs/leaderboard.json`): "
                "набор, число примеров и sha256 файла. `Brier`/`ECE` — среднее по "
                "вопросам набора."
            ),
            "",
            (
                "`remote` — настоящий внешний сервис; `baseline` — self-hosted "
                "модель-стенд (`eval.competitors.serve`), а не вендор; `mock` — "
                "детерминированный стенд конвейера. Числа стендов нельзя "
                "приписывать Clef/Laya/Perplexity."
            ),
            "",
        ]
    else:
        lines = [
            "# Leaderboard",
            "",
            "[Русский](../leaderboard.md)",
            "",
            (
                "The table is built from real `eval.competitors.run` artifacts; "
                "every row is checked against the manifest "
                "(`docs/leaderboard.json`): dataset, example count and file "
                "sha256. `Brier`/`ECE` are averaged over the dataset questions."
            ),
            "",
            (
                "`remote` is a real external service; `baseline` is a self-hosted "
                "stand-in (`eval.competitors.serve`), not the vendor; `mock` is a "
                "deterministic pipeline stand-in. Do not attribute stand-in numbers "
                "to Clef/Laya/Perplexity."
            ),
            "",
        ]
    specs = sorted({row.submission.spec for row in rows})
    for spec in specs:
        subset = [row for row in rows if row.submission.spec == spec]
        subset.sort(key=lambda row: (-row.accuracy, row.p50, row.submission.participant))
        n = subset[0].submission.n
        lines.append(f"## {spec} (n={n})")
        lines.append("")
        lines.extend(_table(subset, lang=lang))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _as_json(rows: list[Row]) -> str:
    payload = {
        "v": 1,
        "rows": [
            {
                "participant": row.submission.participant,
                "kind": row.submission.kind,
                "spec": row.submission.spec,
                "n": row.submission.n,
                "model": row.submission.model,
                "accuracy": row.accuracy,
                "brier": row.brier,
                "ece": row.ece,
                "p50_ms": row.p50,
                "p95_ms": row.p95,
                "escalation_rate": row.escalation_rate,
            }
            for row in rows
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Public competitor leaderboard")
    parser.add_argument(
        "--manifest", type=Path, default=Path("docs/leaderboard.json")
    )
    parser.add_argument("--out", type=Path, default=Path("docs/leaderboard.md"))
    parser.add_argument("--lang", choices=sorted(KIND_LABELS), default="ru")
    parser.add_argument(
        "--check",
        action="store_true",
        help="проверить манифест и сверить --out с перегенерацией",
    )
    parser.add_argument("--json", action="store_true", help="вывести строки в JSON")
    args = parser.parse_args(argv)

    try:
        submissions = load_manifest(args.manifest)
        rows = collect_rows(submissions, args.manifest)
    except LeaderboardError as exc:
        print(f"leaderboard: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(_as_json(rows), end="")
        return 0

    rendered = render(rows, lang=args.lang)
    if args.check:
        try:
            current = args.out.read_text(encoding="utf-8")
        except OSError as exc:
            print(f"leaderboard: cannot read {args.out}: {exc}", file=sys.stderr)
            return 1
        if current != rendered:
            print(
                f"leaderboard: {args.out} is stale; rerun with --out {args.out}",
                file=sys.stderr,
            )
            return 1
        print(f"leaderboard: {len(rows)} rows OK")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8")
    print(f"leaderboard: {len(rows)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
