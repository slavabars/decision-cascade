"""Игрок в настоящий Chrome Dinosaur Game через Playwright.

По умолчанию запускается извлечённая из Chromium игра (``game/``) — это тот же
код, что и ``chrome://dino``, но он работает в headless. Флаг ``--chrome-dino``
пробует открыть сам ``chrome://dino``, а ``--cdp`` подключается к уже
запущенному Chrome с ``--remote-debugging-port``.

Состояние читается из объекта ``Runner`` (позиции кактусов/птиц, скорость,
высота динозавра), действие отправляется клавишами Space / ArrowDown.
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Self

from examples.games.dino.agent import DEFAULT_PACK, CascadeAgent
from examples.games.dino.features import observation_from_payload
from examples.games.dino.sim import Sim

GAME_DIR = Path(__file__).resolve().parent / "game"

HOOK_JS = r"""
(() => {
  if (window.__dinoHookInstalled) return;
  window.__dinoHookInstalled = true;
  window.addEventListener('DOMContentLoaded', () => {
    const Runner = window.Runner;
    if (!Runner) { window.__dinoHookError = 'Runner not found'; return; }
    const wrap = (name) => {
      const original = Runner.prototype[name];
      if (!original || original.__dinoWrapped) return;
      const wrapped = function (...args) {
        window.__runner = this;
        return original.apply(this, args);
      };
      wrapped.__dinoWrapped = true;
      Runner.prototype[name] = wrapped;
    };
    ['update', 'startGame', 'gameOver', 'init', 'onKeyDown'].forEach(wrap);
  });
})();
"""

CLOCK_JS = r"""
(() => {
  const step = 1000 / 60;
  const started = Date.now();
  let frame = 0;
  window.requestAnimationFrame = (cb) => {
    const target = started + (frame + 1) * step;
    const delay = Math.max(0, target - Date.now());
    return setTimeout(() => {
      frame += 1;
      cb(frame * step);
    }, delay);
  };
  window.cancelAnimationFrame = (id) => clearTimeout(id);
  try {
    Object.defineProperty(performance, 'now', {
      value: () => frame * step,
      configurable: true
    });
  } catch (e) {
    window.__clockError = String(e);
  }
})();
"""

READ_JS = r"""
(() => {
  const r = window.__runner;
  if (!r) return { ready: false, error: window.__dinoHookError || null };
  const t = r.tRex || {};
  const obstacles = ((r.horizon || {}).obstacles || []).map((o) => ({
    x: o.xPos,
    y: o.yPos,
    w: o.width,
    h: o.typeConfig.height,
    type: o.typeConfig.type,
    speed_offset: o.speedOffset || 0
  }));
  return {
    ready: true,
    crashed: !!r.crashed,
    playing: !!r.playing,
    intro: !!r.playingIntro,
    speed: r.currentSpeed || 0,
    distance: r.distanceRan || 0,
    trex: {
      x: t.xPos,
      y: t.yPos,
      ground: t.groundYPos,
      jumping: !!t.jumping,
      ducking: !!t.ducking,
      vy: t.jumpVelocity || 0,
      status: t.status
    },
    obstacles
  };
})()
"""


def _event(key_code: int, key_type: str) -> str:
    key = " " if key_code == 32 else ("ArrowDown" if key_code == 40 else "Enter")
    return (
        "document.dispatchEvent(new KeyboardEvent("
        f"'{key_type}', {{keyCode: {key_code}, which: {key_code}, key: '{key}', "
        f"code: '{key}', bubbles: true, cancelable: true}}))"
    )


def _serve_game() -> tuple[ThreadingHTTPServer, str]:
    handler = partial(SimpleHTTPRequestHandler, directory=str(GAME_DIR))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}/index.html"


class BrowserRunner:
    def __init__(
        self,
        *,
        pack: Path = DEFAULT_PACK,
        threshold: float = 0.999,
        mode: str = "cascade",
        headed: bool = False,
        slow_mo: int = 0,
        chrome_dino: bool = False,
        cdp: str | None = None,
        video_dir: Path | None = None,
    ) -> None:
        self.agent = CascadeAgent(pack, threshold=threshold, mode=mode)
        self.headed = headed
        self.slow_mo = slow_mo
        self.chrome_dino = chrome_dino
        self.cdp = cdp
        self.video_dir = video_dir
        self.page = None
        self.browser = None
        self.context = None
        self.ducking = False
        self.jump_held = False
        self.server = None
        self.frames = 0
        self.restarts = 0
        self.best_score = 0
        self.current_score = 0

    def __enter__(self) -> Self:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise SystemExit(
                "нужен Playwright: .venv/bin/pip install 'decision-cascade[dino]' "
                "и при отсутствии Chrome выполните playwright install chromium"
            ) from exc
        self._playwright = sync_playwright().start()
        if self.cdp:
            self.browser = self._playwright.chromium.connect_over_cdp(self.cdp)
            contexts = self.browser.contexts
            self.context = contexts[0] if contexts else self.browser.new_context()
            pages = self.context.pages
            self.page = pages[0] if pages else self.context.new_page()
            self.page.add_init_script(HOOK_JS)
            self._navigate(self._target_url())
        else:
            launch_args = [
                "--no-sandbox",
                "--disable-gpu",
                "--mute-audio",
                "--allow-file-access-from-files",
            ]
            try:
                self.browser = self._playwright.chromium.launch(
                    channel="chrome",
                    headless=not self.headed,
                    slow_mo=self.slow_mo,
                    args=launch_args,
                )
            except Exception:  # noqa: BLE001 — нет системного Chrome, берём Chromium
                self.browser = self._playwright.chromium.launch(
                    headless=not self.headed,
                    slow_mo=self.slow_mo,
                    args=launch_args,
                )
            context_args = {"viewport": {"width": 900, "height": 320}}
            if self.video_dir is not None:
                self.video_dir.mkdir(parents=True, exist_ok=True)
                context_args["record_video_dir"] = str(self.video_dir)
                context_args["record_video_size"] = {"width": 900, "height": 320}
            self.context = self.browser.new_context(**context_args)
            self.page = self.context.new_page()
            self.page.add_init_script(CLOCK_JS)
            self.page.add_init_script(HOOK_JS)
            self._navigate(self._target_url())
        self._wait_ready()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if self.browser is not None:
                self.browser.close()
        finally:
            if self.server is not None:
                self.server.shutdown()
                self.server.server_close()
            self._playwright.stop()

    def _target_url(self) -> str:
        if self.chrome_dino:
            return "chrome://dino"
        if self.cdp:
            return "chrome://dino"
        self.server, url = _serve_game()
        return url

    def _navigate(self, url: str) -> None:
        try:
            self.page.goto(url, wait_until="load", timeout=20_000)
        except Exception as exc:
            if url.startswith("chrome://"):
                raise SystemExit(
                    "Не удалось автоматически открыть chrome://dino "
                    f"({exc}).\nЗапустите без --chrome-dino, чтобы играть в "
                    "извлечённую из Chromium копию, или откройте chrome://dino "
                    "вручную и подключитесь через --cdp http://127.0.0.1:9222."
                )
            raise

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            payload = self.page.evaluate(READ_JS)
            if payload.get("ready"):
                return
            time.sleep(0.05)
        raise SystemExit("Игра не инициализировалась: window.__runner не появился")

    def _key(self, code: int, key_type: str) -> None:
        self.page.evaluate(_event(code, key_type))

    def _start(self) -> None:
        self._key(32, "keydown")
        self._key(32, "keyup")

    def _restart(self) -> None:
        self._key(13, "keydown")
        self._key(13, "keyup")
        self.ducking = False
        self.jump_held = False
        self.restarts += 1

    def _apply(self, action: str, jumping: bool) -> None:
        if not jumping and self.jump_held:
            self._key(32, "keyup")
            self.jump_held = False
        if action == "jump" and not jumping:
            if self.ducking:
                self._key(40, "keyup")
                self.ducking = False
            self._key(32, "keydown")
            self.jump_held = True
        elif action == "duck":
            if not self.ducking:
                self._key(40, "keydown")
                self.ducking = True
        elif self.ducking:
            self._key(40, "keyup")
            self.ducking = False

    def run(
        self,
        *,
        duration: float | None = None,
        max_frames: int | None = None,
        start_speed: float | None = None,
    ) -> dict:
        self._start()
        if start_speed is not None:
            time.sleep(0.2)
            self.page.evaluate(f"window.__runner.currentSpeed = {float(start_speed)}")
        started = time.monotonic()
        last_action = "run"
        while True:
            if duration is not None and time.monotonic() - started >= duration:
                break
            if max_frames is not None and self.frames >= max_frames:
                break
            payload = self.page.evaluate(READ_JS)
            if not payload.get("ready"):
                time.sleep(0.02)
                continue
            self.current_score = round(payload.get("distance", 0) * 0.025)
            self.best_score = max(self.best_score, self.current_score)
            if payload.get("crashed"):
                self.best_score = max(self.best_score, self.current_score)
                time.sleep(0.8)
                self._restart()
                time.sleep(0.1)
                self._start()
                if start_speed is not None:
                    time.sleep(0.2)
                    self.page.evaluate(
                        f"window.__runner.currentSpeed = {float(start_speed)}"
                    )
                continue
            if not payload.get("playing") or payload.get("intro"):
                self._start()
                time.sleep(0.05)
                continue

            obs = observation_from_payload(payload)
            sim = Sim.from_payload(payload)
            action, _info = self.agent.decide(obs, sim)
            self._apply(action, bool(payload["trex"].get("jumping")))
            last_action = action
            self.frames += 1
            time.sleep(1 / 120)

        self.best_score = max(self.best_score, self.current_score)
        return {
            "best_score": self.best_score,
            "last_score": self.current_score,
            "frames": self.frames,
            "restarts": self.restarts,
            "last_action": last_action,
            **self.agent.stats(),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--threshold", type=float, default=0.999)
    parser.add_argument(
        "--mode", choices=("cascade", "head", "oracle", "heuristic"), default="cascade"
    )
    parser.add_argument(
        "--duration", type=float, default=0.0, help="секунд в игре; 0 — до Ctrl+C"
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--start-speed", type=float, default=None, help="стартовая скорость (для теста)"
    )
    parser.add_argument("--headed", action="store_true")
    parser.add_argument("--slow-mo", type=int, default=0)
    parser.add_argument(
        "--chrome-dino",
        action="store_true",
        help="открыть chrome://dino вместо локальной копии",
    )
    parser.add_argument(
        "--cdp",
        default=None,
        help="подключиться к запущенному Chrome, например http://127.0.0.1:9222",
    )
    args = parser.parse_args(argv)

    with BrowserRunner(
        pack=args.pack,
        threshold=args.threshold,
        mode=args.mode,
        headed=args.headed,
        slow_mo=args.slow_mo,
        chrome_dino=args.chrome_dino,
        cdp=args.cdp,
    ) as runner:
        try:
            duration = None if args.duration <= 0 else args.duration
            stats = runner.run(
                duration=duration,
                max_frames=args.max_frames,
                start_speed=args.start_speed,
            )
        except KeyboardInterrupt:
            stats = {
                "best_score": runner.best_score,
                "last_score": runner.current_score,
                "frames": runner.frames,
                "restarts": runner.restarts,
                **runner.agent.stats(),
            }
    print(
        f"лучший счёт {stats['best_score']} · последний {stats['last_score']} · "
        f"кадров {stats['frames']} · рестартов {stats['restarts']} · "
        f"эскалаций {stats['escalation_share']:.0%} · решений {stats['decisions']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
