"""TypeScript SDK: Node-тесты и наличие типов (Node опционален)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "sdk" / "typescript"


def test_typescript_sdk_has_entrypoints_and_types():
    assert (SDK / "index.js").is_file()
    assert (SDK / "index.d.ts").is_file()
    assert (SDK / "package.json").is_file()
    package = (SDK / "package.json").read_text(encoding="utf-8")
    assert '"types": "index.d.ts"' in package


def test_typescript_sdk_node_tests():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    result = subprocess.run(
        [node, "--test", "test/client.test.mjs"],
        cwd=SDK,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
