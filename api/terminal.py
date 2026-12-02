"""Безопасный вывод в терминал: без C0/C1 и escape-последовательностей.

Имена паков, путей и полей ``metadata.json`` приходят из кэша/архива и могут
содержать ANSI/OSC. В человекочитаемом выводе их нужно заменять до печати, а в
JSON — экранировать C1/DEL: иначе чужой пак управляет терминалом оператора.
"""
from __future__ import annotations

import json
import re
from typing import Any

#: Управляющие символы C0/C1, включая ESC (0x1b) и CSI (0x9b).
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")
#: То же, но перевод строки сохраняется: для многострочных отчётов.
_CONTROL_CHARS_MULTILINE = re.compile(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]")


def terminal_safe(value: Any) -> str:
    """Строка для терминала: управляющие символы заменяются на ``?``."""
    return _CONTROL_CHARS.sub("?", str(value))


def terminal_safe_multiline(value: Any) -> str:
    """Как ``terminal_safe``, но сохраняет переводы строк отчёта."""
    return _CONTROL_CHARS_MULTILINE.sub("?", str(value))


def json_dumps(value: Any) -> str:
    """JSON для терминала: C1/DEL экранируются, кириллица остаётся читаемой.

    ``json.dumps(ensure_ascii=False)`` экранирует C0, но пропускает C1/DEL
    (``U+009B``, ``U+007F``). Заменяем их на ``\\uXXXX`` — это валидный JSON,
    и после ``json.loads`` значение остаётся исходным.
    """
    text = json.dumps(value, ensure_ascii=False)
    return _CONTROL_CHARS.sub(lambda match: f"\\u{ord(match.group()):04x}", text)


__all__ = ["json_dumps", "terminal_safe", "terminal_safe_multiline"]
