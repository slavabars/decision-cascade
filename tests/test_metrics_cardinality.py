"""Ограниченность кэша голов и метрик: пользовательские данные не растят память."""
from __future__ import annotations

from types import SimpleNamespace

from api.server import metrics
from api.server.service import DecisionService
from src.sampler.questions import NoulSpec


def test_heads_cache_is_bounded_and_lru():
    service = DecisionService(dim=8, heads_cache_size=2)
    for index in range(5):
        service.get_heads(8, {f"q{index}": NoulSpec(instructions=f"x{index}")})

    assert len(service._heads_cache) == 2
    assert len(service._trained) == 2
    assert len(service._sources) <= 2
    assert service.info()["heads_cache"] == {"size": 2, "limit": 2}


def test_heads_cache_hit_refreshes_lru_order():
    service = DecisionService(dim=8, heads_cache_size=2)
    first = {"q0": NoulSpec(instructions="x0")}
    second = {"q1": NoulSpec(instructions="x1")}
    third = {"q2": NoulSpec(instructions="x2")}
    service.get_heads(8, first)
    service.get_heads(8, second)
    service.get_heads(8, first)
    service.get_heads(8, third)

    assert service._heads_key(8, first) in service._heads_cache
    assert service._heads_key(8, second) not in service._heads_cache
    assert len(service._heads_cache) == 2
    assert service.info()["heads_cache"]["size"] == 2


def test_http_method_labels_are_bounded():
    assert metrics._method_label("get") == "GET"
    assert metrics._method_label("FOOAB") == "OTHER"
    for index in range(1000):
        assert metrics._method_label(f"M{index}") == "OTHER"


def test_route_template_does_not_use_raw_404_path():
    request = SimpleNamespace(scope={}, url=SimpleNamespace(path="/random-path"))
    assert metrics.route_template(request) == "__unmatched__"


def test_known_question_labels_are_bounded():
    metrics.set_known_questions([f"q{index}" for index in range(1000)])
    assert len(metrics._known_questions) == metrics.MAX_QUESTION_LABELS
    assert metrics._question_label("q0") == "q0"
    assert metrics._question_label("unknown") == "__other__"

    metrics.set_known_questions(frozenset({"b", "a"}))
    assert metrics._question_label("a") == "a"
    assert metrics._question_label("b") == "b"
