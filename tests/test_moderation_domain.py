"""Модерация: генератор, метки и сплиты нового домена."""
from __future__ import annotations

from eval.datasets.moderation_dataset import (
    MODERATION_SPECS,
    QUESTION_DATA,
    generate_moderation_examples,
    split_examples,
)


def test_moderation_dataset_is_deterministic_and_labelled():
    first = generate_moderation_examples(60, seed=13)
    assert first == generate_moderation_examples(60, seed=13)
    for example in first:
        labels = example["labels"]
        assert labels["category"] in QUESTION_DATA["category"]["options"]
        assert labels["action"] in QUESTION_DATA["action"]["options"]
        assert labels["needs_review"] in (0, 1)
        assert 0 <= labels["severity"] <= 3
        assert example["state"].strip()


def test_nonsafe_categories_are_removed_or_escalated():
    examples = generate_moderation_examples(500, seed=6)
    for item in examples:
        labels = item["labels"]
        if labels["category"] == "safe":
            assert labels["action"] == "allow"
            assert labels["severity"] == 0
        elif labels["category"] == "spam":
            assert labels["action"] == "remove"
            assert labels["needs_review"] == 0
        elif labels["category"] == "harassment":
            assert labels["action"] == "escalate"
            assert labels["needs_review"] == 1
            assert labels["severity"] in (2, 3)
        else:
            assert labels["action"] == "remove"
            assert labels["needs_review"] == 1
            assert labels["severity"] == 2


def test_moderation_splits_are_disjoint():
    examples = generate_moderation_examples(200, seed=8)
    splits = split_examples(
        examples, val_fraction=0.2, test_fraction=0.2, seed=8
    )
    ids = {name: {item["id"] for item in items} for name, items in splits.items()}
    assert sum(len(items) for items in splits.values()) == len(examples)
    assert not (ids["train"] & ids["val"])
    assert not (ids["train"] & ids["test"])
    assert not (ids["val"] & ids["test"])


def test_moderation_specs_cover_all_questions():
    assert set(MODERATION_SPECS) == {
        "category",
        "action",
        "needs_review",
        "severity",
    }
    assert MODERATION_SPECS["category"].options == tuple(
        QUESTION_DATA["category"]["options"]
    )
