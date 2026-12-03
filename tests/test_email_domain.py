"""Email-триаж: генератор, метки и сплиты нового домена."""
from __future__ import annotations

from eval.datasets.email_dataset import (
    EMAIL_SPECS,
    QUESTION_DATA,
    generate_email_examples,
    split_examples,
)


def test_email_dataset_is_deterministic_and_labelled():
    first = generate_email_examples(50, seed=7)
    second = generate_email_examples(50, seed=7)
    assert first == second
    assert len(first) == 50
    for example in first:
        assert example["state"]
        labels = example["labels"]
        assert labels["priority"] in QUESTION_DATA["priority"]["options"]
        assert labels["category"] in QUESTION_DATA["category"]["options"]
        assert labels["needs_reply"] in (0, 1)
        assert 0 <= labels["sentiment"] <= 3


def test_spam_never_waits_for_a_reply():
    examples = generate_email_examples(500, seed=1)
    spam = [item for item in examples if item["labels"]["category"] == "spam"]
    assert spam
    assert all(item["labels"]["needs_reply"] == 0 for item in spam)


def test_email_splits_are_disjoint():
    examples = generate_email_examples(200, seed=3)
    splits = split_examples(
        examples, val_fraction=0.2, test_fraction=0.2, seed=3
    )
    ids = {name: {item["id"] for item in items} for name, items in splits.items()}
    assert sum(len(items) for items in splits.values()) == len(examples)
    assert not (ids["train"] & ids["val"])
    assert not (ids["train"] & ids["test"])
    assert not (ids["val"] & ids["test"])


def test_email_specs_cover_all_labels():
    assert set(EMAIL_SPECS) == {
        "priority",
        "category",
        "needs_reply",
        "sentiment",
    }
    assert EMAIL_SPECS["priority"].options == tuple(
        QUESTION_DATA["priority"]["options"]
    )
