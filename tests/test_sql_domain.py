"""SQL-маршрутизация: генератор, метки и сплиты нового домена."""
from __future__ import annotations

from eval.datasets.sql_dataset import (
    QUESTION_DATA,
    SQL_SPECS,
    generate_sql_examples,
    split_examples,
)


def test_sql_dataset_is_deterministic_and_labelled():
    first = generate_sql_examples(40, seed=11)
    assert first == generate_sql_examples(40, seed=11)
    for example in first:
        labels = example["labels"]
        assert labels["operation"] in QUESTION_DATA["operation"]["options"]
        assert labels["complexity"] in QUESTION_DATA["complexity"]["options"]
        assert labels["needs_review"] in (0, 1)
        assert 0 <= labels["risk"] <= 3
        assert example["state"].strip()


def test_delete_statements_require_review():
    examples = generate_sql_examples(400, seed=2)
    deletes = [item for item in examples if item["labels"]["operation"] == "delete"]
    assert deletes
    assert all(item["labels"]["needs_review"] == 1 for item in deletes)


def test_select_risk_matches_where_and_limit():
    examples = generate_sql_examples(500, seed=4)
    for item in examples:
        if item["labels"]["operation"] != "select":
            continue
        query = item["state"]
        safe = " WHERE " in query and " LIMIT " in query
        assert item["labels"]["risk"] == (0 if safe else 1)


def test_sql_splits_are_disjoint():
    examples = generate_sql_examples(200, seed=5)
    splits = split_examples(
        examples, val_fraction=0.2, test_fraction=0.2, seed=5
    )
    ids = {name: {item["id"] for item in items} for name, items in splits.items()}
    assert sum(len(items) for items in splits.values()) == len(examples)
    assert not (ids["train"] & ids["val"])
    assert not (ids["train"] & ids["test"])
    assert not (ids["val"] & ids["test"])


def test_sql_specs_cover_all_questions():
    assert set(SQL_SPECS) == {"operation", "complexity", "needs_review", "risk"}
    assert SQL_SPECS["risk"].levels == tuple(QUESTION_DATA["risk"]["levels"])
