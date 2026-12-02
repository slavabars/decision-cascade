"""ONNX-экспорт linear-голов (пропускается без optional onnx)."""
from __future__ import annotations

import json

import pytest

from src.decision_head.heads import DecisionHeads
from src.sampler.questions import ChoiceSpec, NoulSpec
from training.recipe.export_onnx import export_pack, safe_name


def test_safe_name_blocks_paths():
    assert safe_name("refund") == "refund"
    assert "/" not in safe_name("../../secret")
    assert safe_name("") == "question"


def test_export_pack(tmp_path):
    pytest.importorskip("onnx")
    specs = {
        "urgent": NoulSpec("Срочно?"),
        "team": ChoiceSpec("Куда?", ("billing", "tech")),
    }
    pack = tmp_path / "pack"
    heads = DecisionHeads(16, specs, seed=0)
    heads.set_temperatures({"urgent": 2.0, "team": 1.5})
    heads.save_checkpoint(pack / "heads.pt")
    (pack / "metadata.json").write_text(
        json.dumps({"feature_dim": 16}, ensure_ascii=False), encoding="utf-8"
    )

    report = export_pack(pack, tmp_path / "onnx")

    assert report["dim"] == 16
    assert report["temperature"] == {"urgent": 2.0, "team": 1.5}
    assert set(report["questions"]) == {"urgent", "team"}
    assert set(report["files"]) == {"urgent", "team"}
    for name in report["files"].values():
        assert (tmp_path / "onnx" / name).is_file()
    assert (tmp_path / "onnx" / "manifest.json").is_file()


def test_export_rejects_option_scoring_without_onnx(tmp_path):
    from src.decision_head.heads import DecisionHeads, build_option_embeddings
    from src.sampler.questions import ChoiceSpec

    spec = ChoiceSpec("?", ("a", "b"))
    heads = DecisionHeads(
        8,
        {"q": spec},
        seed=0,
        choice_head="option_scoring",
        option_embeddings=build_option_embeddings(
            {"q": spec}, lambda texts: __import__("torch").zeros(len(texts), 8)
        ),
    )
    pack = tmp_path / "option"
    heads.save_checkpoint(pack / "heads.pt")

    with pytest.raises(ValueError, match="option-scoring"):
        export_pack(pack, tmp_path / "out")


def test_safe_name_collision_is_rejected(tmp_path):
    from src.decision_head.heads import DecisionHeads
    from src.sampler.questions import NoulSpec

    specs = {"a/b": NoulSpec("?"), "a_b": NoulSpec("?")}
    pack = tmp_path / "pack"
    DecisionHeads(8, specs, seed=0).save_checkpoint(pack / "heads.pt")
    (pack / "metadata.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="collision"):
        export_pack(pack, tmp_path / "out")


def test_exported_logits_match_scaled_logits(tmp_path):
    import torch
    from onnx.reference import ReferenceEvaluator

    pytest.importorskip("onnx")
    specs = {"urgent": NoulSpec("Срочно?")}
    pack = tmp_path / "pack"
    heads = DecisionHeads(8, specs, seed=0)
    heads.set_temperatures({"urgent": 2.0})
    heads.save_checkpoint(pack / "heads.pt")
    report = export_pack(pack, tmp_path / "out")

    session = ReferenceEvaluator(
        str(tmp_path / "out" / report["files"]["urgent"])
    )
    features = torch.randn(3, 8)
    (expected,) = session.run(None, {"features": features.numpy()})
    actual = heads.heads["urgent"].scaled_logits(features).detach().numpy()
    assert torch.allclose(torch.from_numpy(expected), torch.from_numpy(actual), atol=1e-5)
