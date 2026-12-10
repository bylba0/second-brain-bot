"""Тесты для benchmark/compare_providers.py — сборка списка заметок из
папки и обработка ошибок при вызове провайдера.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "benchmark" / "compare_providers.py"
_spec = importlib.util.spec_from_file_location("compare_providers", _SCRIPT_PATH)
compare_providers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare_providers)


def test_collect_items_pairs_image_with_same_name_caption(tmp_path):
    (tmp_path / "pic1.jpg").write_bytes(b"fake-jpeg")
    (tmp_path / "pic1.txt").write_text("подпись к картинке", encoding="utf-8")
    (tmp_path / "note1.txt").write_text("обычная текстовая заметка", encoding="utf-8")

    items = compare_providers._collect_items(tmp_path)

    by_id = {item["id"]: item for item in items}
    assert by_id["pic1.jpg"]["kind"] == "image"
    assert by_id["pic1.jpg"]["caption"] == "подпись к картинке"
    assert by_id["note1.txt"]["kind"] == "text"
    # pic1.txt использован как подпись — не должен попасть отдельной текстовой заметкой
    assert "pic1.txt" not in by_id


def test_collect_items_image_without_caption_file(tmp_path):
    (tmp_path / "pic2.png").write_bytes(b"fake-png")
    items = compare_providers._collect_items(tmp_path)
    assert len(items) == 1
    assert items[0]["caption"] == ""


def test_run_text_item_success(monkeypatch):
    monkeypatch.setattr(compare_providers, "set_active_provider", lambda p: None)
    monkeypatch.setattr(
        compare_providers, "summarize_and_tag", lambda text: {"summary": "s", "tags": ["a", "b"]}
    )
    result = compare_providers._run_text_item("текст", "ollama")
    assert result["summary"] == "s"
    assert result["tags"] == "a, b"
    assert result["error"] == ""
    assert result["seconds"] >= 0


def test_run_text_item_records_error_without_raising(monkeypatch):
    """Сбой одного провайдера не должен ронять весь прогон — ошибка
    фиксируется в результате, а не пробрасывается наружу."""
    monkeypatch.setattr(compare_providers, "set_active_provider", lambda p: None)

    def boom(text):
        raise RuntimeError("codex не залогинен")

    monkeypatch.setattr(compare_providers, "summarize_and_tag", boom)
    result = compare_providers._run_text_item("текст", "codex")
    assert result["summary"] == ""
    assert "не залогинен" in result["error"]


def test_run_image_item_success(monkeypatch):
    monkeypatch.setattr(compare_providers, "set_active_provider", lambda p: None)
    monkeypatch.setattr(
        compare_providers, "analyze_image_and_tag", lambda img, cap: {"summary": "s", "tags": ["t"]}
    )
    result = compare_providers._run_image_item(b"fake-image", "подпись", "ollama")
    assert result["summary"] == "s"
    assert result["error"] == ""
