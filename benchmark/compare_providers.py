#!/usr/bin/env python3
"""
Сравнение провайдеров (по умолчанию Ollama vs Codex) на одном и том же
наборе заметок — для раздела статьи про честный эксперимент, а не
"мне одна модель показалась умнее".

Гоняет ровно тот же код, что и сам бот (summarize_and_tag/analyze_image_and_tag
из llm.py) — не переизобретает промпты отдельно, значит результат реально
отражает то, что получил бы пользователь бота.

ВАЖНО: использует свою, отдельную базу (через DB_PATH), не боевую — чтобы
переключение провайдера туда-сюда во время прогона не задело реальные
сообщения, если бот в этот момент тоже работает.

Использование:
    python benchmark/compare_providers.py --input-dir ./benchmark-data --output results.csv

Ожидает в --input-dir:
    - файлы .txt — текстовые заметки, один файл = одна заметка
    - файлы .jpg/.png/.jpeg — картинки; если рядом лежит файл с тем же
      именем и расширением .txt — он используется как подпись к картинке
"""
import argparse
import csv
import os
import sys
import tempfile
import time
from pathlib import Path

# Отдельная, временная база — не трогаем боевую (см. docstring выше)
os.environ.setdefault("DB_PATH", tempfile.mktemp(suffix=".db"))

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import init_db  # noqa: E402
from llm import analyze_image_and_tag, set_active_provider, summarize_and_tag  # noqa: E402

DEFAULT_PROVIDERS = ["ollama", "codex"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _run_text_item(text: str, provider: str) -> dict:
    set_active_provider(provider)
    start = time.monotonic()
    try:
        result = summarize_and_tag(text)
        elapsed = time.monotonic() - start
        return {
            "summary": result["summary"],
            "tags": ", ".join(result["tags"]),
            "seconds": round(elapsed, 2),
            "error": "",
        }
    except Exception as e:
        elapsed = time.monotonic() - start
        return {"summary": "", "tags": "", "seconds": round(elapsed, 2), "error": str(e)[:300]}


def _run_image_item(image_bytes: bytes, caption: str, provider: str) -> dict:
    set_active_provider(provider)
    start = time.monotonic()
    try:
        result = analyze_image_and_tag(image_bytes, caption)
        elapsed = time.monotonic() - start
        return {
            "summary": result["summary"],
            "tags": ", ".join(result["tags"]),
            "seconds": round(elapsed, 2),
            "error": "",
        }
    except Exception as e:
        elapsed = time.monotonic() - start
        return {"summary": "", "tags": "", "seconds": round(elapsed, 2), "error": str(e)[:300]}


def _collect_items(input_dir: Path) -> list[dict]:
    """Собираем список заметок из папки — текстовые файлы и картинки
    (с опциональной подписью из одноимённого .txt рядом)."""
    items = []
    used_as_caption = set()

    for path in sorted(input_dir.iterdir()):
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            caption_path = path.with_suffix(".txt")
            caption = ""
            if caption_path.exists():
                caption = caption_path.read_text(encoding="utf-8").strip()
                used_as_caption.add(caption_path)
            items.append({"id": path.name, "kind": "image", "path": path, "caption": caption})

    for path in sorted(input_dir.iterdir()):
        if path.suffix.lower() == ".txt" and path not in used_as_caption:
            items.append({"id": path.name, "kind": "text", "path": path})

    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", required=True, type=Path, help="Папка с тестовыми заметками")
    parser.add_argument("--output", default="benchmark-results.csv", type=Path, help="Куда сохранить CSV")
    parser.add_argument(
        "--providers",
        nargs="+",
        default=DEFAULT_PROVIDERS,
        help=f"Какие провайдеры сравнивать (по умолчанию: {' '.join(DEFAULT_PROVIDERS)})",
    )
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        print(f"Папка не найдена: {args.input_dir}", file=sys.stderr)
        sys.exit(1)

    init_db()
    items = _collect_items(args.input_dir)
    if not items:
        print(f"В {args.input_dir} не нашлось ни .txt, ни картинок", file=sys.stderr)
        sys.exit(1)

    print(f"Найдено заметок: {len(items)} (провайдеры: {', '.join(args.providers)})")

    rows = []
    for i, item in enumerate(items, start=1):
        for provider in args.providers:
            print(f"[{i}/{len(items)}] {item['id']} × {provider}...", end=" ", flush=True)

            if item["kind"] == "text":
                text = item["path"].read_text(encoding="utf-8")
                result = _run_text_item(text, provider)
            else:
                image_bytes = item["path"].read_bytes()
                result = _run_image_item(image_bytes, item.get("caption", ""), provider)

            print(f"{result['seconds']}с" + (" — ОШИБКА" if result["error"] else ""))

            rows.append(
                {
                    "id": item["id"],
                    "kind": item["kind"],
                    "provider": provider,
                    "summary": result["summary"],
                    "tags": result["tags"],
                    "seconds": result["seconds"],
                    "error": result["error"],
                    # Пусто по умолчанию — заполняется руками после просмотра
                    # результатов, ручная оценка 0/1/2 не автоматизируется
                    "manual_score_0_1_2": "",
                }
            )

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nГотово: {args.output}")
    print("Столбец manual_score_0_1_2 — заполнить руками после просмотра "
          "результатов (0 — бесполезно/неверно, 1 — частично полезно, "
          "2 — хороший результат без существенных ошибок).")


if __name__ == "__main__":
    main()
