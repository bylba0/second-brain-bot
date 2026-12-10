"""
Разбор входящего текста через LLM: саммари + теги.
Провайдер можно переключать на лету командой /provider в Telegram (см. bot.py) —
выбор хранится в базе (db.py), а не только в .env, так что переживает
и рестарт бота. Модель отвечает строго JSON, чтобы парсинг был предсказуемым.

Поддерживается: gemini, openai, anthropic (облачные, нужен ключ) и ollama
(свой локальный сервер, без ключа — см. config.OLLAMA_HOST).

Хочешь добавить ещё провайдера (например, напрямую через llama.cpp,
без Ollama) — допиши функцию _call_<name>(prompt, provider) и добавь
её в словарь _PROVIDERS внизу файла, плюс ключ/модель в config.py
(PROVIDER_KEYS / PROVIDER_MODELS). Больше ничего менять не надо.
"""
import base64
import json

from config import (
    CODEX_HTTPS_PROXY,
    CODEX_TIMEOUT,
    DEFAULT_PROVIDER,
    OLLAMA_HOST,
    OLLAMA_NUM_CTX,
    OLLAMA_VISION_MODEL,
    PROVIDER_KEYS,
    PROVIDER_MODELS,
)
from db import get_setting, set_setting

_SETTING_KEY = "llm_provider"

_PROMPT_TEMPLATE = """Ты помогаешь разобрать заметку для личной базы знаний.
Верни ТОЛЬКО валидный JSON без пояснений и markdown-разметки, в формате:
{{"summary": "суть в 1-2 предложениях на русском", "tags": ["тег1", "тег2", "тег3"]}}
Теги — короткие (1-2 слова), обычными словами, без подчёркиваний.
Отвечай ТОЛЬКО на русском языке — даже если сама заметка на другом языке
(английском, китайском и т.д.). Никогда не используй китайские иероглифы.
Если в тексте есть отдельно помеченные "Подпись:" и "Расшифровка речи:" —
это подпись к видео/голосовому и то, что распознала модель речи из звука.
Распознавание речи на нечётком или зашумлённом звуке может галлюцинировать
и выдавать связный, но никак не связанный с реальностью текст. Если
"Подпись:" и "Расшифровка речи:" описывают явно разное — доверяй подписи
как более надёжному источнику, а расшифровку речи используй с осторожностью.

Пример:
Текст: "Попробовал новый рецепт борща, получилось вкусно, надо повторить"
Ответ: {{"summary": "Понравился новый рецепт борща, планирует готовить его снова.", "tags": ["рецепты", "борщ", "готовка"]}}

Текст заметки:
---
{text}
---
"""


def _call_gemini(prompt: str, provider: str) -> str:
    from google import genai

    client = genai.Client(api_key=PROVIDER_KEYS[provider])
    response = client.models.generate_content(model=PROVIDER_MODELS[provider], contents=prompt)
    return response.text


def _call_openai(prompt: str, provider: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=PROVIDER_KEYS[provider])
    response = client.chat.completions.create(
        model=PROVIDER_MODELS[provider],
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


def _call_anthropic(prompt: str, provider: str) -> str:
    from anthropic import Anthropic

    client = Anthropic(api_key=PROVIDER_KEYS[provider])
    response = client.messages.create(
        model=PROVIDER_MODELS[provider],
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def _call_ollama(prompt: str, provider: str) -> str:
    # Свой локальный сервер — без ключа, без внешнего API. requests уже есть
    # в зависимостях (используется в content.py), отдельно ставить не нужно.
    import requests

    response = requests.post(
        f"{OLLAMA_HOST}/api/generate",
        json={
            "model": PROVIDER_MODELS[provider],
            "prompt": prompt,
            "stream": False,
            "options": {"num_ctx": OLLAMA_NUM_CTX},
        },
        timeout=120,  # локальные модели на CPU генерируют не мгновенно
    )
    if not response.ok:
        raise RuntimeError(f"Ollama {response.status_code}: {response.text}")
    return response.json()["response"]


# JSON-схема для codex --output-schema: он сам гарантирует, что ответ будет
# валидным JSON именно такой формы — парсить проще и надёжнее, чем у моделей,
# которых просто ПРОСИШЬ вернуть JSON в тексте промпта.
_CODEX_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "tags"],
    "additionalProperties": False,
}


def _run_codex_exec(cmd: list[str], prompt: str, out_path: str) -> str:
    """Общая часть запуска `codex exec` — что для текста, что для картинки
    (с добавленным -i) команда строится по-разному, но сам запуск подпроцесса,
    прокси и обработка ошибок одинаковые.
    """
    import os
    import subprocess

    # Прокси — только для этого подпроцесса (не для всего бота), и только
    # HTTP (не SOCKS5 — у codex есть открытый баг на нестабильность SOCKS5
    # именно на стриминге). Пусто в CODEX_HTTPS_PROXY — просто не добавляем,
    # обычная прямая сеть.
    env = os.environ.copy()
    if CODEX_HTTPS_PROXY:
        env["HTTPS_PROXY"] = CODEX_HTTPS_PROXY
        env["HTTP_PROXY"] = CODEX_HTTPS_PROXY

    try:
        result = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            timeout=CODEX_TIMEOUT,
            env=env,
        )
    except FileNotFoundError:
        raise RuntimeError(
            "codex CLI не найден. Поставь: npm install -g @openai/codex, "
            "потом залогинься: codex login"
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"codex exec не ответил за {CODEX_TIMEOUT} секунд")

    if result.returncode != 0:
        raise RuntimeError(f"codex exec упал с ошибкой: {result.stderr[:500]}")

    with open(out_path, "r", encoding="utf-8") as f:
        return f.read()


def _call_codex(prompt: str, provider: str) -> str:
    """Через Codex CLI — использует твой аккаунт ChatGPT (даже бесплатный
    подойдёт, у Plus/Pro просто лимиты выше), а не платный
    API. Один раз на сервере: `npm install -g @openai/codex` и `codex login`
    (авторизация живёт в ~/.codex/auth.json, туда ничего передавать не нужно).

    Флаги (--skip-git-repo-check, --ephemeral, -s read-only, --output-schema,
    -o) сверены с реальным `codex exec --help` (версия 0.146.0) — существуют
    именно в таком виде. НЕ проверен только сам живой ответ через залогиненную
    подписку — если что-то пойдёт не так на этом этапе, пришли точную ошибку.
    """
    import json
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        schema_path = f"{tmpdir}/schema.json"
        out_path = f"{tmpdir}/out.json"
        with open(schema_path, "w", encoding="utf-8") as f:
            json.dump(_CODEX_SCHEMA, f)

        cmd = [
            "codex",
            "exec",
            "--skip-git-repo-check",
            "--ephemeral",
            "-s",
            "read-only",
            "--output-schema",
            schema_path,
            "-o",
            out_path,
            "-",
        ]
        return _run_codex_exec(cmd, prompt, out_path)


def _call_codex_vision(image_bytes: bytes, prompt: str, provider: str) -> str:
    """Через Codex CLI с картинкой — `codex exec` умеет `-i/--image <FILE>`
    (сверено с реальным --help, версия 0.146.0 — "Optional image(s) to
    attach to the initial prompt"). CLI принимает только путь к файлу, не
    сырые байты через stdin — поэтому картинка сначала пишется во временный
    файл. Как и текстовый путь — не проверено с реальным логином, только
    механика вызова.
    """
    import json
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        schema_path = f"{tmpdir}/schema.json"
        out_path = f"{tmpdir}/out.json"
        image_path = f"{tmpdir}/image.jpg"
        with open(schema_path, "w", encoding="utf-8") as f:
            json.dump(_CODEX_SCHEMA, f)
        with open(image_path, "wb") as f:
            f.write(image_bytes)

        cmd = [
            "codex",
            "exec",
            "--skip-git-repo-check",
            "--ephemeral",
            "-s",
            "read-only",
            "-i",
            image_path,
            "--output-schema",
            schema_path,
            "-o",
            out_path,
            "-",
        ]
        return _run_codex_exec(cmd, prompt, out_path)


# Реестр провайдеров: имя -> функция(prompt, provider) -> сырой текст ответа
_PROVIDERS = {
    "gemini": _call_gemini,
    "openai": _call_openai,
    "anthropic": _call_anthropic,
    "ollama": _call_ollama,
    "codex": _call_codex,
}


_VISION_PROMPT_TEMPLATE = """Опиши картинку и подпись одним JSON без markdown:
{{"summary": "суть на русском в 1-2 предложениях", "tags": ["тег1", "тег2", "тег3"]}}
Если в подписи есть содержательный текст (не пара слов, а хотя бы предложение) —
опирайся в первую очередь на него: часто именно текст поста объясняет, что
на картинке и почему это важно, а сама картинка (особенно скриншот с мелким
текстом/кодом/формулами) может быть нечитаема или второстепенна. Картинка без
подписи или с короткой — описывай по картинке как обычно.
Только русский язык, без китайских иероглифов. Теги короткие, без подчёркиваний.
Подпись: {caption}
"""


def _call_gemini_vision(image_bytes: bytes, prompt: str, provider: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=PROVIDER_KEYS[provider])
    response = client.models.generate_content(
        model=PROVIDER_MODELS[provider],
        contents=[types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"), prompt],
    )
    return response.text


def _call_openai_vision(image_bytes: bytes, prompt: str, provider: str) -> str:
    from openai import OpenAI

    b64 = base64.b64encode(image_bytes).decode()
    client = OpenAI(api_key=PROVIDER_KEYS[provider])
    response = client.chat.completions.create(
        model=PROVIDER_MODELS[provider],
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
    )
    return response.choices[0].message.content


def _call_anthropic_vision(image_bytes: bytes, prompt: str, provider: str) -> str:
    from anthropic import Anthropic

    b64 = base64.b64encode(image_bytes).decode()
    client = Anthropic(api_key=PROVIDER_KEYS[provider])
    response = client.messages.create(
        model=PROVIDER_MODELS[provider],
        max_tokens=500,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    )
    return response.content[0].text


def _call_ollama_vision(image_bytes: bytes, prompt: str, provider: str) -> str:
    # provider всегда "ollama" тут, но параметр оставлен для единообразия сигнатур
    import requests

    b64 = base64.b64encode(image_bytes).decode()
    response = requests.post(
        f"{OLLAMA_HOST}/api/generate",
        json={
            "model": OLLAMA_VISION_MODEL,
            "prompt": prompt,
            "images": [b64],
            "stream": False,
            "options": {"num_ctx": OLLAMA_NUM_CTX},
        },
        timeout=180,  # vision-модели на CPU генерируют дольше текстовых
    )
    if not response.ok:
        # Ollama обычно пишет точную причину в теле ответа (например "model not found") —
        # без этого в логах виден только код 400/404, а не сама причина
        raise RuntimeError(f"Ollama vision {response.status_code}: {response.text}")
    return response.json()["response"]


# Реестр vision-функций: провайдер -> функция(image_bytes, prompt, provider) -> текст
_VISION_PROVIDERS = {
    "gemini": _call_gemini_vision,
    "openai": _call_openai_vision,
    "anthropic": _call_anthropic_vision,
    "ollama": _call_ollama_vision,
    "codex": _call_codex_vision,
}


def analyze_image_and_tag(image_bytes: bytes, caption: str) -> dict:
    """Саммаризация + теги для картинки (с опциональной подписью).
    Использует тот же активный провайдер, что и текстовая саммаризация —
    переключается той же командой /provider.
    """
    provider = get_active_provider()

    # moondream (Ollama) — единственная модель у нас с жёстким лимитом
    # контекста ~2048 токенов, который она сама игнорирует через API
    # (проверено раньше) — держим подпись короткой именно для неё. У
    # остальных провайдеров/моделей такого узкого места нет, длинный пост
    # с подробным текстом (как в форварде из канала) не должен обрезаться зря.
    caption_limit = 500 if (provider == "ollama" and OLLAMA_VISION_MODEL == "moondream") else 4000

    prompt = _VISION_PROMPT_TEMPLATE.format(caption=caption[:caption_limit] if caption else "нет")

    call = _VISION_PROVIDERS[provider]
    raw = call(image_bytes, prompt, provider)
    return _parse_response(raw, caption or "Заметка с картинкой")


def available_providers() -> list[str]:
    """Провайдеры, у которых реально есть ключ в .env — только между ними можно переключаться."""
    return [name for name, key in PROVIDER_KEYS.items() if key]


def get_active_provider() -> str:
    """Текущий провайдер: из базы (если уже переключали), иначе дефолт из .env."""
    return get_setting(_SETTING_KEY, DEFAULT_PROVIDER)


def set_active_provider(name: str) -> None:
    """Переключить провайдера на лету. Требует, чтобы ключ для него был задан в .env."""
    if name not in PROVIDER_KEYS:
        raise ValueError(f"Неизвестный провайдер: {name!r}")
    if not PROVIDER_KEYS[name]:
        raise ValueError(f"Для провайдера {name!r} не задан ключ в .env")
    set_setting(_SETTING_KEY, name)


def _parse_response(raw: str, fallback_text: str) -> dict:
    raw = raw.strip()
    # На случай если модель всё же обернёт в ```json ... ```
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()

    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            # Валидный JSON, но не объект (модель вернула просто строку/список
            # в кавычках) — та же ситуация, что и невалидный JSON, обрабатываем
            # так же через фолбэк, а не роняем весь вызов
            raise ValueError("ответ — не JSON-объект")
        return {
            "summary": parsed.get("summary", fallback_text[:200]),
            "tags": parsed.get("tags", []),
        }
    except (json.JSONDecodeError, ValueError):
        # Фолбэк, чтобы одна кривая генерация не роняла сохранение заметки
        return {"summary": fallback_text[:200], "tags": []}


def summarize_and_tag(text: str) -> dict:
    prompt = _PROMPT_TEMPLATE.format(text=text[:4000])  # обрезаем на случай очень длинных ссылок

    provider = get_active_provider()
    call = _PROVIDERS[provider]
    raw = call(prompt, provider)
    return _parse_response(raw, text)


# --- RAG: понять, что хочет пользователь текстом, и ответить по сохранённому ---

_INTENT_PROMPT = """Определи, что хочет пользователь от бота-заметочника: сохранить
новую заметку, задать вопрос про уже сохранённое, или попросить написать
статью/пост по теме из сохранённого.

Признаки вопроса: "покажи", "помню было", "что там было про X", "найди",
"расскажи про X", "у меня было что-то про Y".
Признаки статьи: "напиши статью/пост/текст про X", "собери материал по X",
"сделай статью из того что сохранил".
Всё остальное (пересланный пост, ссылка, мысль, наблюдение) — это новая
заметка на сохранение, даже если там есть вопросительный знак внутри текста.

Верни ТОЛЬКО JSON:
{{"intent": "save" | "question" | "article", "query": "тема/суть вопроса, если не save, иначе пустая строка"}}

Сообщение пользователя:
---
{text}
---
"""


def classify_intent(text: str) -> tuple[str, str]:
    """Определяет, новая это заметка, вопрос по сохранённому, или просьба статьи.
    Возвращает (intent, query) — query это тема/суть вопроса (для save — пусто).
    При любой ошибке разбора безопасно откатывается на "save" — лучше по ошибке
    сохранить, чем по ошибке промолчать и не сохранить то, что просили.
    """
    prompt = _INTENT_PROMPT.format(text=text[:2000])

    provider = get_active_provider()
    call = _PROVIDERS[provider]
    raw = call(prompt, provider)

    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("ответ — не JSON-объект")
        intent = parsed.get("intent")
        if intent not in ("save", "question", "article"):
            intent = "save"
        query = parsed.get("query") or ""
        return intent, (query if intent != "save" else "")
    except (json.JSONDecodeError, ValueError):
        return "save", ""


_ANSWER_PROMPT = """Пользователь спрашивает про свои сохранённые заметки. Вот
несколько похожих по смыслу заметок (могут быть релевантны, а могут и нет):

{notes_block}

Вопрос пользователя: {question}

Ответь своими словами на русском, опираясь ТОЛЬКО на эти заметки. Если ни одна
не отвечает на вопрос — честно скажи, что не нашёл подходящего, не выдумывай.
Коротко, по делу, без markdown-разметки.
"""


def answer_from_notes(question: str, notes: list[dict]) -> str:
    if not notes:
        return "Не нашёл ничего похожего в сохранённом."

    notes_block = "\n\n".join(
        f"- {n['summary']}" + (f" (теги: {', '.join(t for t in n['tags'] if t)})" if any(n["tags"]) else "")
        for n in notes
    )
    prompt = _ANSWER_PROMPT.format(notes_block=notes_block, question=question)

    provider = get_active_provider()
    call = _PROVIDERS[provider]
    return call(prompt, provider).strip()


_ARTICLE_PROMPT = """Напиши статью/пост на основе сохранённых заметок пользователя
по теме "{topic}". Пиши на русском, живо, но по делу, используй только факты
из заметок ниже — если материала мало или он не по теме, так и скажи, не
выдумывай подробностей от себя.

Форматируй markdown'ом: `## Заголовок` для разделов (если их несколько),
обычные абзацы текстом, `**жирный**` для выделения ключевых мыслей. Не
переусложняй разметку — это короткая статья, не документация.

Заметки:
{notes_block}
"""


def generate_article(topic: str, notes: list[dict]) -> str:
    if not notes:
        return "Не нашёл сохранённого по этой теме — не из чего писать."

    notes_block = "\n\n".join(f"- {n['summary']}" for n in notes)
    prompt = _ARTICLE_PROMPT.format(topic=topic, notes_block=notes_block)

    provider = get_active_provider()
    call = _PROVIDERS[provider]
    return call(prompt, provider).strip()
