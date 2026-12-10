import os
from dotenv import load_dotenv

load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")

# Кто может переключать LLM-провайдера командой /provider (необязательно).
# Свой Telegram id можно узнать у @userinfobot. Если не задан — переключать
# может любой, кто пишет боту (нормально для бота на одного человека).
_admin_id_raw = os.getenv("ADMIN_TELEGRAM_ID", "").strip()
ADMIN_TELEGRAM_ID = int(_admin_id_raw) if _admin_id_raw else None

# Кому бот вообще отвечает (необязательно) — через запятую, свои id узнать
# у @userinfobot: ALLOWED_TELEGRAM_IDS=111111111,222222222. Если не задан —
# бот открыт всем, как раньше (обратная совместимость). Если задан — на
# сообщения от кого угодно ещё бот молча не отвечает вообще, даже не
# сообщает об отказе, чтобы не выдавать случайным людям сам факт, что бот
# существует и на что-то реагирует.
_allowed_ids_raw = os.getenv("ALLOWED_TELEGRAM_IDS", "").strip()
ALLOWED_TELEGRAM_IDS = (
    {int(x.strip()) for x in _allowed_ids_raw.split(",") if x.strip()} if _allowed_ids_raw else set()
)

# --- LLM-провайдеры для саммаризации ---
# Впиши ключ хотя бы одного (ollama ключа не требует — это свой локальный
# сервер, см. ниже). Если настроишь несколько — сможешь переключаться
# между ними прямо в Telegram командой /provider, без перезапуска бота
# (выбор хранится в базе, см. db.py: get_setting/set_setting).
PROVIDER_KEYS = {
    "gemini": os.getenv("GEMINI_API_KEY", ""),
    "openai": os.getenv("OPENAI_API_KEY", ""),
    "anthropic": os.getenv("ANTHROPIC_API_KEY", ""),
    # "ollama" не требует ключа — доступность определяется тем, что она
    # вообще есть локально; сама подключение настраивается через OLLAMA_HOST
    "ollama": "local",
    # "codex" тоже не через ключ в .env — авторизация через `codex login`
    # (своя подписка ChatGPT Plus/Pro, хранится в ~/.codex/auth.json на сервере)
    "codex": "local",
}

# Адрес локального сервера Ollama (свой инференс, без внешнего API)
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# Модель по умолчанию для каждого провайдера — можно переопределить в .env
PROVIDER_MODELS = {
    "gemini": os.getenv("GEMINI_MODEL", "gemini-2.0-flash-lite"),
    "openai": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    "anthropic": os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001"),
    "ollama": os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b"),
    # Пусто = модель по умолчанию из подписки (сам Codex решает, какую взять)
    "codex": os.getenv("CODEX_MODEL", ""),
}

# Сколько ждать ответа от `codex exec` (это отдельный CLI-процесс, не HTTP —
# может быть медленнее обычного API-запроса)
CODEX_TIMEOUT = int(os.getenv("CODEX_TIMEOUT", "240"))

# Прокси только для codex (например, если OpenAI недоступен из региона сервера
# напрямую) — не трогает Telegram и остальных провайдеров, только сам codex exec.
# Именно HTTP-прокси, не SOCKS5 — у Codex CLI есть открытый баг на нестабильность
# SOCKS5 (обрывы на стриминге). Пусто — прокси не используется.
CODEX_HTTPS_PROXY = os.getenv("CODEX_HTTPS_PROXY", "")

# Отдельная модель для анализа картинок через Ollama — текстовая модель
# (например qwen2.5:1.5b) картинки не понимает, нужна vision-модель.
# moondream — маленькая (~1.7 ГБ), спроектирована для слабого железа.
OLLAMA_VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "moondream")

# Размер контекста для запросов к Ollama. Дефолтные 2048 у многих моделей
# (в т.ч. moondream) впритык — картинка сама по себе занимает часть токенов,
# и промпт с картинкой легко в это не влезает ("exceeds the available context
# size"). 4096 — с запасом, при этом не сильно прожорливее по памяти.
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "4096"))

# Распознавание голосовых/видео — всегда локально через faster-whisper,
# не привязано к выбору LLM_PROVIDER и не требует ключа ни у кого.
# small ощутимо точнее tiny на русском (особенно на коротких клипах) — весит
# больше (~500 МБ) и работает медленнее, но именно tiny слишком часто путает
# слова на русском. Если совсем не хватает памяти — можно вернуть на tiny.
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "small")

# Форсируем язык — на коротких голосовых (3-6 секунд) автоопределение языка
# иногда промахивается, а весь проект и так только про русский. Оставь пустым
# в .env, если нужно автоопределение (например, для смеси языков).
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "ru")

# Какой провайдер использовать при самом первом запуске бота
# (дальше, после первого /provider, активный провайдер живёт в базе)
DEFAULT_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()

if DEFAULT_PROVIDER not in PROVIDER_KEYS:
    raise RuntimeError(
        f"LLM_PROVIDER={DEFAULT_PROVIDER!r} не поддерживается. "
        f"Доступно: {', '.join(PROVIDER_KEYS)}. Проверь .env"
    )

if not any(PROVIDER_KEYS.values()):
    raise RuntimeError(
        "Не задан ни один LLM-ключ (GEMINI_API_KEY / OPENAI_API_KEY / "
        "ANTHROPIC_API_KEY) — впиши хотя бы один в .env"
    )

if not PROVIDER_KEYS[DEFAULT_PROVIDER]:
    raise RuntimeError(
        f"LLM_PROVIDER={DEFAULT_PROVIDER!r}, но {DEFAULT_PROVIDER.upper()}_API_KEY "
        f"пуст в .env. Впиши ключ либо смени LLM_PROVIDER на тот, для которого ключ есть."
    )

# Модель эмбеддингов — маленькая, мультиязычная, крутится на CPU, всегда локально
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"

DB_PATH = os.getenv("DB_PATH", "second_brain.db")

# Сколько заметок возвращать при поиске
SEARCH_TOP_K = 3

# Максимальный размер файла (документа), с которым бот пробует читать текст —
# защита от случайно присланного огромного бинарника; сам текст всё равно
# обрежется до 4000 символов перед LLM, но незачем качать и декодировать
# что-то гигантское только ради этого
MAX_DOCUMENT_SIZE_BYTES = int(os.getenv("MAX_DOCUMENT_SIZE_BYTES", str(2 * 1024 * 1024)))

# PDF/Word/PowerPoint/Excel обычно весят заметно больше простого текста
# (картинки, форматирование внутри), даже если самого текста там немного —
# лимит повыше. 20 МБ — потолок самого Telegram Bot API на скачивание файлов
# для обычных (не self-hosted) ботов, выше всё равно не скачать.
MAX_OFFICE_DOCUMENT_SIZE_BYTES = int(
    os.getenv("MAX_OFFICE_DOCUMENT_SIZE_BYTES", str(20 * 1024 * 1024))
)

if not TELEGRAM_BOT_TOKEN:
    raise RuntimeError("TELEGRAM_BOT_TOKEN не задан — проверь .env")
