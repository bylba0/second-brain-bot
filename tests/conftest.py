"""
Общие фикстуры для тестов.

Модули бота (config/db/llm/bot) читают часть настроек прямо при импорте
(config.py даже бросает RuntimeError, если TELEGRAM_BOT_TOKEN не задан) —
поэтому переменные окружения выставляем здесь, ДО первого импорта, один раз
на всю тестовую сессию. Между тестами меняем только то, что можно менять
на лету: путь к базе (через monkeypatch) и активного LLM-провайдера
(через set_active_provider, как это и в проде работает).

Настоящая sentence-transformers модель (~120 МБ) для тестов логики не нужна
и была бы медленной/хрупкой в CI — вместо неё лёгкий фейк с тем же интерфейсом
(.encode(text) -> объект с .tolist()).
"""
import os
import sys
import tempfile
import types

import pytest

if "sentence_transformers" not in sys.modules:
    _fake_st = types.ModuleType("sentence_transformers")

    class _FakeSentenceTransformer:
        def __init__(self, *args, **kwargs):
            pass

        def encode(self, text, **kwargs):
            class _Vector:
                def tolist(self_inner):
                    return [0.0] * 384

            return _Vector()

    _fake_st.SentenceTransformer = _FakeSentenceTransformer
    sys.modules["sentence_transformers"] = _fake_st

os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456:test-token")
os.environ.setdefault("LLM_PROVIDER", "ollama")
os.environ.setdefault("DB_PATH", tempfile.mktemp(suffix=".db"))

import bot as bot_module  # noqa: E402
import db as db_module  # noqa: E402
import llm as llm_module  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_fsm_storage():
    """FSM-хранилище (dp.storage) общее на весь модуль bot — без сброса
    состояние, оставленное одним тестом (забыли state.clear()), может
    просочиться в другой тест с тем же chat_id/user_id. Чистим внутренний
    словарь перед КАЖДЫМ тестом, а не полагаемся на аккуратность каждого
    теста по отдельности. dp.storage — read-only property (сам объект
    MemoryStorage подменить нельзя), поэтому чистим его внутренний словарь.
    """
    bot_module.dp.storage.storage.clear()
    yield
    bot_module.dp.storage.storage.clear()


@pytest.fixture
def fresh_db(monkeypatch):
    """Чистая изолированная база на каждый тест — тесты не делят состояние."""
    path = tempfile.mktemp(suffix=".db")
    monkeypatch.setattr(db_module, "DB_PATH", path)
    db_module.init_db()
    yield db_module
    if os.path.exists(path):
        os.remove(path)


@pytest.fixture
def bot_env(fresh_db):
    """bot.py вызывает те же функции db.py напрямую (save_note и т.п.) — они
    смотрят на db_module.DB_PATH динамически при каждом вызове, так что один
    monkeypatch в fresh_db покрывает вызовы и через bot.<функция> тоже.
    """
    return bot_module


class FakeUser:
    """Минимальная замена aiogram User — только то, что реально читает наш код."""

    def __init__(self, user_id: int):
        self.id = user_id


class FakeChat:
    def __init__(self, chat_id: int):
        self.id = chat_id


class FakeMessage:
    """Минимальная замена aiogram Message для тестов хендлеров."""

    def __init__(self, user_id: int, text: str = "", caption: str | None = None):
        self.text = text
        self.caption = caption
        self.from_user = FakeUser(user_id)
        self.chat = FakeChat(user_id)  # приватный чат с ботом — chat_id == user_id
        self.sent: list[tuple[str, object]] = []

    async def answer(self, text, reply_markup=None):
        self.sent.append((text, reply_markup))

    async def edit_text(self, text, reply_markup="__unset__"):
        self.sent.append((text, None if reply_markup == "__unset__" else reply_markup))


class FakeCallback:
    """Минимальная замена aiogram CallbackQuery. message — либо FakeMessage
    (для edit_text/answer), либо явно передать другой объект.
    """

    def __init__(self, data: str, user_id: int, message: FakeMessage | None = None):
        self.data = data
        self.from_user = FakeUser(user_id)
        self.message = message if message is not None else FakeMessage(user_id=0)

    async def answer(self, text=None, show_alert=False):
        pass


@pytest.fixture
def make_message():
    return FakeMessage


@pytest.fixture
def make_callback():
    return FakeCallback
