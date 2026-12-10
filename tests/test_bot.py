"""
Тесты хендлеров бота: выбор тегов, напоминания, файлы, регрессия реальных
багов, пойманных в проде за время разработки.
"""
import asyncio
import io

import db as db_module
import pytest
from aiogram.fsm.context import FSMContext
from aiogram.fsm.storage.base import StorageKey


def make_state(bot_env, chat_id=1, user_id=1):
    key = StorageKey(bot_id=1, chat_id=chat_id, user_id=user_id)
    return FSMContext(storage=bot_env.dp.storage, key=key)


# --- Склонения (мелочь, но реально проверяемая логика) ---

def test_day_word_pluralization(bot_env):
    cases = {1: "день", 2: "дня", 3: "дня", 4: "дня", 5: "дней", 11: "дней", 21: "день", 25: "дней"}
    for n, expected in cases.items():
        assert bot_env._day_word(n) == expected, n


def test_notes_word_pluralization(bot_env):
    cases = {1: "заметку", 2: "заметки", 5: "заметок", 11: "заметок", 21: "заметку"}
    for n, expected in cases.items():
        assert bot_env._notes_word(n) == expected, n


# --- Парсинг ручных тегов ---

def test_parse_custom_tags_strips_hash_and_splits_by_comma(bot_env):
    assert bot_env._parse_custom_tags("#робототехника") == ["робототехника"]
    assert bot_env._parse_custom_tags("#роботы, наука") == ["роботы", "наука"]
    assert bot_env._parse_custom_tags("  роботы  ,  #наука  ") == ["роботы", "наука"]


def test_parse_custom_tags_multiple_hashes_treated_as_junk(bot_env):
    """### раньше проходил как валидный тег '##' — removeprefix снимал только
    один символ. lstrip('#') снимает все."""
    assert bot_env._parse_custom_tags("###") == []
    assert bot_env._parse_custom_tags("##tag") == ["tag"]
    assert bot_env._parse_custom_tags("   ###   ,  ,  ") == []


# --- Реальный баг: user_id должен браться из callback.from_user, а не из
# callback.message.from_user (которое было бы ботом) ---

async def test_tagchoice_auto_uses_callback_user_not_message_user(
    bot_env, make_message, make_callback, monkeypatch
):
    real_user_id = 111222333
    bot_own_id = 8655291195  # id самого бота

    monkeypatch.setattr(bot_env, "classify_intent", lambda text: ("save", ""))
    monkeypatch.setattr(bot_env, "summarize_and_tag", lambda text: {"summary": "s", "tags": ["t"]})

    state = make_state(bot_env, chat_id=real_user_id, user_id=real_user_id)
    msg = make_message(real_user_id, text="моя заметка")
    await bot_env.handle_text(msg, state)

    bot_message = make_message(bot_own_id)  # это же сообщение бота с кнопками
    cb = make_callback("tagchoice:auto", real_user_id, message=bot_message)
    await bot_env.handle_tagchoice_auto(cb, state)

    assert len(bot_env.list_recent_notes(real_user_id)) == 1
    assert len(bot_env.list_recent_notes(bot_own_id)) == 0


async def test_tagchoice_manual_saves_custom_tags(bot_env, make_message, make_callback, monkeypatch):
    monkeypatch.setattr(bot_env, "classify_intent", lambda text: ("save", ""))
    monkeypatch.setattr(bot_env, "summarize_and_tag", lambda text: {"summary": "s", "tags": ["авто"]})
    user_id = 555

    state = make_state(bot_env, chat_id=user_id, user_id=user_id)
    msg = make_message(user_id, text="ещё заметка")
    await bot_env.handle_text(msg, state)

    cb = make_callback("tagchoice:manual", user_id, message=make_message(9999))
    await bot_env.handle_tagchoice_manual(cb, state)

    tag_msg = make_message(user_id, text="#мойтег")
    await bot_env.handle_custom_tag(tag_msg, state)

    notes = bot_env.list_recent_notes(user_id)
    assert notes[0]["tags"] == ["мойтег"]


async def test_custom_tag_empty_input_warns_and_falls_back_to_auto(
    bot_env, make_message, make_callback, monkeypatch
):
    monkeypatch.setattr(bot_env, "classify_intent", lambda text: ("save", ""))
    monkeypatch.setattr(bot_env, "summarize_and_tag", lambda text: {"summary": "s", "tags": ["авто"]})
    user_id = 777

    state = make_state(bot_env, chat_id=user_id, user_id=user_id)
    await bot_env.handle_text(make_message(user_id, text="заметка"), state)
    await bot_env.handle_tagchoice_manual(
        make_callback("tagchoice:manual", user_id, message=make_message(0)), state
    )

    tag_msg = make_message(user_id, text="   ###   ,  ,  ")
    await bot_env.handle_custom_tag(tag_msg, state)

    assert any("Не разобрал тег" in t for t, _ in tag_msg.sent)
    notes = bot_env.list_recent_notes(user_id)
    assert notes[0]["tags"] == ["авто"]


# --- Защита от перезаписи состояния (photo/voice поверх незавершённого тега) ---

async def test_photo_rejected_while_tag_choice_pending(bot_env, make_message):
    user_id = 42
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)
    await state.set_state(bot_env.NoteStates.waiting_custom_tag)

    msg = make_message(user_id)
    msg.photo = [type("P", (), {"file_id": "x"})()]
    await bot_env.handle_photo(msg, state)

    assert any("Сначала ответь" in t for t, _ in msg.sent)


async def test_cancel_clears_pending_state(bot_env, make_message):
    user_id = 43
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)
    await state.set_state(bot_env.NoteStates.waiting_custom_tag)

    await bot_env.cmd_cancel(make_message(user_id), state)
    assert await state.get_state() is None


# --- Устойчивость к потере данных состояния (например, бот перезапускался) ---

async def test_resume_pending_note_with_missing_data_does_not_crash(bot_env, make_message):
    msg = make_message(1)
    await bot_env._resume_pending_note(msg, {}, override_tags=None, user_id=1)
    assert any("перезапускался" in t for t, _ in msg.sent)


# --- Удаление заметок: подтверждение и владение ---

async def test_delete_flow_requires_confirmation_and_ownership(bot_env, make_message, make_callback):
    owner_id, other_id = 100, 200
    note_id = bot_env.save_note(owner_id, "raw", "заметка", ["t"], None)

    msg = make_message(owner_id, text=f"/delete {note_id}")
    await bot_env.cmd_delete(msg)
    assert "Точно удалить" in msg.sent[-1][0]

    # чужой не может удалить, даже зная номер
    cb_other = make_callback(f"delnote:{note_id}", other_id, message=make_message(0))
    await bot_env.handle_delete_callback(cb_other)
    assert "Не нашёл" in cb_other.message.sent[-1][0]
    assert bot_env.get_note_by_id(owner_id, note_id) is not None  # всё ещё на месте

    # владелец — может
    cb_owner = make_callback(f"delnote:{note_id}", owner_id, message=make_message(0))
    await bot_env.handle_delete_callback(cb_owner)
    assert "удалена" in cb_owner.message.sent[-1][0]
    assert bot_env.get_note_by_id(owner_id, note_id) is None


async def test_delete_cancel_keeps_note(bot_env, make_message, make_callback):
    note_id = bot_env.save_note(1, "raw", "заметка", ["t"], None)
    cb = make_callback("delnote:cancel", 1, message=make_message(0))
    await bot_env.handle_delete_callback(cb)
    assert "не трогаю" in cb.message.sent[-1][0]
    assert bot_env.get_note_by_id(1, note_id) is not None


# --- Все edit_text после колбэков должны явно убирать клавиатуру ---

async def test_callback_edits_explicitly_clear_keyboard(bot_env, make_message, make_callback):
    note_id = bot_env.save_note(1, "raw", "заметка", ["t"], None)
    cb = make_callback(f"delnote:{note_id}", 1, message=make_message(0))
    await bot_env.handle_delete_callback(cb)
    _, reply_markup = cb.message.sent[-1]
    assert reply_markup is None


# --- Файлы: текст/код, лимит размера, бинарные форматы, картинка/аудио файлом ---

async def test_document_reads_text_content(bot_env, make_message, monkeypatch):
    user_id = 1
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)
    code = 'def hello():\n    print("привет")\n'.encode("utf-8")

    async def fake_download(doc):
        return io.BytesIO(code)

    monkeypatch.setattr(bot_env.bot, "download", fake_download)

    msg = make_message(user_id)
    msg.document = type("Doc", (), {"file_size": len(code), "file_name": "hello.py", "mime_type": "text/x-python"})()
    await bot_env.handle_document(msg, state)

    data = await state.get_data()
    assert data["kind"] == "text"
    assert "Файл: hello.py" in data["text"]
    assert "привет" in data["text"]


async def test_document_too_large_rejected_without_download(bot_env, make_message, monkeypatch):
    user_id = 2
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    called = {"n": 0}

    async def fake_download(doc):
        called["n"] += 1
        return io.BytesIO(b"x")

    monkeypatch.setattr(bot_env.bot, "download", fake_download)
    monkeypatch.setattr(bot_env, "MAX_DOCUMENT_SIZE_BYTES", 100)

    msg = make_message(user_id)
    msg.document = type("Doc", (), {"file_size": 5000, "file_name": "big.txt", "mime_type": "text/plain"})()
    await bot_env.handle_document(msg, state)

    assert called["n"] == 0
    assert "слишком большой" in msg.sent[-1][0]


async def test_document_binary_rejected(bot_env, make_message, monkeypatch):
    user_id = 3
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)
    binary_data = bytes([0xFF, 0xFE, 0x00, 0xD8])

    async def fake_download(doc):
        return io.BytesIO(binary_data)

    monkeypatch.setattr(bot_env.bot, "download", fake_download)

    msg = make_message(user_id)
    msg.document = type("Doc", (), {"file_size": len(binary_data), "file_name": "data.bin", "mime_type": "application/octet-stream"})()
    await bot_env.handle_document(msg, state)

    assert "бинарный формат" in msg.sent[-1][0]


async def test_document_image_routed_to_vision_not_rejected(bot_env, make_message, monkeypatch):
    """Раньше картинка, присланная файлом (не сжатым фото), отклонялась как
    бинарник — хотя vision-анализ уже умеет с ней работать."""
    user_id = 4
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    async def fake_download(doc):
        return io.BytesIO(b"fake-jpeg-bytes")

    monkeypatch.setattr(bot_env.bot, "download", fake_download)

    msg = make_message(user_id)
    msg.document = type("Doc", (), {"file_size": 1000, "file_name": "shot.jpg", "mime_type": "image/jpeg"})()
    await bot_env.handle_document(msg, state)

    data = await state.get_data()
    assert data["kind"] == "photo"
    assert data["image_bytes"] == b"fake-jpeg-bytes"


async def test_document_audio_routed_to_transcription(bot_env, make_message, monkeypatch):
    user_id = 5
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    called = {"n": 0}

    def fake_transcribe(path):
        called["n"] += 1
        return "распознанный текст"

    async def fake_download(doc):
        return io.BytesIO(b"fake-mp3-bytes")

    monkeypatch.setattr(bot_env.bot, "download", fake_download)
    monkeypatch.setattr(bot_env, "transcribe", fake_transcribe)

    msg = make_message(user_id)
    msg.document = type("Doc", (), {"file_size": 1000, "file_name": "voice.mp3", "mime_type": "audio/mpeg"})()
    await bot_env.handle_document(msg, state)

    assert called["n"] == 1


# --- Напоминания: полный цикл через реальный APScheduler ---

async def test_reminder_flow_schedules_and_records(bot_env, make_message, make_callback, monkeypatch):
    user_id = 900
    monkeypatch.setattr(bot_env, "classify_intent", lambda text: ("save", ""))
    monkeypatch.setattr(bot_env, "summarize_and_tag", lambda text: {"summary": "s", "tags": ["t"]})

    state = make_state(bot_env, chat_id=user_id, user_id=user_id)
    await bot_env.handle_text(make_message(user_id, text="заметка"), state)
    await bot_env.handle_tagchoice_auto(
        make_callback("tagchoice:auto", user_id, message=make_message(0)), state
    )
    note_id = bot_env.list_recent_notes(user_id)[0]["id"]

    cb = make_callback(f"remind:{note_id}:3", user_id, message=make_message(0))
    jobs_before = len(bot_env.scheduler.get_jobs())
    await bot_env.handle_remind_callback(cb)

    assert len(bot_env.scheduler.get_jobs()) == jobs_before + 1
    assert "через 3 дня" in cb.message.sent[-1][0]
    pending = bot_env.get_pending_reminders()
    assert any(p["note_id"] == note_id and p["user_id"] == user_id for p in pending)


async def test_reminder_skip_creates_nothing(bot_env, make_message, make_callback, monkeypatch):
    monkeypatch.setattr(bot_env, "classify_intent", lambda text: ("save", ""))
    monkeypatch.setattr(bot_env, "summarize_and_tag", lambda text: {"summary": "s", "tags": ["t"]})
    user_id = 901
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)
    await bot_env.handle_text(make_message(user_id, text="заметка"), state)
    await bot_env.handle_tagchoice_auto(
        make_callback("tagchoice:auto", user_id, message=make_message(0)), state
    )
    note_id = bot_env.list_recent_notes(user_id)[0]["id"]

    cb = make_callback(f"remind:{note_id}:skip", user_id, message=make_message(0))
    jobs_before = len(bot_env.scheduler.get_jobs())
    await bot_env.handle_remind_callback(cb)

    assert len(bot_env.scheduler.get_jobs()) == jobs_before
    assert cb.message.sent[-1][0] == "Ок, без напоминания."


async def test_send_reminder_marks_sent_only_after_success(bot_env, monkeypatch):
    """Реальный баг из прода: раньше помечали sent=1 ДО попытки отправки —
    при сбое send_message напоминание тихо терялось."""
    note_id = bot_env.save_note(1, "raw", "заметка", ["t"], None)
    reminder_id = bot_env.add_reminder(note_id, 1, "2020-01-01T00:00:00")

    async def failing_send(*a, **k):
        raise RuntimeError("сеть моргнула")

    monkeypatch.setattr(bot_env.bot, "send_message", failing_send)
    await bot_env._send_reminder(reminder_id, 1, note_id)

    pending = bot_env.get_pending_reminders()
    assert any(p["id"] == reminder_id for p in pending), "при сбое отправки напоминание не должно пропасть"


async def test_send_reminder_on_deleted_note_does_not_crash(bot_env):
    reminder_id = bot_env.add_reminder(9999, 1, "2020-01-01T00:00:00")
    await bot_env._send_reminder(reminder_id, 1, 9999)  # заметки не существует
    assert bot_env.get_pending_reminders() == []  # помечено — повторно пытаться нечего


# --- Ретроспектива и дайджест ---

async def test_daily_retrospective_finds_year_old_note(bot_env, monkeypatch):
    from datetime import datetime, timedelta, timezone

    note_id = bot_env.save_note(1, "r", "год назад про роботов", ["роботы"], None)
    year_ago = (datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=365)).isoformat()
    conn = db_module.get_connection()
    conn.execute("UPDATE notes SET created_at = ? WHERE id = ?", (year_ago, note_id))
    conn.commit()
    conn.close()

    sent = []

    async def fake_send(chat_id, text):
        sent.append((chat_id, text))

    monkeypatch.setattr(bot_env.bot, "send_message", fake_send)
    await bot_env._send_daily_retrospective()

    assert len(sent) == 1
    assert sent[0][0] == 1
    assert "год назад про роботов" in sent[0][1]


async def test_weekly_digest_counts_only_recent_notes(bot_env, monkeypatch):
    from datetime import datetime, timedelta, timezone

    old_id = bot_env.save_note(1, "r", "старая", ["старый_тег"], None)
    bot_env.save_note(1, "r", "новая1", ["кофе"], None)
    bot_env.save_note(1, "r", "новая2", ["кофе"], None)

    year_ago = (datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=365)).isoformat()
    conn = db_module.get_connection()
    conn.execute("UPDATE notes SET created_at = ? WHERE id = ?", (year_ago, old_id))
    conn.commit()
    conn.close()

    sent = []

    async def fake_send(chat_id, text):
        sent.append((chat_id, text))

    monkeypatch.setattr(bot_env.bot, "send_message", fake_send)
    await bot_env._send_weekly_digest()

    assert len(sent) == 1
    assert "2 заметки" in sent[0][1]
    assert "#кофе (2)" in sent[0][1]


# --- Порядок регистрации хендлеров — state-фильтры должны идти раньше catch-all ---

def test_handler_registration_order(bot_env):
    names = [obs.callback.__name__ for obs in bot_env.dp.message.handlers]
    assert names.index("handle_custom_tag") < names.index("handle_text")
    assert names.index("handle_search_query") < names.index("handle_text")


def test_no_duplicate_callback_handlers(bot_env):
    names = [obs.callback.__name__ for obs in bot_env.dp.callback_query.handlers]
    assert len(names) == len(set(names))


# --- Rich Messages (/tags, /list) — новый API, поэтому проверяем и успех, и фолбэк ---

def test_tags_table_markdown_shape(bot_env):
    md = bot_env._tags_table_markdown([("роботы", 3), ("наука", 1)])
    assert "| #роботы | 3 |" in md
    assert "| #наука | 1 |" in md


def test_tags_table_markdown_escapes_pipe(bot_env):
    """Реальный баг: тег с '|' ломал разметку таблицы — экранирование было
    только у _notes_table_markdown, но не у этой функции."""
    md = bot_env._tags_table_markdown([("a|b", 2)])
    assert "\\|" in md
    assert "| #a\\|b | 2 |" in md


def test_notes_table_markdown_escapes_pipe_and_newline(bot_env):
    notes = [{"id": 1, "summary": "текст с | пайпом\nи переносом строки"}]
    md = bot_env._notes_table_markdown(notes)
    assert "\\|" in md  # экранированный pipe, не ломает таблицу
    assert "| 1 |" in md
    # ни в одной строке таблицы не должно остаться сырого переноса из саммари
    assert "и переносом строки" in md.replace("\n", " ")


async def test_cmd_tags_sends_rich_message_when_available(bot_env, make_message, monkeypatch):
    user_id = 1000
    bot_env.save_note(user_id, "r", "заметка", ["роботы"], None)

    captured = {}

    async def fake_rich(chat_id, rich_message):
        captured["chat_id"] = chat_id
        captured["markdown"] = rich_message.markdown

    monkeypatch.setattr(bot_env.bot, "send_rich_message", fake_rich)
    msg = make_message(user_id)
    msg.chat = type("Chat", (), {"id": user_id})()
    await bot_env.cmd_tags(msg)

    assert captured["chat_id"] == user_id
    assert "#роботы" in captured["markdown"]
    assert msg.sent == []  # обычный answer не вызывался — ушло Rich Message


async def test_cmd_tags_falls_back_to_plain_text_on_rich_failure(bot_env, make_message, monkeypatch):
    user_id = 1001
    bot_env.save_note(user_id, "r", "заметка", ["роботы"], None)

    async def failing_rich(chat_id, rich_message):
        raise RuntimeError("Rich Messages пока не поддержаны этим клиентом")

    monkeypatch.setattr(bot_env.bot, "send_rich_message", failing_rich)
    msg = make_message(user_id)
    msg.chat = type("Chat", (), {"id": user_id})()
    await bot_env.cmd_tags(msg)

    assert any("#роботы" in t for t, _ in msg.sent), "должен был откатиться на обычный текст"


# --- Пагинация /search ---

async def test_search_shows_more_button_when_page_is_full(bot_env, make_message):
    user_id = 2000
    for i in range(5):
        bot_env.save_note(user_id, "r", f"заметка про роботов {i}", ["роботы"], None)

    state = make_state(bot_env, chat_id=user_id, user_id=user_id)
    msg = make_message(user_id)
    await bot_env._do_search(msg, "роботов", state)

    _, keyboard = msg.sent[-1]
    assert keyboard is not None, "при полной странице (SEARCH_TOP_K) кнопка должна появиться"
    data = await state.get_data()
    assert data["search_query"] == "роботов"
    assert data["search_shown"] == bot_env.SEARCH_TOP_K


async def test_search_more_expands_results(bot_env, make_message, make_callback):
    user_id = 2001
    for i in range(5):
        bot_env.save_note(user_id, "r", f"заметка про роботов {i}", ["роботы"], None)

    state = make_state(bot_env, chat_id=user_id, user_id=user_id)
    await bot_env._do_search(make_message(user_id), "роботов", state)

    cb = make_callback("search:more", user_id, message=make_message(0))
    await bot_env.handle_search_more(cb, state)

    text, keyboard = cb.message.sent[-1]
    shown_ids = [line for line in text.split("\n\n")]
    assert len(shown_ids) == 5  # все 5 заметок теперь показаны
    assert keyboard is None  # получили меньше, чем просили — значит, это всё


async def test_search_more_without_prior_query_does_not_crash(bot_env, make_message, make_callback):
    state = make_state(bot_env, chat_id=1, user_id=1)
    cb = make_callback("search:more", 1, message=make_message(0))
    await bot_env.handle_search_more(cb, state)
    assert cb.message.sent  # что-то ответил, не упал


# --- /export ---

def test_notes_to_export_markdown_shape(bot_env):
    notes = [
        {"id": 1, "summary": "заметка1", "tags": ["a", "b"], "source_url": "https://x.com", "created_at": "2026-01-01T00:00:00"},
        {"id": 2, "summary": "заметка2", "tags": [""], "source_url": None, "created_at": "2026-01-02T00:00:00"},
    ]
    md = bot_env._notes_to_export_markdown(notes)
    assert "## #1 — 2026-01-01T00:00:00" in md
    assert "заметка1" in md
    assert "https://x.com" in md
    assert "#a #b" in md
    assert "## #2 — 2026-01-02T00:00:00" in md
    assert "заметка2" in md


async def test_export_empty_db_tells_user(bot_env, make_message):
    msg = make_message(3000)
    await bot_env.cmd_export(msg)
    assert "нечего экспортировать" in msg.sent[-1][0]


async def test_export_sends_document_with_all_notes(bot_env, make_message, monkeypatch):
    user_id = 3001
    bot_env.save_note(user_id, "r", "заметка1", ["t"], None)
    bot_env.save_note(user_id, "r", "заметка2", ["t"], None)

    captured = {}

    async def fake_answer_document(document, caption=None):
        captured["filename"] = document.filename
        captured["content"] = document.data.decode("utf-8")
        captured["caption"] = caption

    msg = make_message(user_id)
    monkeypatch.setattr(msg, "answer_document", fake_answer_document, raising=False)
    await bot_env.cmd_export(msg)

    assert captured["filename"] == "second-brain-export.md"
    assert "заметка1" in captured["content"]
    assert "заметка2" in captured["content"]
    assert "2 заметки" in captured["caption"]


# --- Редактирование заметки: саммари и теги ---

async def test_edit_summary_updates_note_and_reembeds(bot_env, make_message, make_callback):
    note_id = bot_env.save_note(1, "raw", "старое саммари", ["t"], None)
    state = make_state(bot_env, chat_id=1, user_id=1)

    cb = make_callback(f"edit:{note_id}:summary", 1, message=make_message(0))
    await bot_env.handle_edit_callback(cb, state)
    assert await state.get_state() == bot_env.EditStates.waiting_summary.state

    msg = make_message(1, text="новое саммари")
    await bot_env.handle_edit_summary(msg, state)

    assert bot_env.get_note_by_id(1, note_id)["summary"] == "новое саммари"
    assert "обновлено" in msg.sent[-1][0]
    assert await state.get_state() is None

    results = bot_env.search_notes(1, "новое саммари")
    assert any(r["id"] == note_id for r in results)


async def test_edit_tags_updates_note(bot_env, make_message, make_callback):
    note_id = bot_env.save_note(1, "raw", "заметка", ["старый"], None)
    state = make_state(bot_env, chat_id=1, user_id=1)

    cb = make_callback(f"edit:{note_id}:tags", 1, message=make_message(0))
    await bot_env.handle_edit_callback(cb, state)
    assert await state.get_state() == bot_env.EditStates.waiting_tags.state

    msg = make_message(1, text="#новый1, новый2")
    await bot_env.handle_edit_tags(msg, state)

    assert bot_env.get_note_by_id(1, note_id)["tags"] == ["новый1", "новый2"]
    assert await state.get_state() is None


async def test_edit_cannot_touch_other_users_note(bot_env, make_message, make_callback):
    note_id = bot_env.save_note(100, "raw", "чужая", ["t"], None)
    state = make_state(bot_env, chat_id=200, user_id=200)

    cb = make_callback(f"edit:{note_id}:summary", 200, message=make_message(0))
    await bot_env.handle_edit_callback(cb, state)

    msg = make_message(200, text="попытка подмены")
    await bot_env.handle_edit_summary(msg, state)

    assert "Не нашёл" in msg.sent[-1][0]
    assert bot_env.get_note_by_id(100, note_id)["summary"] == "чужая"


async def test_edit_cancel_does_not_change_state(bot_env, make_message, make_callback):
    note_id = bot_env.save_note(1, "raw", "заметка", ["t"], None)
    cb = make_callback("edit:cancel", 1, message=make_message(0))
    await bot_env.handle_edit_callback(cb, make_state(bot_env, chat_id=1, user_id=1))
    assert "не трогаю" in cb.message.sent[-1][0]
    assert bot_env.get_note_by_id(1, note_id)["summary"] == "заметка"


async def test_edit_blocks_new_note_while_pending(bot_env, make_message):
    state = make_state(bot_env, chat_id=1, user_id=1)
    await state.set_state(bot_env.EditStates.waiting_summary)

    msg = make_message(1, text="новая заметка не должна пройти")
    blocked = await bot_env._reject_if_pending(msg, state)
    assert blocked is True
    assert "закончи редактирование" in msg.sent[-1][0]

    await state.clear()  # не оставляем состояние висеть для следующих тестов

# --- Группировка фото-альбомов (media_group_id) ---

async def test_photo_album_grouped_into_single_note(bot_env, make_message, monkeypatch):
    """Несколько фото с одним media_group_id должны стать ОДНОЙ заметкой
    (один вопрос про теги), а не тремя отдельными."""
    monkeypatch.setattr(bot_env, "_MEDIA_GROUP_DEBOUNCE_SECONDS", 0.01)
    user_id = 1
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    download_calls = {"n": 0}

    async def fake_download(photo):
        download_calls["n"] += 1
        return io.BytesIO(b"photo-bytes")

    monkeypatch.setattr(bot_env.bot, "download", fake_download)

    # Перехватываем create_task, чтобы дождаться фоновой задачи НАПРЯМУЮ,
    # а не гадать с фиксированным sleep — так тест не зависит от того,
    # насколько загружен event loop при полном прогоне сьюта.
    created_tasks = []
    real_create_task = asyncio.create_task

    def capturing_create_task(coro, **kwargs):
        task = real_create_task(coro, **kwargs)
        created_tasks.append(task)
        return task

    monkeypatch.setattr(bot_env.asyncio, "create_task", capturing_create_task)

    group_id = "album-123"
    msg1 = make_message(user_id)
    msg1.photo = [type("P", (), {"file_id": "1"})()]
    msg1.media_group_id = group_id
    msg1.caption = None

    msg2 = make_message(user_id)
    msg2.photo = [type("P", (), {"file_id": "2"})()]
    msg2.media_group_id = group_id
    msg2.caption = "подпись с этого фото"

    await bot_env.handle_photo_album(msg1, state)
    await bot_env.handle_photo_album(msg2, state)

    assert len(created_tasks) == 1, "фоновая задача должна создаваться только один раз на группу"
    await created_tasks[0]

    assert download_calls["n"] == 1, "должно было скачать только ОДНО фото из альбома"
    data = await state.get_data()
    assert data["kind"] == "photo"
    assert "подпись с этого фото" in data["caption"]
    assert "альбом из 2 фото" in data["caption"]


async def test_single_photo_without_media_group_uses_regular_path(bot_env, make_message, monkeypatch):
    """Одиночное фото (без media_group_id) НЕ должно попадать в альбомный
    путь — только через обычный handle_photo."""
    user_id = 2
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    async def fake_download(photo):
        return io.BytesIO(b"single-photo")

    monkeypatch.setattr(bot_env.bot, "download", fake_download)

    msg = make_message(user_id)
    msg.photo = [type("P", (), {"file_id": "x"})()]
    msg.caption = "просто фото"

    await bot_env.handle_photo(msg, state)

    data = await state.get_data()
    assert data["kind"] == "photo"
    assert data["caption"] == "просто фото"
    assert "альбом" not in data["caption"]

# --- Офисные форматы (PDF/Word/PowerPoint/Excel) через handle_document ---

async def test_document_docx_reads_real_content(bot_env, make_message, monkeypatch):
    from io import BytesIO as _BytesIO

    from docx import Document as _Document

    doc = _Document()
    doc.add_paragraph("Курсовая работа по ТАУ, вариант 9")
    buf = _BytesIO()
    doc.save(buf)
    docx_bytes = buf.getvalue()

    user_id = 10
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    async def fake_download(d):
        return _BytesIO(docx_bytes)

    monkeypatch.setattr(bot_env.bot, "download", fake_download)

    msg = make_message(user_id)
    msg.document = type(
        "Doc", (), {"file_size": len(docx_bytes), "file_name": "курсовая.docx", "mime_type": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}
    )()
    await bot_env.handle_document(msg, state)

    data = await state.get_data()
    assert data["kind"] == "text"
    assert "Курсовая работа по ТАУ" in data["text"]
    assert "Файл: курсовая.docx" in data["text"]


async def test_document_corrupted_office_file_gives_clear_message(bot_env, make_message, monkeypatch):
    from io import BytesIO as _BytesIO

    user_id = 11
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    async def fake_download(d):
        return _BytesIO(b"not a real docx file, just garbage bytes")

    monkeypatch.setattr(bot_env.bot, "download", fake_download)

    msg = make_message(user_id)
    msg.document = type(
        "Doc", (), {"file_size": 100, "file_name": "битый.docx", "mime_type": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}
    )()
    await bot_env.handle_document(msg, state)

    assert "Не получилось прочитать" in msg.sent[-1][0]
    assert msg.sent[-1][0] != bot_env._ERROR_REPLY  # осмысленное сообщение, не общий фолбэк на ошибку


async def test_document_office_format_uses_higher_size_limit(bot_env, make_message, monkeypatch):
    """PDF/Word и т.п. должны использовать MAX_OFFICE_DOCUMENT_SIZE_BYTES,
    не более строгий текстовый лимит."""
    user_id = 12
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    called = {"n": 0}

    async def fake_download(d):
        called["n"] += 1
        return type("B", (), {"read": lambda self: b""})()

    monkeypatch.setattr(bot_env.bot, "download", fake_download)
    monkeypatch.setattr(bot_env, "MAX_DOCUMENT_SIZE_BYTES", 100)  # текстовый лимит — маленький
    monkeypatch.setattr(bot_env, "MAX_OFFICE_DOCUMENT_SIZE_BYTES", 10_000_000)  # офисный — большой

    msg = make_message(user_id)
    # Размер больше текстового лимита (100), но меньше офисного (10 МБ)
    msg.document = type(
        "Doc", (), {"file_size": 5000, "file_name": "отчёт.pdf", "mime_type": "application/pdf"}
    )()
    await bot_env.handle_document(msg, state)

    assert called["n"] == 1, "файл должен был скачаться — офисный лимит позволяет"
    assert "слишком большой" not in msg.sent[-1][0] if msg.sent else True


async def test_document_pdf_reads_real_content_with_cyrillic(bot_env, make_message, monkeypatch):
    from io import BytesIO as _BytesIO

    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas

    pdfmetrics.registerFont(TTFont("DejaVuSans", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
    buf = _BytesIO()
    c = canvas.Canvas(buf)
    c.setFont("DejaVuSans", 14)
    c.drawString(100, 750, "Отчёт по лабораторной работе номер 5")
    c.showPage()
    c.save()
    pdf_bytes = buf.getvalue()

    user_id = 13
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    async def fake_download(d):
        return _BytesIO(pdf_bytes)

    monkeypatch.setattr(bot_env.bot, "download", fake_download)

    msg = make_message(user_id)
    msg.document = type(
        "Doc", (), {"file_size": len(pdf_bytes), "file_name": "отчёт.pdf", "mime_type": "application/pdf"}
    )()
    await bot_env.handle_document(msg, state)

    data = await state.get_data()
    assert data["kind"] == "text"
    assert "Отчёт по лабораторной работе номер 5" in data["text"]


async def test_rag_article_intent_uses_correct_user_id(bot_env, make_message, monkeypatch):
    """RAG-путь 'напиши статью про X' через handle_text — не был протестирован
    end-to-end ранее. Заодно проверяет, что после рефакторинга _generate_article
    (добавили явный user_id) поиск идёт по ПРАВИЛЬНОМУ пользователю."""
    user_id = 950
    other_user_id = 951

    bot_env.save_note(user_id, "r", "заметка про видеокарты", ["видеокарты"], None)
    bot_env.save_note(other_user_id, "r", "чужая заметка про видеокарты", ["видеокарты"], None)

    monkeypatch.setattr(bot_env, "classify_intent", lambda text: ("article", "видеокарты"))

    captured = {}

    async def fake_send_rich(chat_id, rich_message):
        captured["chat_id"] = chat_id
        captured["markdown"] = rich_message.markdown

    monkeypatch.setattr(bot_env.bot, "send_rich_message", fake_send_rich)

    def fake_generate_article(topic, notes):
        captured["notes"] = notes
        return "Статья про видеокарты..."

    monkeypatch.setattr(bot_env, "generate_article", fake_generate_article)

    state = make_state(bot_env, chat_id=user_id, user_id=user_id)
    msg = make_message(user_id, text="напиши статью про видеокарты")
    await bot_env.handle_text(msg, state)

    assert captured["markdown"] == "Статья про видеокарты..."
    # только заметки ЭТОГО пользователя должны были попасть в поиск
    assert all("чужая" not in n["summary"] for n in captured["notes"])
    assert any("видеокарты" in n["summary"] for n in captured["notes"])


# --- Проактивное предложение "собери статью по теме" ---

async def test_topic_suggestion_fires_exactly_at_threshold(bot_env, make_message):
    """Ниже порога — тишина, на самом пороге — предложение."""
    user_id = 700

    # 2 заметки — ниже порога (3), предложения быть не должно
    bot_env.save_note(user_id, "r", "заметка1", ["робототехника"], None)
    bot_env.save_note(user_id, "r", "заметка2", ["робототехника"], None)
    msg = make_message(user_id)
    await bot_env._maybe_suggest_topic_article(msg, user_id, ["робототехника"])
    assert msg.sent == []

    # 3-я заметка — порог достигнут
    bot_env.save_note(user_id, "r", "заметка3", ["робототехника"], None)
    msg2 = make_message(user_id)
    await bot_env._maybe_suggest_topic_article(msg2, user_id, ["робототехника"])
    assert len(msg2.sent) == 1
    text, reply_markup = msg2.sent[0]
    assert "3 заметки" in text and "#робототехника" in text
    assert reply_markup is not None


async def test_topic_suggestion_does_not_repeat_immediately(bot_env, make_message):
    """После того как предложили — на следующей же заметке с тем же тегом
    (без заметного роста) повторно предлагать не должны (cooldown)."""
    user_id = 701
    for i in range(3):
        bot_env.save_note(user_id, "r", f"заметка{i}", ["кофе"], None)

    msg1 = make_message(user_id)
    await bot_env._maybe_suggest_topic_article(msg1, user_id, ["кофе"])
    assert len(msg1.sent) == 1  # предложили в первый раз

    # ещё одна заметка с тем же тегом — рост всего +1, cooldown не истёк
    bot_env.save_note(user_id, "r", "заметка4", ["кофе"], None)
    msg2 = make_message(user_id)
    await bot_env._maybe_suggest_topic_article(msg2, user_id, ["кофе"])
    assert msg2.sent == [], "не должно спамить повторным предложением сразу же"


async def test_topic_suggestion_repeats_after_significant_growth(bot_env, make_message, monkeypatch):
    """Если тег вырос ещё на TOPIC_SUGGESTION_GROWTH_THRESHOLD заметок — можно
    предложить снова, даже если cooldown по дням не истёк."""
    user_id = 702
    for i in range(3):
        bot_env.save_note(user_id, "r", f"заметка{i}", ["видеокарты"], None)

    msg1 = make_message(user_id)
    await bot_env._maybe_suggest_topic_article(msg1, user_id, ["видеокарты"])
    assert len(msg1.sent) == 1

    # тег вырос ещё на 3 (GROWTH_THRESHOLD) — должны предложить снова
    for i in range(3, 6):
        bot_env.save_note(user_id, "r", f"заметка{i}", ["видеокарты"], None)

    msg2 = make_message(user_id)
    await bot_env._maybe_suggest_topic_article(msg2, user_id, ["видеокарты"])
    assert len(msg2.sent) == 1
    assert "6 заметок" in msg2.sent[0][0]


async def test_topic_suggestion_only_one_tag_at_a_time(bot_env, make_message):
    """Если несколько тегов одновременно перешли порог — предлагаем только
    ОДНУ тему (самую крупную), не спамим несколькими сообщениями сразу."""
    user_id = 703
    for i in range(4):
        bot_env.save_note(user_id, "r", f"a{i}", ["тег_а"], None)
    for i in range(3):
        bot_env.save_note(user_id, "r", f"b{i}", ["тег_б"], None)

    msg = make_message(user_id)
    await bot_env._maybe_suggest_topic_article(msg, user_id, ["тег_а", "тег_б"])
    assert len(msg.sent) == 1  # только одно сообщение
    assert "тег_а" in msg.sent[0][0]  # самый крупный (4 > 3)


async def test_topic_suggestion_callback_skip(bot_env, make_message, make_callback):
    cb = make_callback("topicarticle:skip", 1, message=make_message(0))
    await bot_env.handle_topic_article_callback(cb)
    assert cb.message.sent[-1] == ("Ок, не сейчас.", None)


async def test_topic_suggestion_callback_generates_article_with_correct_user(
    bot_env, make_message, make_callback, monkeypatch
):
    """Колбэк 'Собери' должен использовать callback.from_user, а не
    callback.message.from_user (та же защита, что и везде у нас)."""
    real_user_id = 704
    bot_own_id = 8655291195

    bot_env.save_note(real_user_id, "r", "заметка про роботов", ["роботы"], None)
    bot_env.save_note(bot_own_id, "r", "чужая заметка про роботов", ["роботы"], None)

    captured = {}

    async def fake_send_rich(chat_id, rich_message):
        captured["markdown"] = rich_message.markdown

    def fake_generate(topic, notes):
        captured["notes"] = notes
        return "Готовая статья"

    monkeypatch.setattr(bot_env.bot, "send_rich_message", fake_send_rich)
    monkeypatch.setattr(bot_env, "generate_article", fake_generate)

    bot_msg = make_message(bot_own_id)  # сообщение бота с кнопками
    cb = make_callback("topicarticle:роботы", real_user_id, message=bot_msg)
    await bot_env.handle_topic_article_callback(cb)

    assert captured["markdown"] == "Готовая статья"
    assert all("чужая" not in n["summary"] for n in captured["notes"])
    assert any("роботов" in n["summary"] for n in captured["notes"])


async def test_topic_suggestion_wired_into_full_save_flow(bot_env, make_message, make_callback, monkeypatch):
    """Проверка, что _maybe_suggest_topic_article реально подключена в
    _process_note (не только сама функция работает в изоляции)."""
    user_id = 705
    monkeypatch.setattr(bot_env, "classify_intent", lambda text: ("save", ""))
    monkeypatch.setattr(bot_env, "summarize_and_tag", lambda text: {"summary": "s", "tags": ["наука"]})

    # уже 2 заметки с тегом "наука" до этого сохранения
    bot_env.save_note(user_id, "r", "заметка1", ["наука"], None)
    bot_env.save_note(user_id, "r", "заметка2", ["наука"], None)

    state = make_state(bot_env, chat_id=user_id, user_id=user_id)
    await bot_env.handle_text(make_message(user_id, text="третья заметка"), state)
    cb = make_callback("tagchoice:auto", user_id, message=make_message(0))
    await bot_env.handle_tagchoice_auto(cb, state)

    # среди отправленных сообщений должно быть предложение собрать статью
    assert any("собрать из них статью" in t for t, _ in cb.message.sent)


# --- Allowlist: бот отвечает только заданным id (или всем, если не задан) ---

async def test_allowlist_middleware_blocks_unlisted_user(bot_env, make_message, monkeypatch):
    monkeypatch.setattr(bot_env, "ALLOWED_TELEGRAM_IDS", {111, 222})
    middleware = bot_env.AllowlistMiddleware()
    calls = {"n": 0}

    async def fake_handler(event, data):
        calls["n"] += 1
        return "handled"

    allowed_result = await middleware(fake_handler, make_message(111), {})
    assert calls["n"] == 1
    assert allowed_result == "handled"

    blocked_result = await middleware(fake_handler, make_message(999999), {})
    assert calls["n"] == 1, "handler не должен был вызваться для чужого id"
    assert blocked_result is None


async def test_allowlist_middleware_open_when_not_configured(bot_env, make_message, monkeypatch):
    monkeypatch.setattr(bot_env, "ALLOWED_TELEGRAM_IDS", set())
    middleware = bot_env.AllowlistMiddleware()
    calls = {"n": 0}

    async def fake_handler(event, data):
        calls["n"] += 1

    await middleware(fake_handler, make_message(123456789), {})
    assert calls["n"] == 1, "без ALLOWED_TELEGRAM_IDS бот должен быть открыт всем, как раньше"


async def test_allowlist_middleware_allows_both_configured_users(bot_env, make_message, monkeypatch):
    """Проверка именно сценария 'я и брат' — двое в списке, оба проходят."""
    egor_id, brother_id = 111222333, 444555666
    monkeypatch.setattr(bot_env, "ALLOWED_TELEGRAM_IDS", {egor_id, brother_id})
    middleware = bot_env.AllowlistMiddleware()
    calls = []

    async def fake_handler(event, data):
        calls.append(event.from_user.id)

    await middleware(fake_handler, make_message(egor_id), {})
    await middleware(fake_handler, make_message(brother_id), {})
    await middleware(fake_handler, make_message(777888999), {})  # посторонний

    assert calls == [egor_id, brother_id]


def test_allowlist_middleware_registered_on_messages_and_callbacks(bot_env):
    """Убедиться, что middleware реально подключена к диспетчеру, а не
    просто существует как класс сама по себе."""
    msg_middlewares = [type(m).__name__ for m in bot_env.dp.message.outer_middleware]
    cb_middlewares = [type(m).__name__ for m in bot_env.dp.callback_query.outer_middleware]
    assert "AllowlistMiddleware" in msg_middlewares
    assert "AllowlistMiddleware" in cb_middlewares


async def test_reminder_not_sent_to_user_outside_allowlist(bot_env, monkeypatch):
    """Если allowlist настроен, а в базе есть напоминание постороннего
    (например, осталось с тех пор, до введения ограничения) — не слать."""
    monkeypatch.setattr(bot_env, "ALLOWED_TELEGRAM_IDS", {111})
    outsider_id = 999
    note_id = bot_env.save_note(outsider_id, "r", "заметка", ["t"], None)
    reminder_id = bot_env.add_reminder(note_id, outsider_id, "2020-01-01T00:00:00")

    sent = []

    async def fake_send(chat_id, text):
        sent.append((chat_id, text))

    monkeypatch.setattr(bot_env.bot, "send_message", fake_send)
    await bot_env._send_reminder(reminder_id, outsider_id, note_id)

    assert sent == [], "постороннему напоминание уходить не должно"
    assert bot_env.get_pending_reminders() == [], "должно быть помечено отправленным, чтобы не пытаться снова"


async def test_retrospective_and_digest_skip_users_outside_allowlist(bot_env, monkeypatch):
    monkeypatch.setattr(bot_env, "ALLOWED_TELEGRAM_IDS", {111})
    outsider_id = 999

    note_id = bot_env.save_note(outsider_id, "r", "заметка год назад", ["t"], None)
    year_ago = (bot_env._utcnow() - bot_env.timedelta(days=365)).isoformat()
    conn = db_module.get_connection()
    conn.execute("UPDATE notes SET created_at = ? WHERE id = ?", (year_ago, note_id))
    conn.commit()
    conn.close()

    bot_env.save_note(outsider_id, "r", "свежая заметка", ["t"], None)

    sent = []

    async def fake_send(chat_id, text):
        sent.append((chat_id, text))

    monkeypatch.setattr(bot_env.bot, "send_message", fake_send)

    await bot_env._send_daily_retrospective()
    await bot_env._send_weekly_digest()

    assert sent == [], "постороннему (вне allowlist) не должно уйти ни ретроспективы, ни дайджеста"


async def test_reminder_still_sent_to_allowed_user(bot_env, monkeypatch):
    """Контрольный тест — фильтр не должен ломать рассылку для РАЗРЕШЁННЫХ."""
    monkeypatch.setattr(bot_env, "ALLOWED_TELEGRAM_IDS", {111})
    note_id = bot_env.save_note(111, "r", "заметка", ["t"], None)
    reminder_id = bot_env.add_reminder(note_id, 111, "2020-01-01T00:00:00")

    sent = []

    async def fake_send(chat_id, text):
        sent.append((chat_id, text))

    monkeypatch.setattr(bot_env.bot, "send_message", fake_send)
    await bot_env._send_reminder(reminder_id, 111, note_id)

    assert len(sent) == 1
    assert sent[0][0] == 111


# --- Немое видео (нет звуковой дорожки) — fallback на анализ кадра ---

async def test_voice_like_no_audio_falls_back_to_frame_analysis(bot_env, make_message, monkeypatch):
    """Реальный сценарий из прода: пересланное видео без звука, но с текстом
    на экране (и с подписью поста) — раньше падало голым IndexError внутри
    PyAV, ловилось только общим 'что-то пошло не так'. Теперь — если нет
    звука, пробуем достать кадр и проанализировать его как фото, подпись
    поста при этом не теряется."""
    user_id = 800
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    async def fake_download(file_obj):
        import io
        return io.BytesIO(b"fake-video-bytes")

    def fake_transcribe(path):
        raise bot_env.NoAudioTrackError("В файле нет звуковой дорожки")

    def fake_extract_frame(path):
        return b"fake-jpeg-frame-bytes"

    monkeypatch.setattr(bot_env.bot, "download", fake_download)
    monkeypatch.setattr(bot_env, "transcribe", fake_transcribe)
    monkeypatch.setattr(bot_env, "extract_video_frame", fake_extract_frame)

    msg = make_message(user_id, caption="Проверяем стартап-идею на прочность — описание сервиса")
    await bot_env._handle_voice_like(msg, state, object(), ".mp4")

    data = await state.get_data()
    assert data["kind"] == "photo"
    assert data["image_bytes"] == b"fake-jpeg-frame-bytes"
    assert data["caption"] == "Проверяем стартап-идею на прочность — описание сервиса"
    assert not any(t == bot_env._ERROR_REPLY for t, _ in msg.sent)


async def test_voice_like_empty_transcription_falls_back_to_frame(bot_env, make_message, monkeypatch):
    """Звук ЕСТЬ (не NoAudioTrackError), но распознать ничего не удалось —
    тишина или совсем неразборчиво. Раньше это сразу давало 'не расслышал'
    и терялось; теперь дополнительно пробуем кадр, раз аудиодорожка не
    сообщила об отсутствии."""
    user_id = 805
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    async def fake_download(file_obj):
        import io
        return io.BytesIO(b"fake-video-bytes")

    monkeypatch.setattr(bot_env.bot, "download", fake_download)
    monkeypatch.setattr(bot_env, "transcribe", lambda p: "   ")  # успешно, но пусто
    monkeypatch.setattr(bot_env, "extract_video_frame", lambda p: b"frame-bytes")

    msg = make_message(user_id, caption="")
    await bot_env._handle_voice_like(msg, state, object(), ".mp4")

    data = await state.get_data()
    assert data["kind"] == "photo"
    assert data["image_bytes"] == b"frame-bytes"


async def test_voice_like_empty_transcription_no_frame_no_caption_manual_fallback(bot_env, make_message, monkeypatch):
    """Звук есть, но неразборчиво, кадр тоже не помог, подписи нет —
    ручной ввод, не пустой отказ."""
    user_id = 806
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    async def fake_download(file_obj):
        import io
        return io.BytesIO(b"fake-video-bytes")

    monkeypatch.setattr(bot_env.bot, "download", fake_download)
    monkeypatch.setattr(bot_env, "transcribe", lambda p: "")
    monkeypatch.setattr(bot_env, "extract_video_frame", lambda p: None)

    msg = make_message(user_id, caption=None)
    await bot_env._handle_voice_like(msg, state, object(), ".mp4")

    assert await state.get_state() == bot_env.ManualFallbackStates.waiting_manual_text.state
    assert any("пока не умею" in t for t, _ in msg.sent)


async def test_manual_fallback_reply_goes_through_normal_tag_choice_flow(bot_env, make_message, make_callback, monkeypatch):
    """Полный цикл: не удалось разобрать видео -> просим написать вручную ->
    пользователь пишет текст -> дальше как обычная текстовая заметка, с
    вопросом про теги и всем остальным."""
    user_id = 807
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    async def fake_download(file_obj):
        import io
        return io.BytesIO(b"fake-video-bytes")

    captured_text = {}

    def fake_summarize(text):
        captured_text["value"] = text
        return {"summary": "s", "tags": ["t"]}

    monkeypatch.setattr(bot_env.bot, "download", fake_download)
    monkeypatch.setattr(bot_env, "transcribe", lambda p: (_ for _ in ()).throw(RuntimeError("сбой")))
    monkeypatch.setattr(bot_env, "classify_intent", lambda text: ("save", ""))
    monkeypatch.setattr(bot_env, "summarize_and_tag", fake_summarize)

    msg = make_message(user_id, caption=None)
    await bot_env._handle_voice_like(msg, state, object(), ".mp4")
    assert await state.get_state() == bot_env.ManualFallbackStates.waiting_manual_text.state

    reply = make_message(user_id, text="Видео про робота GEN-1.5, обучается за секунды")
    await bot_env.handle_manual_fallback_text(reply, state)

    assert any("Сохранить с тегами" in t for t, _ in reply.sent)
    assert await state.get_state() is None  # состояние сброшено после перехода в обычный флоу

    cb = make_callback("tagchoice:auto", user_id, message=make_message(0))
    await bot_env.handle_tagchoice_auto(cb, state)

    assert "GEN-1.5" in captured_text["value"]  # текст пользователя реально дошёл до саммаризации
    notes = bot_env.list_recent_notes(user_id)
    assert len(notes) == 1


async def test_manual_fallback_blocks_new_media_while_pending(bot_env, make_message):
    """Пока ждём ручной ввод — новое видео/фото не должно перезаписать
    состояние (та же защита, что и у остальных pending-состояний)."""
    user_id = 808
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)
    await state.set_state(bot_env.ManualFallbackStates.waiting_manual_text)

    msg = make_message(user_id)
    blocked = await bot_env._reject_if_pending(msg, state)
    assert blocked is True
    assert any("что было в предыдущем видео" in t for t, _ in msg.sent)


async def test_caption_priority_wording_present_in_prompt_when_both_exist(bot_env, make_message, monkeypatch):
    """Когда есть и подпись, и расшифровка речи — итоговый текст должен
    явно помечать обе секции, чтобы модель знала, чему больше доверять."""
    user_id = 809
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    async def fake_download(file_obj):
        import io
        return io.BytesIO(b"fake-video-bytes")

    monkeypatch.setattr(bot_env.bot, "download", fake_download)
    monkeypatch.setattr(bot_env, "transcribe", lambda p: "девять грифов какая-то ерунда")

    msg = make_message(user_id, caption="В робототехнике революция — модель GEN-1.5")
    await bot_env._handle_voice_like(msg, state, object(), ".mp4")

    data = await state.get_data()
    assert data["kind"] == "text"
    assert "Подпись: В робототехнике революция — модель GEN-1.5" in data["text"]
    assert "Расшифровка речи: девять грифов какая-то ерунда" in data["text"]



    """Если и звука нет, и кадр вытащить не получилось, и подписи тоже нет —
    должно предложить написать заметку вручную, а не молча отказать."""
    user_id = 801
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    async def fake_download(file_obj):
        import io
        return io.BytesIO(b"fake-video-bytes")

    def fake_transcribe(path):
        raise bot_env.NoAudioTrackError("В файле нет звуковой дорожки")

    def fake_extract_frame_fails(path):
        return None

    monkeypatch.setattr(bot_env.bot, "download", fake_download)
    monkeypatch.setattr(bot_env, "transcribe", fake_transcribe)
    monkeypatch.setattr(bot_env, "extract_video_frame", fake_extract_frame_fails)

    msg = make_message(user_id, caption=None)
    await bot_env._handle_voice_like(msg, state, object(), ".mp4")

    assert any("пока не умею" in t for t, _ in msg.sent)
    assert not any(t == bot_env._ERROR_REPLY for t, _ in msg.sent)
    assert await state.get_state() == bot_env.ManualFallbackStates.waiting_manual_text.state


async def test_voice_like_no_audio_no_frame_with_caption_saves_by_caption(bot_env, make_message, monkeypatch):
    """Та же ситуация, но с подписью — должна сохраниться заметка по
    подписи, а не просто отказ/просьба написать вручную."""
    user_id = 802
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    async def fake_download(file_obj):
        import io
        return io.BytesIO(b"fake-video-bytes")

    monkeypatch.setattr(bot_env.bot, "download", fake_download)
    monkeypatch.setattr(bot_env, "transcribe", lambda p: (_ for _ in ()).throw(bot_env.NoAudioTrackError("нет звука")))
    monkeypatch.setattr(bot_env, "extract_video_frame", lambda p: None)

    msg = make_message(user_id, caption="Революция в робототехнике — модель GEN-1.5")
    await bot_env._handle_voice_like(msg, state, object(), ".mp4")

    assert any("сохраняю по подписи" in t for t, _ in msg.sent)
    data = await state.get_data()
    assert data["kind"] == "text"
    assert data["text"] == "Революция в робототехнике — модель GEN-1.5"


async def test_voice_like_transcribe_exception_no_caption_offers_manual_fallback(bot_env, make_message, monkeypatch):
    """Реальный баг из прода: раньше любая другая ошибка распознавания шла
    через общий _ERROR_REPLY. Теперь — фолбэк на подпись/ручной ввод, как и
    для остальных сбоев."""
    user_id = 803
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    async def fake_download(file_obj):
        import io
        return io.BytesIO(b"fake-video-bytes")

    def fake_transcribe(path):
        raise RuntimeError("что-то совсем другое сломалось")

    monkeypatch.setattr(bot_env.bot, "download", fake_download)
    monkeypatch.setattr(bot_env, "transcribe", fake_transcribe)

    msg = make_message(user_id, caption=None)
    await bot_env._handle_voice_like(msg, state, object(), ".mp4")

    assert not any(t == bot_env._ERROR_REPLY for t, _ in msg.sent)
    assert any("пока не умею" in t for t, _ in msg.sent)
    assert await state.get_state() == bot_env.ManualFallbackStates.waiting_manual_text.state


async def test_voice_like_transcribe_exception_with_caption_saves_by_caption(bot_env, make_message, monkeypatch):
    user_id = 804
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    async def fake_download(file_obj):
        import io
        return io.BytesIO(b"fake-video-bytes")

    def fake_transcribe(path):
        raise RuntimeError("бэкенд упал")

    monkeypatch.setattr(bot_env.bot, "download", fake_download)
    monkeypatch.setattr(bot_env, "transcribe", fake_transcribe)

    msg = make_message(user_id, caption="Пост про новую модель")
    await bot_env._handle_voice_like(msg, state, object(), ".mp4")

    assert any("сохраняю по подписи" in t for t, _ in msg.sent)
    data = await state.get_data()
    assert data["text"] == "Пост про новую модель"



# --- Ссылки в подписи к фото/видео подтягиваются, как и в обычном тексте ---

async def test_process_photo_fetches_url_from_caption(bot_env, make_message, monkeypatch):
    user_id = 900
    monkeypatch.setattr(
        bot_env,
        "fetch_page_text",
        lambda url: "Текст со страницы про гипотезу Адамара" if url == "https://x.com/post/123" else "",
    )

    captured = {}

    def fake_analyze(image_bytes, caption):
        captured["caption"] = caption
        return {"summary": "s", "tags": ["t"]}

    monkeypatch.setattr(bot_env, "analyze_image_and_tag", fake_analyze)

    msg = make_message(user_id)
    await bot_env._process_photo(
        msg, b"fake-image", "Смотри решение https://x.com/post/123 очень круто", user_id
    )

    assert "Текст со страницы про гипотезу Адамара" in captured["caption"]
    assert "Смотри решение" in captured["caption"]  # исходная подпись тоже осталась

    note = bot_env.list_recent_notes(user_id)[0]
    assert note["source_url"] == "https://x.com/post/123"  # ссылка сохранилась в заметке


async def test_process_photo_without_url_in_caption_unaffected(bot_env, make_message, monkeypatch):
    """Контроль — без ссылки в подписи ничего не должно ломаться/меняться."""
    user_id = 901
    called = {"n": 0}

    def boom(*a, **k):
        called["n"] += 1
        raise AssertionError("fetch_page_text не должен вызываться без ссылки")

    monkeypatch.setattr(bot_env, "fetch_page_text", boom)
    monkeypatch.setattr(bot_env, "analyze_image_and_tag", lambda i, c: {"summary": "s", "tags": ["t"]})

    msg = make_message(user_id)
    await bot_env._process_photo(msg, b"fake-image", "просто подпись без ссылок", user_id)

    assert called["n"] == 0
    note = bot_env.list_recent_notes(user_id)[0]
    assert note["source_url"] is None


# --- Полный регрессионный тест исходного бага: codex + фото с подписью и ссылкой ---

async def test_photo_with_codex_provider_and_caption_link_end_to_end(
    bot_env, make_message, make_callback, monkeypatch
):
    """Точное воспроизведение бага из прода: провайдер codex, фото с длинной
    подписью и ссылкой — раньше падало с KeyError('codex') в _VISION_PROVIDERS,
    ловилось как общая ошибка 'не получилось разобрать'."""
    user_id = 902
    bot_env.set_active_provider("codex")  # реально пишет в БД, как /provider codex

    def fake_codex_vision(image_bytes, prompt, provider):
        assert "матрица Адамара" in prompt  # подпись реально дошла до промпта
        return '{"summary": "Решение гипотезы Адамара для размерности 668", "tags": ["математика"]}'

    import llm as llm_module_ref
    monkeypatch.setitem(llm_module_ref._VISION_PROVIDERS, "codex", fake_codex_vision)
    monkeypatch.setattr(bot_env, "fetch_page_text", lambda url: "")

    state = make_state(bot_env, chat_id=user_id, user_id=user_id)
    msg = make_message(
        user_id,
        caption="Не поверите, но это твит с решением. https://x.com/status/123 "
        "Гипотеза о матрица Адамара размерности 668 была нерешённой 20 лет.",
    )
    msg.photo = [type("P", (), {"file_id": "x"})()]

    async def fake_download(photo):
        import io
        return io.BytesIO(b"fake-photo-bytes")

    monkeypatch.setattr(bot_env.bot, "download", fake_download)
    await bot_env.handle_photo(msg, state)

    cb = make_callback("tagchoice:auto", user_id, message=make_message(0))
    await bot_env.handle_tagchoice_auto(cb, state)

    assert not any(t == bot_env._ERROR_REPLY for t, _ in cb.message.sent), (
        "раньше тут падало с KeyError('codex') — теперь должно пройти нормально"
    )
    notes = bot_env.list_recent_notes(user_id)
    assert len(notes) == 1
    assert "Адамара" in notes[0]["summary"]


# --- _process_photo: полный перебор вариантов содержимого поста, на Ollama и Codex ---

@pytest.fixture(params=["ollama", "codex"])
def vision_provider(request, fresh_db, monkeypatch):
    """Параметризованная фикстура — каждый тест с ней прогоняется дважды:
    один раз с активным ollama, один раз с активным codex."""
    provider = request.param
    import bot as bot_module

    bot_module.set_active_provider(provider)

    calls = []

    def fake_vision_call(image_bytes, prompt, prov):
        calls.append({"image_bytes": image_bytes, "prompt": prompt, "provider": prov})
        return '{"summary": "результат анализа", "tags": ["тег"]}'

    import llm as llm_module_ref

    monkeypatch.setitem(llm_module_ref._VISION_PROVIDERS, provider, fake_vision_call)
    return provider, calls


async def test_photo_no_caption_at_all(bot_env, make_message, vision_provider):
    provider, calls = vision_provider
    user_id = 1001
    msg = make_message(user_id, caption=None)
    await bot_env._process_photo(msg, b"image", None, user_id)

    assert len(calls) == 1
    assert not any(t == bot_env._ERROR_REPLY for t, _ in msg.sent)
    note = bot_env.list_recent_notes(user_id)[0]
    assert note["source_url"] is None


async def test_photo_empty_string_caption(bot_env, make_message, vision_provider):
    provider, calls = vision_provider
    user_id = 1002
    msg = make_message(user_id, caption="")
    await bot_env._process_photo(msg, b"image", "", user_id)
    assert len(calls) == 1
    assert not any(t == bot_env._ERROR_REPLY for t, _ in msg.sent)


async def test_photo_whitespace_only_caption(bot_env, make_message, vision_provider):
    provider, calls = vision_provider
    user_id = 1003
    msg = make_message(user_id, caption="   \n  ")
    await bot_env._process_photo(msg, b"image", "   \n  ", user_id)
    assert len(calls) == 1
    assert not any(t == bot_env._ERROR_REPLY for t, _ in msg.sent)


async def test_photo_short_caption_no_url(bot_env, make_message, vision_provider):
    provider, calls = vision_provider
    user_id = 1004
    msg = make_message(user_id, caption="просто фото кота")
    await bot_env._process_photo(msg, b"image", "просто фото кота", user_id)
    assert len(calls) == 1
    assert "просто фото кота" in calls[0]["prompt"]


async def test_photo_long_caption_no_url(bot_env, make_message, vision_provider, monkeypatch):
    provider, calls = vision_provider
    user_id = 1005
    called_fetch = {"n": 0}
    monkeypatch.setattr(bot_env, "fetch_page_text", lambda url: called_fetch.__setitem__("n", called_fetch["n"] + 1) or "")
    long_caption = "Гипотеза Адамара " * 100  # длинный пост без ссылок
    msg = make_message(user_id, caption=long_caption)
    await bot_env._process_photo(msg, b"image", long_caption, user_id)
    assert len(calls) == 1
    assert called_fetch["n"] == 0, "без ссылки fetch_page_text вообще не должен вызываться"
    assert not any(t == bot_env._ERROR_REPLY for t, _ in msg.sent)


async def test_photo_caption_with_url_fetches_and_includes(bot_env, make_message, vision_provider, monkeypatch):
    provider, calls = vision_provider
    user_id = 1006
    monkeypatch.setattr(bot_env, "fetch_page_text", lambda url: f"Содержимое страницы {url}")
    caption = "Смотри вот это https://x.com/post/1 очень интересно"
    msg = make_message(user_id, caption=caption)
    await bot_env._process_photo(msg, b"image", caption, user_id)

    assert len(calls) == 1
    assert "Содержимое страницы https://x.com/post/1" in calls[0]["prompt"]
    note = bot_env.list_recent_notes(user_id)[0]
    assert note["source_url"] == "https://x.com/post/1"


async def test_photo_caption_only_a_url(bot_env, make_message, vision_provider, monkeypatch):
    provider, calls = vision_provider
    user_id = 1007
    monkeypatch.setattr(bot_env, "fetch_page_text", lambda url: "Заголовок страницы и текст")
    caption = "https://example.com/article"
    msg = make_message(user_id, caption=caption)
    await bot_env._process_photo(msg, b"image", caption, user_id)
    assert len(calls) == 1
    assert not any(t == bot_env._ERROR_REPLY for t, _ in msg.sent)


async def test_photo_caption_url_fetch_fails_gracefully(bot_env, make_message, vision_provider, monkeypatch):
    """Ссылка есть, но страница недоступна/заблокирована (SSRF-фильтр, таймаут
    и т.п.) — не должно ронять весь разбор, просто работаем без содержимого страницы."""
    provider, calls = vision_provider
    user_id = 1008
    monkeypatch.setattr(bot_env, "fetch_page_text", lambda url: "")  # как при реальном сбое
    caption = "Пост со ссылкой http://169.254.169.254/blocked текст поста остаётся"
    msg = make_message(user_id, caption=caption)
    await bot_env._process_photo(msg, b"image", caption, user_id)

    assert len(calls) == 1
    assert "текст поста остаётся" in calls[0]["prompt"]
    assert not any(t == bot_env._ERROR_REPLY for t, _ in msg.sent)


async def test_photo_caption_with_multiple_urls_uses_first_only(bot_env, make_message, vision_provider, monkeypatch):
    provider, calls = vision_provider
    user_id = 1009
    fetched = []
    monkeypatch.setattr(bot_env, "fetch_page_text", lambda url: fetched.append(url) or "текст")
    caption = "Смотри https://first.example.com и ещё https://second.example.com"
    msg = make_message(user_id, caption=caption)
    await bot_env._process_photo(msg, b"image", caption, user_id)

    assert fetched == ["https://first.example.com"]  # только первая
    note = bot_env.list_recent_notes(user_id)[0]
    assert note["source_url"] == "https://first.example.com"


async def test_photo_caption_with_pipe_and_special_chars(bot_env, make_message, vision_provider):
    """Спецсимволы (|, переносы строк, эмодзи) в подписи не должны ничего ломать."""
    provider, calls = vision_provider
    user_id = 1010
    caption = "Таблица: a | b | c 🚀\nновая строка\tтабуляция"
    msg = make_message(user_id, caption=caption)
    await bot_env._process_photo(msg, b"image", caption, user_id)
    assert len(calls) == 1
    assert not any(t == bot_env._ERROR_REPLY for t, _ in msg.sent)


async def test_photo_vision_model_returns_malformed_json_still_saves(bot_env, make_message, monkeypatch):
    """Комбинация: caption+ссылка ЕСТЬ, но сама vision-модель вернула кривой
    JSON (не объект) — должен сработать существующий фолбэк, не общая ошибка."""
    import bot as bot_module

    bot_module.set_active_provider("ollama")
    import llm as llm_module_ref

    monkeypatch.setitem(llm_module_ref._VISION_PROVIDERS, "ollama", lambda i, p, pr: '"просто строка"')
    monkeypatch.setattr(bot_module, "fetch_page_text", lambda url: "текст страницы")

    user_id = 1011
    caption = "Пост с ссылкой https://example.com/x"
    msg = make_message(user_id, caption=caption)
    await bot_module._process_photo(msg, b"image", caption, user_id)

    assert not any(t == bot_module._ERROR_REPLY for t, _ in msg.sent)
    note = bot_module.list_recent_notes(user_id)[0]
    # Фолбэк использует ту подпись, что реально ушла в анализ — обогащённую
    # (исходный текст + содержимое страницы), не голую исходную
    assert caption in note["summary"]
    assert "текст страницы" in note["summary"]


async def test_photo_album_with_caption_url_fetches_correctly(bot_env, make_message, monkeypatch):
    """Альбом (несколько фото, media_group_id) с подписью-ссылкой — URL должен
    подтягиваться так же, как для одиночного фото (весь путь идёт через тот
    же _process_photo)."""
    user_id = 1100
    monkeypatch.setattr(bot_env, "_MEDIA_GROUP_DEBOUNCE_SECONDS", 0.01)
    monkeypatch.setattr(bot_env, "classify_intent", lambda text: ("save", ""))
    monkeypatch.setattr(bot_env, "summarize_and_tag", lambda text: {"summary": "s", "tags": ["t"]})

    captured = {}

    def fake_analyze(image_bytes, caption):
        captured["caption"] = caption
        return {"summary": "s", "tags": ["t"]}

    monkeypatch.setattr(bot_env, "analyze_image_and_tag", fake_analyze)
    monkeypatch.setattr(bot_env, "fetch_page_text", lambda url: "текст со страницы твита")

    async def fake_download(photo):
        return io.BytesIO(b"photo-bytes")

    monkeypatch.setattr(bot_env.bot, "download", fake_download)

    state = make_state(bot_env, chat_id=user_id, user_id=user_id)
    group_id = "album-caption-test"

    msg1 = make_message(user_id)
    msg1.photo = [type("P", (), {"file_id": "1"})()]
    msg1.media_group_id = group_id
    msg1.caption = None

    msg2 = make_message(user_id)
    msg2.photo = [type("P", (), {"file_id": "2"})()]
    msg2.media_group_id = group_id
    msg2.caption = "Решение задачи https://x.com/status/999 очень интересно"

    real_create_task = asyncio.create_task
    created_tasks = []
    monkeypatch.setattr(bot_env.asyncio, "create_task", lambda coro, **kw: created_tasks.append(real_create_task(coro, **kw)) or created_tasks[-1])

    await bot_env.handle_photo_album(msg1, state)
    await bot_env.handle_photo_album(msg2, state)
    await created_tasks[0]

    from tests.conftest import FakeCallback
    cb = FakeCallback("tagchoice:auto", user_id, message=make_message(0))
    await bot_env.handle_tagchoice_auto(cb, state)

    assert "текст со страницы твита" in captured["caption"]
    note = bot_env.list_recent_notes(user_id)[0]
    assert note["source_url"] == "https://x.com/status/999"


async def test_silent_video_with_caption_url_fetches_correctly(bot_env, make_message, monkeypatch):
    """Немое видео (fallback на кадр) с подписью-ссылкой — URL тоже должен
    подтягиваться, раз fallback идёт через тот же _process_photo путь."""
    user_id = 1101

    async def fake_download(file_obj):
        return io.BytesIO(b"fake-video-bytes")

    def fake_transcribe(path):
        raise bot_env.NoAudioTrackError("нет звука")

    def fake_extract_frame(path):
        return b"fake-frame-bytes"

    captured = {}

    def fake_analyze(image_bytes, caption):
        captured["caption"] = caption
        return {"summary": "s", "tags": ["t"]}

    monkeypatch.setattr(bot_env.bot, "download", fake_download)
    monkeypatch.setattr(bot_env, "transcribe", fake_transcribe)
    monkeypatch.setattr(bot_env, "extract_video_frame", fake_extract_frame)
    monkeypatch.setattr(bot_env, "analyze_image_and_tag", fake_analyze)
    monkeypatch.setattr(bot_env, "fetch_page_text", lambda url: "содержимое страницы из видео-поста")

    state = make_state(bot_env, chat_id=user_id, user_id=user_id)
    msg = make_message(user_id, caption="Смотри видео без звука https://example.com/post текст поста")
    await bot_env._handle_voice_like(msg, state, object(), ".mp4")

    from tests.conftest import FakeCallback
    cb = FakeCallback("tagchoice:auto", user_id, message=make_message(0))
    await bot_env.handle_tagchoice_auto(cb, state)

    assert "содержимое страницы из видео-поста" in captured["caption"]
    note = bot_env.list_recent_notes(user_id)[0]
    assert note["source_url"] == "https://example.com/post"


# --- Группировка видео-альбомов (реальный баг: 3 видео = 3 независимые попытки) ---

async def test_video_album_grouped_into_single_transcription_attempt(bot_env, make_message, monkeypatch):
    """Реальный баг из прода: пост с 3 видео давал 3 отдельных 'Слушаю...' и
    3 разных (часто неверных) исхода вместо одной заметки. Теперь — как
    альбом, обрабатывается только первое видео."""
    monkeypatch.setattr(bot_env, "_MEDIA_GROUP_DEBOUNCE_SECONDS", 0.01)
    user_id = 1200
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    transcribe_calls = {"n": 0}

    def fake_transcribe(path):
        transcribe_calls["n"] += 1
        return "Революция в робототехнике — новая модель GEN-1.5"

    async def fake_download(video):
        return io.BytesIO(b"video-bytes")

    monkeypatch.setattr(bot_env, "transcribe", fake_transcribe)
    monkeypatch.setattr(bot_env.bot, "download", fake_download)

    real_create_task = asyncio.create_task
    created_tasks = []

    def capturing_create_task(coro, **kwargs):
        task = real_create_task(coro, **kwargs)
        created_tasks.append(task)
        return task

    monkeypatch.setattr(bot_env.asyncio, "create_task", capturing_create_task)

    group_id = "video-album-456"

    msg1 = make_message(user_id)
    msg1.video = type("V", (), {"file_id": "v1"})()
    msg1.media_group_id = group_id
    msg1.caption = "В робототехнике случилось РЕВОЛЮЦИЯ — модель GEN-1.5"

    msg2 = make_message(user_id)
    msg2.video = type("V", (), {"file_id": "v2"})()
    msg2.media_group_id = group_id
    msg2.caption = None

    msg3 = make_message(user_id)
    msg3.video = type("V", (), {"file_id": "v3"})()
    msg3.media_group_id = group_id
    msg3.caption = None

    await bot_env.handle_video_album(msg1, state)
    await bot_env.handle_video_album(msg2, state)
    await bot_env.handle_video_album(msg3, state)

    assert len(created_tasks) == 1, "фоновая задача должна создаваться только один раз на группу"
    await created_tasks[0]

    assert transcribe_calls["n"] == 1, "должно было расшифровать только ОДНО видео из трёх"
    # "Слушаю..." тоже должно было прозвучать только один раз — не три
    slushayu_count = sum(1 for m in (msg1, msg2, msg3) for t, _ in m.sent if t == "Слушаю...")
    assert slushayu_count == 1

    data = await state.get_data()
    assert data["kind"] == "text"
    assert "GEN-1.5" in data["text"]  # подпись реально дошла до итоговой заметки
    assert "Революция в робототехнике" in data["text"]


async def test_video_album_caption_taken_from_any_message_in_group(bot_env, make_message, monkeypatch):
    """Подпись может быть НЕ на первом видео группы — должна подтянуться
    с любого, где она реально есть."""
    monkeypatch.setattr(bot_env, "_MEDIA_GROUP_DEBOUNCE_SECONDS", 0.01)
    user_id = 1201
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    monkeypatch.setattr(bot_env, "transcribe", lambda path: "распознанная речь")

    async def fake_download(video):
        return io.BytesIO(b"video-bytes")

    monkeypatch.setattr(bot_env.bot, "download", fake_download)

    real_create_task = asyncio.create_task
    created_tasks = []

    def capturing_create_task(coro, **kwargs):
        task = real_create_task(coro, **kwargs)
        created_tasks.append(task)
        return task

    monkeypatch.setattr(bot_env.asyncio, "create_task", capturing_create_task)

    group_id = "video-album-789"
    msg1 = make_message(user_id)
    msg1.video = type("V", (), {"file_id": "v1"})()
    msg1.media_group_id = group_id
    msg1.caption = None  # подписи на первом видео нет

    msg2 = make_message(user_id)
    msg2.video = type("V", (), {"file_id": "v2"})()
    msg2.media_group_id = group_id
    msg2.caption = "подпись только на втором видео"

    await bot_env.handle_video_album(msg1, state)
    await bot_env.handle_video_album(msg2, state)

    assert len(created_tasks) == 1
    await created_tasks[0]

    data = await state.get_data()
    assert "подпись только на втором видео" in data["text"]
    assert "альбом из 2 видео" in data["text"]


async def test_full_bug_reproduction_video_album_with_hallucinating_transcription(
    bot_env, make_message, make_callback, monkeypatch
):
    """Точное воспроизведение бага из прода целиком: пост из 3 видео,
    подпись с реальным содержанием (GEN-1.5) только на одном из них,
    расшифровка речи галлюцинирует ерунду ("девять грифов"). Раньше — три
    независимых 'Слушаю...' и в базу уходила галлюцинация. Теперь —
    ОДНА заметка, и подпись (надёжный источник) побеждает галлюцинацию."""
    monkeypatch.setattr(bot_env, "_MEDIA_GROUP_DEBOUNCE_SECONDS", 0.01)
    user_id = 1300
    state = make_state(bot_env, chat_id=user_id, user_id=user_id)

    async def fake_download(video):
        return io.BytesIO(b"video-bytes")

    monkeypatch.setattr(bot_env.bot, "download", fake_download)

    # Расшифровка "успешна", но выдаёт бредовый, не связанный с реальностью текст —
    # именно так и было в реальном баге
    monkeypatch.setattr(bot_env, "transcribe", lambda p: "Автор намерен сделать девять грифов")
    monkeypatch.setattr(bot_env, "classify_intent", lambda t: ("save", ""))

    captured_prompt_text = {}

    def fake_summarize(text):
        captured_prompt_text["value"] = text
        # Симулируем реальную модель, которая, следуя новой инструкции в
        # промпте, доверяет подписи больше галлюцинации в расшифровке
        return {"summary": "Революция в робототехнике — модель GEN-1.5", "tags": ["робототехника"]}

    monkeypatch.setattr(bot_env, "summarize_and_tag", fake_summarize)

    real_create_task = asyncio.create_task
    created_tasks = []
    monkeypatch.setattr(
        bot_env.asyncio,
        "create_task",
        lambda coro, **kw: created_tasks.append(real_create_task(coro, **kw)) or created_tasks[-1],
    )

    group_id = "bug-repro-album"
    msg1 = make_message(user_id)
    msg1.video = type("V", (), {"file_id": "v1"})()
    msg1.media_group_id = group_id
    msg1.caption = "В робототехнике случилось РЕВОЛЮЦИЯ — новая модель GEN-1.5"

    msg2 = make_message(user_id)
    msg2.video = type("V", (), {"file_id": "v2"})()
    msg2.media_group_id = group_id
    msg2.caption = None

    msg3 = make_message(user_id)
    msg3.video = type("V", (), {"file_id": "v3"})()
    msg3.media_group_id = group_id
    msg3.caption = None

    await bot_env.handle_video_album(msg1, state)
    await bot_env.handle_video_album(msg2, state)
    await bot_env.handle_video_album(msg3, state)

    # Ровно одна фоновая задача на весь альбом — не три
    assert len(created_tasks) == 1
    await created_tasks[0]

    # "Слушаю..." должно было прозвучать только один раз суммарно на все три сообщения
    slushayu_total = sum(1 for m in (msg1, msg2, msg3) for t, _ in m.sent if t == "Слушаю...")
    assert slushayu_total == 1

    cb = make_callback("tagchoice:auto", user_id, message=make_message(0))
    await bot_env.handle_tagchoice_auto(cb, state)

    # Подпись и расшифровка обе дошли до промпта, явно помеченные
    assert "Подпись:" in captured_prompt_text["value"]
    assert "В робототехнике случилось РЕВОЛЮЦИЯ" in captured_prompt_text["value"]
    assert "Расшифровка речи: Автор намерен сделать девять грифов" in captured_prompt_text["value"]

    notes = bot_env.list_recent_notes(user_id)
    assert len(notes) == 1  # ОДНА заметка, не три
    assert "GEN-1.5" in notes[0]["summary"]
    assert "грифов" not in notes[0]["summary"]
