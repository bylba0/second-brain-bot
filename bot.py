import asyncio
import logging
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from aiogram import Bot, BaseMiddleware, Dispatcher, F
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import (
    BotCommand,
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputRichMessage,
    Message,
)
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger

from config import (
    ADMIN_TELEGRAM_ID,
    ALLOWED_TELEGRAM_IDS,
    DB_PATH,
    MAX_DOCUMENT_SIZE_BYTES,
    MAX_OFFICE_DOCUMENT_SIZE_BYTES,
    SEARCH_TOP_K,
    TELEGRAM_BOT_TOKEN,
)
from content import OFFICE_EXTENSIONS, extract_file_text, extract_url, extract_video_frame, fetch_page_text
from db import (
    add_reminder,
    count_notes,
    delete_note,
    get_all_notes,
    get_all_tags,
    get_all_user_ids,
    get_last_topic_suggestion,
    get_note_by_id,
    get_notes_from_date,
    get_notes_since,
    get_pending_reminders,
    get_tag_note_count,
    init_db,
    list_recent_notes,
    mark_reminder_sent,
    record_topic_suggestion,
    save_note,
    search_notes,
    update_note_summary,
    update_note_tags,
)
from llm import (
    analyze_image_and_tag,
    answer_from_notes,
    available_providers,
    classify_intent,
    generate_article,
    get_active_provider,
    set_active_provider,
    summarize_and_tag,
)
from stt import NoAudioTrackError, transcribe

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

bot = Bot(token=TELEGRAM_BOT_TOKEN)
dp = Dispatcher()  # хранилище FSM (для диалогов /search и выбора тегов) — в памяти процесса


class AllowlistMiddleware(BaseMiddleware):
    """Если ALLOWED_TELEGRAM_IDS задан в .env — бот молча игнорирует
    сообщения и нажатия кнопок от кого угодно, кроме перечисленных id.
    Именно молча (не пишем "доступ запрещён") — иначе случайный человек,
    нашедший бота, поймёт, что он вообще что-то делает и на что-то
    реагирует, и может начать пробовать дальше. Если ALLOWED_TELEGRAM_IDS
    пуст (не задан) — бот открыт всем, как и было по умолчанию раньше.
    """

    async def __call__(self, handler, event, data):
        if not ALLOWED_TELEGRAM_IDS:
            return await handler(event, data)

        user = event.from_user
        if user is None or user.id not in ALLOWED_TELEGRAM_IDS:
            return None

        return await handler(event, data)


dp.message.outer_middleware(AllowlistMiddleware())
dp.callback_query.outer_middleware(AllowlistMiddleware())

# Планировщик — для напоминаний, утренней ретроспективы и еженедельного дайджеста.
# timezone на самом планировщике НЕ наследуется триггерами автоматически (проверено) —
# каждому CronTrigger ниже нужно передавать timezone явно.
scheduler = AsyncIOScheduler(timezone="Europe/Moscow")
_MOSCOW_TZ = "Europe/Moscow"

# Проактивное предложение "собери статью по теме X" — после какого числа
# заметок с одним тегом предлагать, и как часто не повторяться по одному
# и тому же тегу (либо прошло много дней, либо тег заметно вырос — что
# наступит раньше)
TOPIC_SUGGESTION_THRESHOLD = 3
TOPIC_SUGGESTION_COOLDOWN_DAYS = 30
TOPIC_SUGGESTION_GROWTH_THRESHOLD = 3


def _utcnow() -> datetime:
    """datetime.utcnow() устарел в новых версиях Python — тот же результат
    (наивный UTC datetime, той же конвенции, что и created_at в БД) без
    deprecation warning."""
    return datetime.now(timezone.utc).replace(tzinfo=None)

# Показывается пользователю, когда фоновая обработка (LLM/vision/распознавание
# речи) падает с ошибкой — чтобы сообщение не зависало молча навсегда.
_ERROR_REPLY = (
    "Не получилось разобрать — что-то пошло не так на бэкенде "
    "(подробности в логах бота). Попробуй ещё раз чуть позже."
)


class SearchStates(StatesGroup):
    waiting_query = State()


class NoteStates(StatesGroup):
    waiting_custom_tag = State()


class EditStates(StatesGroup):
    waiting_summary = State()
    waiting_tags = State()


class ManualFallbackStates(StatesGroup):
    waiting_manual_text = State()


def _is_admin(user_id: int) -> bool:
    return ADMIN_TELEGRAM_ID is None or user_id == ADMIN_TELEGRAM_ID


async def _reject_if_pending(message: Message, state: FSMContext) -> bool:
    """Если пользователь ещё не ответил на предыдущий вопрос (тег или поисковый
    запрос) и присылает что-то другое (фото/голос/видео) — не даём начать новую
    заметку поверх, иначе предыдущая тихо потеряется. True — сообщение обработано
    здесь, дальше идти не нужно.
    """
    current = await state.get_state()
    if current == NoteStates.waiting_custom_tag.state:
        await message.answer(
            "Сначала ответь на предыдущий вопрос — напиши тег для той заметки "
            "(или /cancel, чтобы отменить её)."
        )
        return True
    if current == SearchStates.waiting_query.state:
        await message.answer("Сначала напиши, что искать (или /cancel, чтобы отменить поиск).")
        return True
    if current in (EditStates.waiting_summary.state, EditStates.waiting_tags.state):
        await message.answer(
            "Сначала закончи редактирование заметки (или /cancel, чтобы отменить)."
        )
        return True
    if current == ManualFallbackStates.waiting_manual_text.state:
        await message.answer(
            "Сначала напиши, что было в предыдущем видео/голосовом (или /cancel, чтобы отменить)."
        )
        return True
    return False


@dp.message(Command("cancel"))
async def cmd_cancel(message: Message, state: FSMContext) -> None:
    current = await state.get_state()
    if current is None:
        await message.answer("Нечего отменять.")
        return
    await state.clear()
    await message.answer("Отменил.")


async def _run_blocking(func, *args):
    """Выполнить синхронную (блокирующую) функцию в отдельном потоке.
    Без этого долгая генерация — особенно через Ollama на CPU, где саммаризация
    или распознавание речи может занимать десятки секунд — подвешивает весь
    event loop бота: он не может ни ответить на другие сообщения, ни держать
    соединение с Telegram (таймауты).
    """
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, func, *args)


async def _download_to_temp(file_obj, suffix: str) -> str:
    """Скачать вложение (голосовое/видео) из Telegram во временный файл, вернуть путь."""
    bio = await bot.download(file_obj)
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(bio.read())
        return tmp.name


def _parse_custom_tags(raw_text: str) -> list[str]:
    """Один или несколько тегов через запятую. Есть # (один или несколько) или нет — неважно."""
    tags = []
    for part in raw_text.split(","):
        tag = part.strip().lstrip("#").strip()
        if tag:
            tags.append(tag)
    return tags


@dp.message(Command("start"))
async def cmd_start(message: Message) -> None:
    await message.answer(
        "Привет! Я твой второй мозг.\n\n"
        "Перешли мне текст, ссылку, фото (с подписью или без), голосовое, "
        "видео или файл (код/текст) — перед сохранением спрошу, подобрать "
        "теги самому или напишешь свои.\n\n"
        "Можно просто спросить текстом про сохранённое («помню был пост "
        "про X, о чём там было?») или попросить статью («напиши статью "
        "про X») — отвечу, опираясь на заметки.\n\n"
        "/search — найти по смыслу\n"
        "/list — последние заметки\n"
        "/tags — какие теги уже есть\n"
        "/delete <номер> — удалить заметку\n"
        "/edit <номер> — поправить саммари или теги существующей заметки\n"
        "/status — сколько заметок и какой провайдер сейчас работает\n"
        "/export — выгрузить все заметки одним файлом\n"
        "/provider — какая LLM сейчас саммаризирует и как переключить\n"
        "/cancel — отменить текущий вопрос (например, если передумал с тегом)"
    )


def _provider_keyboard() -> InlineKeyboardMarkup:
    buttons = [
        [InlineKeyboardButton(text=name, callback_data=f"provider:{name}")]
        for name in available_providers()
    ]
    return InlineKeyboardMarkup(inline_keyboard=buttons)


@dp.message(Command("provider"))
async def cmd_provider(message: Message) -> None:
    arg = message.text.removeprefix("/provider").strip().lower()

    if not arg:
        # Без аргумента — показываем кнопки, тыкать проще, чем печатать название
        await message.answer(
            f"Сейчас саммаризация идёт через: {get_active_provider()}\n"
            f"Выбери, на что переключить:",
            reply_markup=_provider_keyboard(),
        )
        return

    # Если написали текстом (/provider openai) — переключаем как раньше
    if not _is_admin(message.from_user.id):
        await message.answer("Переключать провайдера может только владелец бота.")
        return

    try:
        set_active_provider(arg)
    except ValueError as e:
        await message.answer(f"{e}. Доступно: {', '.join(available_providers())}")
        return

    await message.answer(f"Готово — теперь саммаризация через {arg}.")


@dp.callback_query(F.data.startswith("provider:"))
async def handle_provider_callback(callback: CallbackQuery) -> None:
    name = callback.data.removeprefix("provider:")

    if not _is_admin(callback.from_user.id):
        await callback.answer("Переключать провайдера может только владелец бота.", show_alert=True)
        return

    try:
        set_active_provider(name)
    except ValueError as e:
        await callback.answer(str(e), show_alert=True)
        return

    await callback.message.edit_text(f"Готово — теперь саммаризация через {name}.", reply_markup=None)
    await callback.answer()


def _format_search_results(results: list[dict]) -> str:
    lines = []
    for r in results:
        tags = " ".join(f"#{t}" for t in r["tags"] if t)
        link = f"\n{r['source_url']}" if r["source_url"] else ""
        lines.append(f"#{r['id']} • {r['summary']}\n{tags}{link}")
    return "\n\n".join(lines)


def _search_more_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[[InlineKeyboardButton(text="Показать ещё", callback_data="search:more")]]
    )


async def _do_search(message: Message, query: str, state: FSMContext) -> None:
    await message.answer("Ищу...")
    try:
        results = await _run_blocking(search_notes, message.from_user.id, query, SEARCH_TOP_K)
    except Exception:
        logger.exception("Ошибка при поиске заметок")
        await message.answer(_ERROR_REPLY)
        return

    if not results:
        await message.answer("Пока ничего не нашёл. Может, ещё не сохранял такое?")
        return

    # Запоминаем запрос — понадобится, если нажмут "Показать ещё"
    await state.update_data(search_query=query, search_shown=len(results))
    # Кнопку показываем, только если результатов ровно "полная страница" —
    # вдруг там ещё что-то есть; если меньше SEARCH_TOP_K, дальше точно пусто
    keyboard = _search_more_keyboard() if len(results) == SEARCH_TOP_K else None
    await message.answer(_format_search_results(results), reply_markup=keyboard)


@dp.callback_query(F.data == "search:more")
async def handle_search_more(callback: CallbackQuery, state: FSMContext) -> None:
    await callback.answer()
    data = await state.get_data()
    query = data.get("search_query")
    shown = data.get("search_shown", SEARCH_TOP_K)

    if not query:
        # Данные не нашлись (например, бот перезапускался) — просто убираем
        # кнопку, чтобы не тыкали в пустоту
        await callback.message.edit_text(callback.message.text or "…", reply_markup=None)
        return

    new_top_k = shown + SEARCH_TOP_K
    try:
        results = await _run_blocking(search_notes, callback.from_user.id, query, new_top_k)
    except Exception:
        logger.exception("Ошибка при поиске заметок (показать ещё)")
        await callback.message.edit_text(_ERROR_REPLY, reply_markup=None)
        return

    await state.update_data(search_shown=len(results))
    keyboard = _search_more_keyboard() if len(results) == new_top_k else None
    await callback.message.edit_text(_format_search_results(results), reply_markup=keyboard)


@dp.message(Command("search"))
async def cmd_search(message: Message, state: FSMContext) -> None:
    query = message.text.removeprefix("/search").strip()

    if query:
        # Старый способ (/search запрос одной строкой) по-прежнему работает
        await _do_search(message, query, state)
        return

    # Без аргумента — спрашиваем и ждём следующее сообщение как запрос
    await state.set_state(SearchStates.waiting_query)
    await message.answer("Что ищем? Просто напиши следующим сообщением.")


@dp.message(SearchStates.waiting_query, F.text)
async def handle_search_query(message: Message, state: FSMContext) -> None:
    await state.clear()
    await _do_search(message, message.text, state)


def _notes_table_markdown(notes: list[dict]) -> str:
    # markdown-таблицы не любят переносы строк внутри ячейки — сжимаем в одну строку
    lines = ["| # | Саммари |", "| --- | --- |"]
    for n in notes:
        summary = n["summary"].replace("\n", " ").replace("|", "\\|")
        lines.append(f"| {n['id']} | {summary} |")
    return "\n".join(lines)


def _tags_table_markdown(tag_counts: list[tuple[str, int]]) -> str:
    lines = ["| Тег | Сколько раз |", "| --- | --- |"]
    for tag, count in tag_counts:
        safe_tag = tag.replace("|", "\\|")
        lines.append(f"| #{safe_tag} | {count} |")
    return "\n".join(lines)


@dp.message(Command("list"))
async def cmd_list(message: Message) -> None:
    notes = await _run_blocking(list_recent_notes, message.from_user.id)
    if not notes:
        await message.answer("База пуста — перешли мне что-нибудь интересное.")
        return

    try:
        markdown = _notes_table_markdown(notes)
        await bot.send_rich_message(message.chat.id, InputRichMessage(markdown=markdown))
    except Exception:
        # Rich Messages — совсем новый API, не у всех клиентов может быть
        # обкатан одинаково — не должно ронять команду, если что-то не так
        logger.exception("Не удалось отправить Rich Message для /list, отправляю обычным текстом")
        lines = [f"#{n['id']} • {n['summary']}" for n in notes]
        await message.answer("Последние заметки:\n\n" + "\n".join(lines))


@dp.message(Command("status"))
async def cmd_status(message: Message) -> None:
    note_count = await _run_blocking(count_notes, message.from_user.id)
    db_size_mb = os.path.getsize(DB_PATH) / (1024 * 1024) if os.path.exists(DB_PATH) else 0
    await message.answer(
        f"Провайдер: {get_active_provider()}\n"
        f"Заметок у тебя: {note_count}\n"
        f"Размер базы (всего, на всех): {db_size_mb:.1f} МБ"
    )


def _notes_to_export_markdown(notes: list[dict]) -> str:
    lines = ["# Мои заметки", ""]
    for n in notes:
        tags = " ".join(f"#{t}" for t in n["tags"] if t)
        lines.append(f"## #{n['id']} — {n['created_at']}")
        lines.append("")
        lines.append(n["summary"])
        if n["source_url"]:
            lines.append("")
            lines.append(n["source_url"])
        if tags:
            lines.append("")
            lines.append(tags)
        lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines)


@dp.message(Command("export"))
async def cmd_export(message: Message) -> None:
    notes = await _run_blocking(get_all_notes, message.from_user.id)
    if not notes:
        await message.answer("Пока нечего экспортировать — база пуста.")
        return

    markdown = await _run_blocking(_notes_to_export_markdown, notes)
    file = BufferedInputFile(markdown.encode("utf-8"), filename="second-brain-export.md")
    await message.answer_document(file, caption=f"Экспорт: {len(notes)} {_notes_word(len(notes))}")


@dp.message(Command("delete"))
async def cmd_delete(message: Message) -> None:
    arg = message.text.removeprefix("/delete").strip()
    if not arg.isdigit():
        await message.answer("Использование: /delete <номер> — номер это #N из /list или /search")
        return

    note_id = int(arg)
    keyboard = InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="Да, удалить", callback_data=f"delnote:{note_id}"),
                InlineKeyboardButton(text="Отмена", callback_data="delnote:cancel"),
            ]
        ]
    )
    await message.answer(f"Точно удалить заметку #{note_id}?", reply_markup=keyboard)


@dp.callback_query(F.data.startswith("delnote:"))
async def handle_delete_callback(callback: CallbackQuery) -> None:
    arg = callback.data.removeprefix("delnote:")
    await callback.answer()

    if arg == "cancel":
        await callback.message.edit_text("Ок, не трогаю.", reply_markup=None)
        return

    note_id = int(arg)
    deleted = await _run_blocking(delete_note, callback.from_user.id, note_id)
    if deleted:
        await callback.message.edit_text(f"Заметка #{note_id} удалена.", reply_markup=None)
    else:
        await callback.message.edit_text(f"Не нашёл заметку #{note_id} (или она не твоя).", reply_markup=None)


# --- Редактирование существующей заметки (саммари/теги) ---

def _edit_keyboard(note_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="Поменять саммари", callback_data=f"edit:{note_id}:summary")],
            [InlineKeyboardButton(text="Поменять теги", callback_data=f"edit:{note_id}:tags")],
            [InlineKeyboardButton(text="Отмена", callback_data="edit:cancel")],
        ]
    )


@dp.message(Command("edit"))
async def cmd_edit(message: Message) -> None:
    arg = message.text.removeprefix("/edit").strip()
    if not arg.isdigit():
        await message.answer("Использование: /edit <номер> — номер это #N из /list или /search")
        return

    note_id = int(arg)
    note = await _run_blocking(get_note_by_id, message.from_user.id, note_id)
    if note is None:
        await message.answer(f"Не нашёл заметку #{note_id} (или она не твоя).")
        return

    tags_line = " ".join(f"#{t}" for t in note["tags"] if t)
    await message.answer(
        f"#{note_id}:\n{note['summary']}\n{tags_line}\n\nЧто поменять?",
        reply_markup=_edit_keyboard(note_id),
    )


@dp.callback_query(F.data.startswith("edit:"))
async def handle_edit_callback(callback: CallbackQuery, state: FSMContext) -> None:
    await callback.answer()
    parts = callback.data.split(":")

    if parts[1] == "cancel":
        await callback.message.edit_text("Ок, не трогаю.", reply_markup=None)
        return

    note_id = int(parts[1])
    field = parts[2]
    await state.update_data(edit_note_id=note_id)

    if field == "summary":
        await state.set_state(EditStates.waiting_summary)
        await callback.message.edit_text("Напиши новое саммари.", reply_markup=None)
    else:
        await state.set_state(EditStates.waiting_tags)
        await callback.message.edit_text(
            "Напиши новые теги (с # или без — не важно; несколько — через запятую).",
            reply_markup=None,
        )


@dp.message(EditStates.waiting_summary, F.text)
async def handle_edit_summary(message: Message, state: FSMContext) -> None:
    data = await state.get_data()
    note_id = data.get("edit_note_id")
    await state.clear()

    updated = await _run_blocking(update_note_summary, message.from_user.id, note_id, message.text)
    if updated:
        await message.answer(f"Саммари заметки #{note_id} обновлено.")
    else:
        await message.answer(f"Не нашёл заметку #{note_id} (или она не твоя).")


@dp.message(EditStates.waiting_tags, F.text)
async def handle_edit_tags(message: Message, state: FSMContext) -> None:
    data = await state.get_data()
    note_id = data.get("edit_note_id")
    await state.clear()

    tags = _parse_custom_tags(message.text)
    if not tags:
        await message.answer("Не разобрал теги — ничего не поменял.")
        return

    updated = await _run_blocking(update_note_tags, message.from_user.id, note_id, tags)
    if updated:
        tags_line = " ".join(f"#{t}" for t in tags)
        await message.answer(f"Теги заметки #{note_id} обновлены: {tags_line}")
    else:
        await message.answer(f"Не нашёл заметку #{note_id} (или она не твоя).")


# --- Напоминания, ретроспектива, дайджест — всё через планировщик (APScheduler) ---

def _day_word(n: int) -> str:
    """Склонение 'день/дня/дней' под число — 1 день, 2 дня, 5 дней и т.п."""
    if 11 <= n % 100 <= 14:
        return "дней"
    last = n % 10
    if last == 1:
        return "день"
    if 2 <= last <= 4:
        return "дня"
    return "дней"


def _notes_word(n: int) -> str:
    """Склонение 'заметку/заметки/заметок' под число."""
    if 11 <= n % 100 <= 14:
        return "заметок"
    last = n % 10
    if last == 1:
        return "заметку"
    if 2 <= last <= 4:
        return "заметки"
    return "заметок"


def _reminder_keyboard(note_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="Через день", callback_data=f"remind:{note_id}:1"),
                InlineKeyboardButton(text="Через 3 дня", callback_data=f"remind:{note_id}:3"),
                InlineKeyboardButton(text="Через неделю", callback_data=f"remind:{note_id}:7"),
            ],
            [InlineKeyboardButton(text="Не нужно", callback_data=f"remind:{note_id}:skip")],
        ]
    )


def _schedule_reminder(reminder_id: int, user_id: int, note_id: int, remind_at: datetime) -> None:
    # id задания делаем детерминированным (по id напоминания в базе), чтобы
    # при повторном вызове (например, восстановление после рестарта) не
    # плодить дубликаты — APScheduler просто перезапишет задание с тем же id
    scheduler.add_job(
        _send_reminder,
        trigger=DateTrigger(run_date=remind_at),
        args=[reminder_id, user_id, note_id],
        id=f"reminder-{reminder_id}",
        replace_existing=True,
        misfire_grace_time=None,  # не пропускать, даже если время сильно прошло
    )


async def _send_reminder(reminder_id: int, user_id: int, note_id: int) -> None:
    if ALLOWED_TELEGRAM_IDS and user_id not in ALLOWED_TELEGRAM_IDS:
        # Например, заметки от кого-то постороннего остались в базе с тех
        # пор, до того как завели allowlist — не шлём, и не пытаемся снова
        await _run_blocking(mark_reminder_sent, reminder_id)
        return

    note = await _run_blocking(get_note_by_id, user_id, note_id)
    if note is None:
        # Заметку успели удалить — слать нечего, но и пытаться снова незачем
        await _run_blocking(mark_reminder_sent, reminder_id)
        return

    tags_line = " ".join(f"#{t}" for t in note["tags"] if t)
    try:
        await bot.send_message(user_id, f"Напоминание про #{note_id}:\n{note['summary']}\n{tags_line}")
    except Exception:
        # НЕ помечаем отправленным — реальная неудача (сеть, юзер заблокировал
        # бота и т.п.), не хотим тихо терять напоминание, отметив его как
        # выполненное, когда оно на самом деле не дошло
        logger.exception(f"Не удалось отправить напоминание {reminder_id} пользователю {user_id}")
        return

    await _run_blocking(mark_reminder_sent, reminder_id)


async def _restore_reminders() -> None:
    """Заново ставим в планировщик всё, что ещё не отправлено — сам APScheduler
    ничего не помнит между перезапусками процесса, источник истины — база.
    Если время уже прошло, пока бот был выключен — досылаем почти сразу,
    а не теряем напоминание молча.
    """
    pending = await _run_blocking(get_pending_reminders)
    now = _utcnow()
    for r in pending:
        remind_at = datetime.fromisoformat(r["remind_at"])
        run_date = max(remind_at, now + timedelta(seconds=5))
        _schedule_reminder(r["id"], r["user_id"], r["note_id"], run_date)
    if pending:
        logger.info(f"Восстановлено напоминаний из базы: {len(pending)}")


@dp.callback_query(F.data.startswith("remind:"))
async def handle_remind_callback(callback: CallbackQuery) -> None:
    _, note_id_str, choice = callback.data.split(":")
    note_id = int(note_id_str)
    await callback.answer()

    if choice == "skip":
        await callback.message.edit_text("Ок, без напоминания.", reply_markup=None)
        return

    days = int(choice)
    remind_at = _utcnow() + timedelta(days=days)
    reminder_id = await _run_blocking(add_reminder, note_id, callback.from_user.id, remind_at.isoformat())
    _schedule_reminder(reminder_id, callback.from_user.id, note_id, remind_at)
    await callback.message.edit_text(
        f"Напомню про #{note_id} через {days} {_day_word(days)}.", reply_markup=None
    )


async def _send_daily_retrospective() -> None:
    """Каждое утро — если ровно год назад в этот день была сохранена заметка,
    присылаем её. Молчим, если ничего не нашлось — не спамим пустыми письмами.
    """
    user_ids = await _run_blocking(get_all_user_ids)
    if ALLOWED_TELEGRAM_IDS:
        user_ids = [u for u in user_ids if u in ALLOWED_TELEGRAM_IDS]
    target_date = (_utcnow() - timedelta(days=365)).date().isoformat()
    for user_id in user_ids:
        notes = await _run_blocking(get_notes_from_date, user_id, target_date)
        for note in notes:
            tags_line = " ".join(f"#{t}" for t in note["tags"] if t)
            try:
                await bot.send_message(
                    user_id,
                    f"Год назад, в этот день, ты сохранил (#{note['id']}):\n"
                    f"{note['summary']}\n{tags_line}",
                )
            except Exception:
                logger.exception(f"Не удалось отправить ретроспективу пользователю {user_id}")


async def _send_weekly_digest() -> None:
    """Раз в неделю — сколько сохранил и какие теги в топе. Молчим, если за
    неделю пусто.
    """
    user_ids = await _run_blocking(get_all_user_ids)
    if ALLOWED_TELEGRAM_IDS:
        user_ids = [u for u in user_ids if u in ALLOWED_TELEGRAM_IDS]
    since = (_utcnow() - timedelta(days=7)).isoformat()
    for user_id in user_ids:
        notes = await _run_blocking(get_notes_since, user_id, since)
        if not notes:
            continue

        tag_counts: dict[str, int] = {}
        for n in notes:
            for t in n["tags"]:
                if t:
                    tag_counts[t] = tag_counts.get(t, 0) + 1
        top_tags = sorted(tag_counts.items(), key=lambda kv: -kv[1])[:5]
        tags_line = ", ".join(f"#{t} ({c})" for t, c in top_tags) if top_tags else "—"

        try:
            await bot.send_message(
                user_id,
                f"За последнюю неделю сохранил {len(notes)} {_notes_word(len(notes))}.\n"
                f"Топ тегов: {tags_line}",
            )
        except Exception:
            logger.exception(f"Не удалось отправить дайджест пользователю {user_id}")


@dp.message(Command("tags"))
async def cmd_tags(message: Message) -> None:
    tag_counts = await _run_blocking(get_all_tags, message.from_user.id)
    if not tag_counts:
        await message.answer("Тегов пока нет — сохрани что-нибудь, и они появятся.")
        return

    try:
        markdown = _tags_table_markdown(tag_counts)
        await bot.send_rich_message(message.chat.id, InputRichMessage(markdown=markdown))
    except Exception:
        logger.exception("Не удалось отправить Rich Message для /tags, отправляю обычным текстом")
        lines = [f"#{tag} — {count}" for tag, count in tag_counts]
        await message.answer("Все теги:\n\n" + "\n".join(lines))


# --- Общий флоу "спросить про теги перед сохранением" для текста/фото/голоса/видео ---

def _tag_choice_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="Сам придумаю тег", callback_data="tagchoice:manual"),
                InlineKeyboardButton(text="Пусть бот подберёт", callback_data="tagchoice:auto"),
            ]
        ]
    )


async def _ask_tag_preference(message: Message, state: FSMContext, **pending) -> None:
    """Спросить пользователя про теги, прежде чем разбирать заметку.
    pending — то, что понадобится для обработки после ответа (текст/картинка),
    хранится в данных состояния (FSMContext) до тех пор, пока не придёт решение.
    """
    await state.update_data(**pending)
    await message.answer(
        "Сохранить с тегами, которые подберёт бот, или хочешь вписать свои сам?",
        reply_markup=_tag_choice_keyboard(),
    )


async def _resume_pending_note(
    message: Message, data: dict, override_tags: list[str] | None, user_id: int
) -> None:
    kind = data.get("kind")
    if kind == "text":
        await _process_note(message, data["text"], user_id, override_tags=override_tags)
    elif kind == "photo":
        await _process_photo(
            message, data["image_bytes"], data["caption"], user_id, override_tags=override_tags
        )
    else:
        # Данные пропали — например, бот перезапускался между вопросом и ответом
        # (FSM-хранилище в памяти процесса, перезапуск его очищает)
        await message.answer(
            "Не нашёл исходную заметку — возможно, бот перезапускался. Пришли её ещё раз."
        )


@dp.callback_query(F.data == "tagchoice:auto")
async def handle_tagchoice_auto(callback: CallbackQuery, state: FSMContext) -> None:
    data = await state.get_data()
    await state.clear()
    await callback.answer()
    await callback.message.edit_text("Ок, подбираю теги сам...", reply_markup=None)
    # callback.from_user — тот, кто РЕАЛЬНО нажал кнопку; callback.message.from_user
    # был бы ботом (это же сообщение бота с кнопками), а не пользователем —
    # именно тут раньше терялся правильный user_id
    await _resume_pending_note(
        callback.message, data, override_tags=None, user_id=callback.from_user.id
    )


@dp.callback_query(F.data == "tagchoice:manual")
async def handle_tagchoice_manual(callback: CallbackQuery, state: FSMContext) -> None:
    await state.set_state(NoteStates.waiting_custom_tag)
    await callback.answer()
    await callback.message.edit_text(
        "Напиши свой тег (можно с # или без — не важно; несколько штук — через запятую).",
        reply_markup=None,
    )


@dp.message(NoteStates.waiting_custom_tag, F.text)
async def handle_custom_tag(message: Message, state: FSMContext) -> None:
    tags = _parse_custom_tags(message.text)
    data = await state.get_data()
    await state.clear()
    if not tags:
        await message.answer("Не разобрал тег — подберу автоматически.")
    # Тут message — реальное сообщение пользователя (не колбэк), from_user верный
    await _resume_pending_note(
        message, data, override_tags=tags or None, user_id=message.from_user.id
    )


@dp.message(ManualFallbackStates.waiting_manual_text, F.text)
async def handle_manual_fallback_text(message: Message, state: FSMContext) -> None:
    await state.clear()
    await _ask_tag_preference(message, state, kind="text", text=message.text)


# --- Обработка текстовых заметок (включая расшифрованные голосовые/видео) ---

async def _process_note(
    message: Message, text: str, user_id: int, override_tags: list[str] | None = None
) -> None:
    if not text.strip():
        await message.answer("Не увидел текста для разбора.")
        return

    url = extract_url(text)

    try:
        source_text = text
        if url:
            page_text = await _run_blocking(fetch_page_text, url)
            if page_text:
                source_text = f"{text}\n\n{page_text}"

        await message.answer("Разбираю...")

        parsed = await _run_blocking(summarize_and_tag, source_text)
        tags = override_tags if override_tags is not None else parsed["tags"]
        note_id = await _run_blocking(save_note, user_id, text, parsed["summary"], tags, url)
    except Exception:
        logger.exception("Ошибка при разборе текстовой заметки")
        await message.answer(_ERROR_REPLY)
        return

    tags_line = " ".join(f"#{t}" for t in tags if t)
    await message.answer(f"Сохранил (#{note_id}):\n{parsed['summary']}\n{tags_line}")
    await message.answer("Напомнить об этом?", reply_markup=_reminder_keyboard(note_id))
    await _maybe_suggest_topic_article(message, user_id, tags)


async def _answer_question(message: Message, question: str) -> None:
    """RAG: находим похожие заметки и просим LLM ответить своими словами по ним."""
    await message.answer("Ищу в заметках...")
    try:
        results = await _run_blocking(search_notes, message.from_user.id, question)
        answer = await _run_blocking(answer_from_notes, question, results)
    except Exception:
        logger.exception("Ошибка при ответе на вопрос по заметкам")
        await message.answer(_ERROR_REPLY)
        return

    await message.answer(answer)


def _topic_suggestion_keyboard(tag: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="Собери", callback_data=f"topicarticle:{tag}"),
                InlineKeyboardButton(text="Не сейчас", callback_data="topicarticle:skip"),
            ]
        ]
    )


async def _maybe_suggest_topic_article(message: Message, user_id: int, tags: list[str]) -> None:
    """После сохранения заметки — если какой-то из её тегов набрал достаточно
    заметок, предлагаем собрать из них статью. Не повторяем предложение по
    тому же тегу, пока не пройдёт TOPIC_SUGGESTION_COOLDOWN_DAYS дней — но
    если тег вырос ещё на TOPIC_SUGGESTION_GROWTH_THRESHOLD заметок, предлагаем
    снова раньше срока (значит тема реально активная, не разовый всплеск).
    """
    candidates = []
    for tag in tags:
        if not tag:
            continue
        count = await _run_blocking(get_tag_note_count, user_id, tag)
        if count < TOPIC_SUGGESTION_THRESHOLD:
            continue

        last = await _run_blocking(get_last_topic_suggestion, user_id, tag)
        if last is not None:
            days_since = (_utcnow() - datetime.fromisoformat(last["suggested_at"])).days
            grew_by = count - last["note_count_at_suggestion"]
            if days_since < TOPIC_SUGGESTION_COOLDOWN_DAYS and grew_by < TOPIC_SUGGESTION_GROWTH_THRESHOLD:
                continue

        candidates.append((tag, count))

    if not candidates:
        return

    # Предлагаем только ОДНУ тему за раз, не спамим несколькими сообщениями —
    # берём тег с наибольшим числом заметок как самый "созревший"
    tag, count = max(candidates, key=lambda tc: tc[1])
    await _run_blocking(record_topic_suggestion, user_id, tag, count)
    await message.answer(
        f"У тебя уже {count} {_notes_word(count)} с тегом #{tag} — собрать из них статью?",
        reply_markup=_topic_suggestion_keyboard(tag),
    )


@dp.callback_query(F.data.startswith("topicarticle:"))
async def handle_topic_article_callback(callback: CallbackQuery) -> None:
    await callback.answer()
    arg = callback.data.removeprefix("topicarticle:")

    if arg == "skip":
        await callback.message.edit_text("Ок, не сейчас.", reply_markup=None)
        return

    tag = arg
    await callback.message.edit_text(f"Собираю материал по #{tag}...", reply_markup=None)
    # callback.from_user, не callback.message.from_user — та же защита, что
    # и везде у нас в колбэках (message.from_user тут был бы ботом)
    await _generate_article(callback.message, tag, callback.from_user.id)


async def _generate_article(message: Message, topic: str, user_id: int) -> None:
    await message.answer("Собираю материал и пишу...")
    try:
        # Для статьи берём заметок побольше, чем для точечного ответа на вопрос
        results = await _run_blocking(search_notes, user_id, topic, 10)
        article = await _run_blocking(generate_article, topic, results)
    except Exception:
        logger.exception("Ошибка при генерации статьи")
        await message.answer(_ERROR_REPLY)
        return

    try:
        await bot.send_rich_message(message.chat.id, InputRichMessage(markdown=article))
    except Exception:
        logger.exception("Не удалось отправить статью Rich Message, отправляю обычным текстом")
        await message.answer(article)


@dp.message(F.text)
async def handle_text(message: Message, state: FSMContext) -> None:
    # Сначала понимаем, что вообще хочет пользователь — новая заметка, вопрос
    # про сохранённое, или просьба собрать статью. Это отдельный LLM-вызов
    # перед основной обработкой — на медленной локальной модели (Ollama)
    # добавляет заметное время к КАЖДОМУ сообщению, это плата за то, что не
    # нужно помнить отдельную команду.
    intent, query = await _run_blocking(classify_intent, message.text)

    if intent == "question":
        await _answer_question(message, query or message.text)
        return
    if intent == "article":
        await _generate_article(message, query or message.text, message.from_user.id)
        return

    await _ask_tag_preference(message, state, kind="text", text=message.text)


async def _process_photo(
    message: Message,
    image_bytes: bytes,
    caption: str,
    user_id: int,
    override_tags: list[str] | None = None,
) -> None:
    await message.answer("Смотрю картинку...")

    url = extract_url(caption) if caption else None

    try:
        enriched_caption = caption
        if url:
            page_text = await _run_blocking(fetch_page_text, url)
            if page_text:
                enriched_caption = f"{caption}\n\n{page_text}"

        parsed = await _run_blocking(analyze_image_and_tag, image_bytes, enriched_caption)
        tags = override_tags if override_tags is not None else parsed["tags"]
        note_id = await _run_blocking(
            save_note, user_id, caption or "[фото]", parsed["summary"], tags, url
        )
    except Exception:
        logger.exception("Ошибка при анализе картинки")
        await message.answer(_ERROR_REPLY)
        return

    tags_line = " ".join(f"#{t}" for t in tags if t)
    await message.answer(f"Сохранил (#{note_id}):\n{parsed['summary']}\n{tags_line}")
    await message.answer("Напомнить об этом?", reply_markup=_reminder_keyboard(note_id))
    await _maybe_suggest_topic_article(message, user_id, tags)


_media_group_buffers: dict[str, list[Message]] = {}
_MEDIA_GROUP_DEBOUNCE_SECONDS = 1.5


@dp.message(F.photo, F.media_group_id)
async def handle_photo_album(message: Message, state: FSMContext) -> None:
    """Несколько фото одним постом (альбом) — Telegram шлёт их отдельными
    апдейтами с общим media_group_id, и заранее не известно, сколько их и
    когда придёт последнее. Буферизуем и ждём короткую паузу без новых фото
    в этой же группе, прежде чем считать альбом полным и обрабатывать как
    ОДНУ заметку — иначе каждое фото уходило бы отдельным вопросом про теги.

    Анализируем только первое фото из альбома (проанализировать все и слить
    результаты сильно усложнило бы код ради небольшой пользы — для заметки
    обычно достаточно понять общий смысл поста), а подпись берём с любого
    из фото группы — Telegram обычно кладёт её на одно из них, не всегда
    предсказуемо на какое именно.
    """
    group_id = message.media_group_id
    is_first_in_group = group_id not in _media_group_buffers
    _media_group_buffers.setdefault(group_id, []).append(message)

    if is_first_in_group:
        asyncio.create_task(_process_media_group_after_delay(group_id, state))


async def _process_media_group_after_delay(group_id: str, state: FSMContext) -> None:
    await asyncio.sleep(_MEDIA_GROUP_DEBOUNCE_SECONDS)
    messages = _media_group_buffers.pop(group_id, [])
    if not messages:
        return

    first_message = messages[0]
    if await _reject_if_pending(first_message, state):
        return

    caption = next((m.caption for m in messages if m.caption), "") or ""
    photo = first_message.photo[-1]  # самое большое разрешение из доступных
    bio = await bot.download(photo)
    image_bytes = bio.read()

    if len(messages) > 1:
        caption = f"(альбом из {len(messages)} фото) {caption}".strip()

    await _ask_tag_preference(
        first_message, state, kind="photo", image_bytes=image_bytes, caption=caption
    )


@dp.message(F.photo)
async def handle_photo(message: Message, state: FSMContext) -> None:
    if await _reject_if_pending(message, state):
        return

    caption = message.caption or ""
    photo = message.photo[-1]  # самое большое разрешение из доступных
    bio = await bot.download(photo)
    image_bytes = bio.read()
    await _ask_tag_preference(message, state, kind="photo", image_bytes=image_bytes, caption=caption)


@dp.message(F.document)
async def handle_document(message: Message, state: FSMContext) -> None:
    """Файлы (код, текст, конфиги, PDF/Word/PowerPoint/Excel) — читаем
    содержимое и разбираем как обычную текстовую заметку. Картинка или
    аудио/видео, присланные ФАЙЛОМ (а не сжатым фото/голосовым — так бывает,
    если хотят сохранить исходное качество) — не отклоняем как "бинарный
    формат", а пускаем через те же пайплайны, что для обычных фото/
    голосовых/видео. Остальные бинарные форматы (архивы, исполняемые файлы)
    не поддерживаются — честно сообщаем об этом, вместо того чтобы пытаться
    угадать кодировку и получить кашу.
    """
    if await _reject_if_pending(message, state):
        return

    doc = message.document
    mime = doc.mime_type or ""
    caption = message.caption or ""
    filename = doc.file_name or "файл"

    # Картинка файлом — тот же путь, что для обычного фото (vision-анализ)
    if mime.startswith("image/"):
        bio = await bot.download(doc)
        image_bytes = bio.read()
        await _ask_tag_preference(message, state, kind="photo", image_bytes=image_bytes, caption=caption)
        return

    # Аудио/видео файлом — тот же путь, что для голосовых/видео (расшифровка речи)
    if mime.startswith("audio/") or mime.startswith("video/"):
        suffix = Path(filename).suffix or ".bin"
        await _handle_voice_like(message, state, doc, suffix)
        return

    ext = Path(filename).suffix.lower()
    is_office_format = ext in OFFICE_EXTENSIONS

    # PDF/Word/PowerPoint/Excel обычно весят больше простого текста
    # (картинки/форматирование внутри) — им лимит повыше
    size_limit = MAX_OFFICE_DOCUMENT_SIZE_BYTES if is_office_format else MAX_DOCUMENT_SIZE_BYTES
    if doc.file_size and doc.file_size > size_limit:
        limit_str = (
            f"{size_limit // (1024 * 1024)} МБ" if size_limit >= 1024 * 1024 else f"{size_limit // 1024} КБ"
        )
        await message.answer(f"Файл слишком большой ({doc.file_size // 1024} КБ) — лимит {limit_str}.")
        return

    bio = await bot.download(doc)
    raw_bytes = bio.read()

    if is_office_format:
        text_content = await _run_blocking(extract_file_text, filename, raw_bytes)
        if text_content is None:
            await message.answer(
                f"Не получилось прочитать {ext} — файл повреждён, запаролен "
                "или там просто нет текста (например, отсканированные картинки "
                "без текстового слоя — OCR не делаю)."
            )
            return
    else:
        try:
            text_content = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            await message.answer(
                "Не получилось прочитать файл — похоже, это бинарный формат "
                "(архив, исполняемый файл и т.п.), который не понимаю. Понимаю: "
                "текст/код в UTF-8, PDF, Word (.docx), PowerPoint (.pptx), "
                "Excel (.xlsx) — а картинки и аудио/видео файлом уже отдельно "
                "(см. выше)."
            )
            return

    header = f"Файл: {filename}"
    combined = f"{header}\n{caption}\n\n{text_content}" if caption else f"{header}\n\n{text_content}"

    await _ask_tag_preference(message, state, kind="text", text=combined)


async def _handle_voice_like(
    message: Message, state: FSMContext, file_obj, suffix: str, caption_override: str | None = None
) -> None:
    """Общий путь для голосовых, видео и видео-сообщений — расшифровка речи
    (faster-whisper, локально, без ключей), дальше как обычная текстовая заметка
    (включая тот же вопрос про теги).

    Если распознать речь не вышло (нет звука, тишина, или на бэкенде что-то
    сломалось) — пробуем вместо этого достать кадр и проанализировать его
    как картинку: в видео может быть текст/контент на экране даже без
    внятной озвучки. Если и кадр не помог — используем подпись поста (она
    надёжнее, чем что-то, что бот не смог разобрать сам). Если нет и
    подписи — честно говорим, что пока не умеем справиться с этим сами, и
    просим написать текст заметки вручную.

    caption_override — для видео-альбомов: там подпись нужно брать со ВСЕЙ
    группы сообщений (могла быть не на первом видео), а не только с того
    конкретного message, что тут обрабатывается.
    """
    if await _reject_if_pending(message, state):
        return

    await message.answer("Слушаю...")

    caption = (caption_override if caption_override is not None else (getattr(message, "caption", None) or "")).strip()

    try:
        tmp_path = await _download_to_temp(file_obj, suffix)
    except Exception:
        logger.exception("Ошибка при скачивании файла для распознавания")
        await _fallback_to_caption_or_manual(message, state, caption)
        return

    frame_bytes = None
    try:
        try:
            recognized_text = (await _run_blocking(transcribe, tmp_path)).strip()
        except NoAudioTrackError:
            recognized_text = ""

        # Пробуем кадр не только когда звука вообще нет, но и когда он есть,
        # а распознать ничего не удалось (тишина/неразборчиво) — в кадре
        # может быть полезный текст/контент независимо от качества звука
        if not recognized_text:
            frame_bytes = await _run_blocking(extract_video_frame, tmp_path)
    except Exception:
        logger.exception("Ошибка при распознавании речи или извлечении кадра")
        await _fallback_to_caption_or_manual(message, state, caption)
        return
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    if frame_bytes is not None:
        await _ask_tag_preference(message, state, kind="photo", image_bytes=frame_bytes, caption=caption)
        return

    if not recognized_text:
        await _fallback_to_caption_or_manual(message, state, caption)
        return

    # Явно подписываем секции — так модель в промпте видит, где подпись
    # (надёжнее), а где расшифровка речи (может галлюцинировать на нечётком звуке)
    combined = f"Подпись: {caption}\n\nРасшифровка речи: {recognized_text}" if caption else recognized_text
    await _ask_tag_preference(message, state, kind="text", text=combined)


async def _fallback_to_caption_or_manual(message: Message, state: FSMContext, caption: str) -> None:
    """Когда с видео/голосовым ничего толком не вышло (ни распознать речь,
    ни достать кадр, ни то и другое разом) — если есть подпись к посту,
    сохраняем хотя бы её, это надёжнее, чем то, что не удалось разобрать
    самому боту. Если и подписи нет — честно говорим, что пока не умеем, и
    просим написать заметку текстом самостоятельно.
    """
    if caption:
        await message.answer("Не получилось разобрать содержимое — сохраняю по подписи к посту.")
        await _ask_tag_preference(message, state, kind="text", text=caption)
        return

    await state.set_state(ManualFallbackStates.waiting_manual_text)
    await message.answer(
        "Не получилось ничего извлечь из этого видео/голосового (ни звук, ни кадр, ни подпись "
        "не помогли) — пока не умею справляться с таким сам. Напиши в ответ, что здесь было, "
        "одним сообщением (можно сразу с тегами через # в конце), и я сохраню это как заметку."
    )


_video_group_buffers: dict[str, list[Message]] = {}


@dp.message(F.video, F.media_group_id)
async def handle_video_album(message: Message, state: FSMContext) -> None:
    """Несколько видео одним постом (альбом) — та же проблема, что решали
    для фото: Telegram шлёт каждое видео отдельным апдейтом с общим
    media_group_id, и без буферизации каждое обрабатывалось бы независимо —
    отдельное "Слушаю...", отдельная (часто противоречащая другим) попытка
    распознать речь, и в базу могло уйти что угодно вместо реального
    содержания поста.

    Обрабатываем только ПЕРВОЕ видео из группы — расшифровывать все клипы
    подряд было бы медленно и давало бы разрозненные результаты. Подпись
    поста (обычно самая надёжная часть — сама расшифровка речи может
    галлюцинировать на невнятном звуке) берём с любого видео группы, где
    она была, а не только с первого.
    """
    group_id = message.media_group_id
    is_first_in_group = group_id not in _video_group_buffers
    _video_group_buffers.setdefault(group_id, []).append(message)

    if is_first_in_group:
        asyncio.create_task(_process_video_group_after_delay(group_id, state))


async def _process_video_group_after_delay(group_id: str, state: FSMContext) -> None:
    await asyncio.sleep(_MEDIA_GROUP_DEBOUNCE_SECONDS)
    messages = _video_group_buffers.pop(group_id, [])
    if not messages:
        return

    first_message = messages[0]
    if await _reject_if_pending(first_message, state):
        return

    caption = next((m.caption for m in messages if m.caption), "") or ""
    if len(messages) > 1:
        caption = f"(альбом из {len(messages)} видео, обработано первое) {caption}".strip()

    await _handle_voice_like(first_message, state, first_message.video, ".mp4", caption_override=caption)


@dp.message(F.voice)
async def handle_voice(message: Message, state: FSMContext) -> None:
    await _handle_voice_like(message, state, message.voice, ".ogg")


@dp.message(F.video_note)
async def handle_video_note(message: Message, state: FSMContext) -> None:
    await _handle_voice_like(message, state, message.video_note, ".mp4")


@dp.message(F.video)
async def handle_video(message: Message, state: FSMContext) -> None:
    await _handle_voice_like(message, state, message.video, ".mp4")


async def _setup_commands() -> None:
    # Регистрирует меню команд в Telegram (всплывает по "/" в чате) —
    # без этого явного вызова список команд там не появляется сам по себе.
    await bot.set_my_commands(
        [
            BotCommand(command="start", description="Что умеет бот"),
            BotCommand(command="search", description="Найти заметку по смыслу"),
            BotCommand(command="list", description="Последние заметки"),
            BotCommand(command="tags", description="Какие теги уже есть"),
            BotCommand(command="delete", description="Удалить заметку по номеру"),
            BotCommand(command="edit", description="Поправить саммари/теги заметки"),
            BotCommand(command="status", description="Сколько заметок, какой провайдер"),
            BotCommand(command="export", description="Выгрузить все заметки файлом"),
            BotCommand(command="provider", description="Какая LLM работает / переключить"),
            BotCommand(command="cancel", description="Отменить текущий вопрос"),
        ]
    )


async def main() -> None:
    init_db()
    await _setup_commands()
    await _restore_reminders()

    # Обе задачи — по утрам в 9:00 по Москве; timezone передан явно каждому
    # триггеру (см. комментарий у scheduler = AsyncIOScheduler(...) выше)
    scheduler.add_job(
        _send_daily_retrospective,
        CronTrigger(hour=9, minute=0, timezone=_MOSCOW_TZ),
        id="daily-retrospective",
        replace_existing=True,
    )
    scheduler.add_job(
        _send_weekly_digest,
        CronTrigger(day_of_week="mon", hour=9, minute=0, timezone=_MOSCOW_TZ),
        id="weekly-digest",
        replace_existing=True,
    )
    scheduler.start()

    logger.info("База готова, стартую polling")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
