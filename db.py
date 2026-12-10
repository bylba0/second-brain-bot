"""
Хранилище заметок: обычная таблица (текст, теги, дата) +
виртуальная vec0-таблица sqlite-vec для поиска по смыслу.
"""
import sqlite3
from datetime import datetime, timezone

import sqlite_vec

from config import DB_PATH, SEARCH_TOP_K
from embeddings import embed_query, embed_text, serialize_vector

EMBEDDING_DIM = 384  # размер вектора у multilingual-e5-small


def _utcnow() -> datetime:
    """datetime.utcnow() устарел в новых версиях Python — тот же результат
    (наивный UTC datetime) без deprecation warning."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


def init_db() -> None:
    conn = get_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            raw_text TEXT NOT NULL,
            summary TEXT NOT NULL,
            tags TEXT NOT NULL,
            source_url TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        f"""
        CREATE VIRTUAL TABLE IF NOT EXISTS notes_vec USING vec0(
            note_id INTEGER PRIMARY KEY,
            embedding FLOAT[{EMBEDDING_DIM}]
        )
        """
    )
    # Настройки бота, которые можно менять на лету (например, активный LLM-провайдер),
    # без правки .env и перезапуска — хранятся тут, а не только в переменных окружения
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    # Напоминания к заметкам — remind_at храним как naive UTC ISO-строку,
    # той же конвенции, что и created_at у notes
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reminders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            note_id INTEGER NOT NULL,
            user_id INTEGER NOT NULL,
            remind_at TEXT NOT NULL,
            sent INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    # Учёт уже сделанных предложений "собери статью по тегу X" — чтобы не
    # предлагать одно и то же на каждое новое сохранение с этим тегом
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS topic_suggestions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            tag TEXT NOT NULL,
            note_count_at_suggestion INTEGER NOT NULL,
            suggested_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def get_setting(key: str, default: str | None = None) -> str | None:
    conn = get_connection()
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    conn.close()
    return row[0] if row else default


def set_setting(key: str, value: str) -> None:
    conn = get_connection()
    conn.execute(
        """
        INSERT INTO settings (key, value) VALUES (?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value
        """,
        (key, value),
    )
    conn.commit()
    conn.close()


def save_note(user_id: int, raw_text: str, summary: str, tags: list[str], source_url: str | None) -> int:
    conn = get_connection()
    cur = conn.execute(
        """
        INSERT INTO notes (user_id, raw_text, summary, tags, source_url, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (user_id, raw_text, summary, ",".join(tags), source_url, _utcnow().isoformat()),
    )
    note_id = cur.lastrowid

    # Эмбеддим саммари, а не сырой текст — так поиск точнее ловит суть
    vector = embed_text(summary)
    conn.execute(
        "INSERT INTO notes_vec (note_id, embedding) VALUES (?, ?)",
        (note_id, serialize_vector(vector)),
    )
    conn.commit()
    conn.close()
    return note_id


def search_notes(user_id: int, query: str, top_k: int = SEARCH_TOP_K) -> list[dict]:
    conn = get_connection()
    query_vector = embed_query(query)

    rows = conn.execute(
        """
        SELECT n.id, n.summary, n.tags, n.source_url, n.created_at, v.distance
        FROM notes_vec v
        JOIN notes n ON n.id = v.note_id
        WHERE v.embedding MATCH ? AND k = ? AND n.user_id = ?
        ORDER BY v.distance
        """,
        (serialize_vector(query_vector), top_k, user_id),
    ).fetchall()
    conn.close()

    return [
        {
            "id": r[0],
            "summary": r[1],
            "tags": r[2].split(","),
            "source_url": r[3],
            "created_at": r[4],
            "distance": r[5],
        }
        for r in rows
    ]


def list_recent_notes(user_id: int, limit: int = 5) -> list[dict]:
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT id, summary, tags, source_url, created_at
        FROM notes
        WHERE user_id = ?
        ORDER BY id DESC
        LIMIT ?
        """,
        (user_id, limit),
    ).fetchall()
    conn.close()

    return [
        {"id": r[0], "summary": r[1], "tags": r[2].split(","), "source_url": r[3], "created_at": r[4]}
        for r in rows
    ]


def get_all_notes(user_id: int) -> list[dict]:
    """Все заметки пользователя без лимита, от старых к новым — для /export."""
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT id, summary, tags, source_url, created_at
        FROM notes
        WHERE user_id = ?
        ORDER BY id ASC
        """,
        (user_id,),
    ).fetchall()
    conn.close()

    return [
        {"id": r[0], "summary": r[1], "tags": r[2].split(","), "source_url": r[3], "created_at": r[4]}
        for r in rows
    ]


def get_all_tags(user_id: int) -> list[tuple[str, int]]:
    """Все теги пользователя с частотой встречаемости, от самых частых к редким."""
    conn = get_connection()
    rows = conn.execute("SELECT tags FROM notes WHERE user_id = ?", (user_id,)).fetchall()
    conn.close()

    counts: dict[str, int] = {}
    for (tags_str,) in rows:
        for tag in tags_str.split(","):
            tag = tag.strip()
            if tag:
                counts[tag] = counts.get(tag, 0) + 1

    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def delete_note(user_id: int, note_id: int) -> bool:
    """Удалить заметку и её эмбеддинг. Только если она принадлежит этому user_id
    (иначе один пользователь мог бы удалить чужую заметку, подобрав id)."""
    conn = get_connection()
    cur = conn.execute("DELETE FROM notes WHERE id = ? AND user_id = ?", (note_id, user_id))
    deleted = cur.rowcount > 0
    if deleted:
        conn.execute("DELETE FROM notes_vec WHERE note_id = ?", (note_id,))
    conn.commit()
    conn.close()
    return deleted


def update_note_summary(user_id: int, note_id: int, new_summary: str) -> bool:
    """Поменять саммари заметки и пересчитать эмбеддинг — иначе /search и RAG
    продолжили бы искать по старому тексту, хотя саммари уже другое."""
    conn = get_connection()
    row = conn.execute(
        "SELECT id FROM notes WHERE id = ? AND user_id = ?", (note_id, user_id)
    ).fetchone()
    if row is None:
        conn.close()
        return False

    conn.execute("UPDATE notes SET summary = ? WHERE id = ?", (new_summary, note_id))
    vector = embed_text(new_summary)
    conn.execute("DELETE FROM notes_vec WHERE note_id = ?", (note_id,))
    conn.execute("INSERT INTO notes_vec (note_id, embedding) VALUES (?, ?)", (note_id, serialize_vector(vector)))
    conn.commit()
    conn.close()
    return True


def update_note_tags(user_id: int, note_id: int, new_tags: list[str]) -> bool:
    conn = get_connection()
    cur = conn.execute(
        "UPDATE notes SET tags = ? WHERE id = ? AND user_id = ?",
        (",".join(new_tags), note_id, user_id),
    )
    updated = cur.rowcount > 0
    conn.commit()
    conn.close()
    return updated


def count_notes(user_id: int) -> int:
    conn = get_connection()
    row = conn.execute("SELECT COUNT(*) FROM notes WHERE user_id = ?", (user_id,)).fetchone()
    conn.close()
    return row[0]


# --- Планировщик: напоминания, ретроспектива, дайджест ---

def get_all_user_ids() -> list[int]:
    """Все user_id, у которых есть хотя бы одна заметка — для рассылок по расписанию."""
    conn = get_connection()
    rows = conn.execute("SELECT DISTINCT user_id FROM notes").fetchall()
    conn.close()
    return [r[0] for r in rows]


def get_note_by_id(user_id: int, note_id: int) -> dict | None:
    conn = get_connection()
    row = conn.execute(
        "SELECT id, summary, tags FROM notes WHERE id = ? AND user_id = ?", (note_id, user_id)
    ).fetchone()
    conn.close()
    if row is None:
        return None
    return {"id": row[0], "summary": row[1], "tags": row[2].split(",")}


def get_notes_from_date(user_id: int, target_date: str) -> list[dict]:
    """Заметки, созданные в конкретную календарную дату (YYYY-MM-DD) — для ретроспективы."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT id, summary, tags FROM notes WHERE user_id = ? AND date(created_at) = ?",
        (user_id, target_date),
    ).fetchall()
    conn.close()
    return [{"id": r[0], "summary": r[1], "tags": r[2].split(",")} for r in rows]


def get_notes_since(user_id: int, since_iso: str) -> list[dict]:
    """Заметки начиная с указанного момента (ISO) — для еженедельного дайджеста."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT id, summary, tags FROM notes WHERE user_id = ? AND created_at >= ?",
        (user_id, since_iso),
    ).fetchall()
    conn.close()
    return [{"id": r[0], "summary": r[1], "tags": r[2].split(",")} for r in rows]


def add_reminder(note_id: int, user_id: int, remind_at: str) -> int:
    conn = get_connection()
    cur = conn.execute(
        "INSERT INTO reminders (note_id, user_id, remind_at, sent) VALUES (?, ?, ?, 0)",
        (note_id, user_id, remind_at),
    )
    conn.commit()
    reminder_id = cur.lastrowid
    conn.close()
    return reminder_id


def get_pending_reminders() -> list[dict]:
    """Ещё не отправленные напоминания — используется при старте бота, чтобы
    заново поставить их в планировщик (сам APScheduler ничего не хранит
    между перезапусками процесса — истина только в базе)."""
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT reminders.id, reminders.note_id, reminders.user_id, reminders.remind_at
        FROM reminders
        WHERE reminders.sent = 0
        """
    ).fetchall()
    conn.close()
    return [{"id": r[0], "note_id": r[1], "user_id": r[2], "remind_at": r[3]} for r in rows]


def mark_reminder_sent(reminder_id: int) -> None:
    conn = get_connection()
    conn.execute("UPDATE reminders SET sent = 1 WHERE id = ?", (reminder_id,))
    conn.commit()
    conn.close()


# --- Проактивное предложение "собери статью по накопившейся теме" ---

def get_tag_note_count(user_id: int, tag: str) -> int:
    """Сколько заметок пользователя реально имеют именно этот тег (точное
    совпадение, не подстрока — иначе 'python' поймал бы и 'pythonic')."""
    conn = get_connection()
    rows = conn.execute("SELECT tags FROM notes WHERE user_id = ?", (user_id,)).fetchall()
    conn.close()
    count = 0
    for (tags_str,) in rows:
        tags = [t.strip() for t in tags_str.split(",")]
        if tag in tags:
            count += 1
    return count


def get_last_topic_suggestion(user_id: int, tag: str) -> dict | None:
    """Последнее предложение по этому тегу этому пользователю, если было."""
    conn = get_connection()
    row = conn.execute(
        """
        SELECT note_count_at_suggestion, suggested_at
        FROM topic_suggestions
        WHERE user_id = ? AND tag = ?
        ORDER BY suggested_at DESC
        LIMIT 1
        """,
        (user_id, tag),
    ).fetchone()
    conn.close()
    if row is None:
        return None
    return {"note_count_at_suggestion": row[0], "suggested_at": row[1]}


def record_topic_suggestion(user_id: int, tag: str, note_count: int) -> None:
    conn = get_connection()
    conn.execute(
        "INSERT INTO topic_suggestions (user_id, tag, note_count_at_suggestion, suggested_at) "
        "VALUES (?, ?, ?, ?)",
        (user_id, tag, note_count, _utcnow().isoformat()),
    )
    conn.commit()
    conn.close()
