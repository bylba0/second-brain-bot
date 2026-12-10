"""Тесты хранилища заметок: сохранение, поиск, удаление, теги, напоминания."""
from datetime import datetime, timedelta, timezone


def test_save_and_list_recent_notes(fresh_db):
    fresh_db.save_note(1, "raw1", "заметка1", ["тег1"], None)
    fresh_db.save_note(1, "raw2", "заметка2", ["тег2"], None)
    fresh_db.save_note(2, "raw3", "чужая заметка", ["тег3"], None)

    notes = fresh_db.list_recent_notes(1)
    assert len(notes) == 2
    assert notes[0]["summary"] == "заметка2"  # свежие сначала


def test_search_notes_finds_by_meaning(fresh_db):
    fresh_db.save_note(1, "raw", "заметка про роботов", ["роботы"], None)
    results = fresh_db.search_notes(1, "роботы")
    assert len(results) == 1
    assert results[0]["summary"] == "заметка про роботов"


def test_delete_note_respects_ownership(fresh_db):
    note_id = fresh_db.save_note(100, "raw", "своя", ["тег"], None)
    assert fresh_db.delete_note(200, note_id) is False, "нельзя удалить чужую заметку"
    assert fresh_db.delete_note(100, note_id) is True, "свою — можно"
    assert fresh_db.delete_note(100, note_id) is False, "повторное удаление — уже нет такой"


def test_count_notes_per_user(fresh_db):
    fresh_db.save_note(1, "r", "s", ["t"], None)
    fresh_db.save_note(1, "r", "s", ["t"], None)
    fresh_db.save_note(2, "r", "s", ["t"], None)
    assert fresh_db.count_notes(1) == 2
    assert fresh_db.count_notes(2) == 1


def test_get_all_tags_counts_frequency_per_user(fresh_db):
    fresh_db.save_note(1, "r", "s", ["роботы", "работа"], None)
    fresh_db.save_note(1, "r", "s", ["роботы", "наука"], None)
    fresh_db.save_note(1, "r", "s", ["работа"], None)
    fresh_db.save_note(2, "r", "s", ["чужой_тег"], None)

    tags = fresh_db.get_all_tags(1)
    assert tags == [("работа", 2), ("роботы", 2), ("наука", 1)]


def test_get_all_user_ids_returns_distinct_users(fresh_db):
    fresh_db.save_note(100, "r", "s", ["t"], None)
    fresh_db.save_note(200, "r", "s", ["t"], None)
    fresh_db.save_note(100, "r", "s", ["t"], None)
    assert set(fresh_db.get_all_user_ids()) == {100, 200}


def test_get_note_by_id_respects_ownership(fresh_db):
    note_id = fresh_db.save_note(1, "r", "заметка", ["t"], None)
    assert fresh_db.get_note_by_id(1, note_id)["summary"] == "заметка"
    assert fresh_db.get_note_by_id(2, note_id) is None


def test_get_notes_from_date_for_retrospective(fresh_db):
    note_id = fresh_db.save_note(1, "r", "год назад", ["t"], None)
    year_ago = (datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=365)).isoformat()
    conn = fresh_db.get_connection()
    conn.execute("UPDATE notes SET created_at = ? WHERE id = ?", (year_ago, note_id))
    conn.commit()
    conn.close()

    target = (datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=365)).date().isoformat()
    notes = fresh_db.get_notes_from_date(1, target)
    assert len(notes) == 1
    assert notes[0]["summary"] == "год назад"


def test_get_notes_since_for_digest(fresh_db):
    old_id = fresh_db.save_note(1, "r", "старая", ["t"], None)
    fresh_db.save_note(1, "r", "свежая", ["t"], None)

    year_ago = (datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=365)).isoformat()
    conn = fresh_db.get_connection()
    conn.execute("UPDATE notes SET created_at = ? WHERE id = ?", (year_ago, old_id))
    conn.commit()
    conn.close()

    since = (datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=7)).isoformat()
    notes = fresh_db.get_notes_since(1, since)
    assert len(notes) == 1
    assert notes[0]["summary"] == "свежая"


def test_reminders_lifecycle(fresh_db):
    note_id = fresh_db.save_note(1, "r", "заметка", ["t"], None)
    remind_at = (datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(days=3)).isoformat()

    reminder_id = fresh_db.add_reminder(note_id, 1, remind_at)
    pending = fresh_db.get_pending_reminders()
    assert len(pending) == 1
    assert pending[0]["id"] == reminder_id
    assert pending[0]["note_id"] == note_id

    fresh_db.mark_reminder_sent(reminder_id)
    assert fresh_db.get_pending_reminders() == []


def test_settings_get_and_set(fresh_db):
    assert fresh_db.get_setting("llm_provider", "default") == "default"
    fresh_db.set_setting("llm_provider", "openai")
    assert fresh_db.get_setting("llm_provider") == "openai"
