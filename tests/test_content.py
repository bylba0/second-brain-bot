"""Тесты content.py: извлечение ссылок из текста, защита от SSRF в
fetch_page_text, извлечение текста из файлов (PDF/Word/PowerPoint/Excel).
"""
import content


# --- extract_url ---

def test_extract_url_finds_link_in_text():
    assert content.extract_url("посмотри https://example.com/page интересно") == "https://example.com/page"


def test_extract_url_returns_none_without_link():
    assert content.extract_url("просто текст без ссылок") is None


# --- Защита от SSRF (_is_safe_url) ---

def test_is_safe_url_blocks_loopback():
    assert content._is_safe_url("http://127.0.0.1/") is False
    assert content._is_safe_url("http://localhost/") is False


def test_is_safe_url_blocks_cloud_metadata_endpoint():
    """169.254.169.254 — стандартный адрес metadata-сервиса на многих
    облаках (AWS/GCP/Azure), там могут лежать чувствительные учётные данные."""
    assert content._is_safe_url("http://169.254.169.254/latest/meta-data/") is False


def test_is_safe_url_blocks_private_networks():
    assert content._is_safe_url("http://192.168.1.1/") is False
    assert content._is_safe_url("http://10.0.0.5/") is False
    assert content._is_safe_url("http://172.16.0.1/") is False


def test_is_safe_url_blocks_non_http_scheme():
    assert content._is_safe_url("ftp://8.8.8.8/") is False
    assert content._is_safe_url("file:///etc/passwd") is False


def test_is_safe_url_allows_public_ip():
    # Реальные публичные IP (не домены — не зависим от DNS в тестовом окружении)
    assert content._is_safe_url("http://8.8.8.8/") is True
    assert content._is_safe_url("https://1.1.1.1/") is True


def test_is_safe_url_rejects_malformed_url():
    assert content._is_safe_url("не url вообще") is False
    assert content._is_safe_url("") is False


def test_fetch_page_text_refuses_unsafe_url_without_network_call(monkeypatch):
    """fetch_page_text должна отказаться ДО похода в сеть — если бы дошла
    до requests.get, тест бы упал (мы его вообще не мокаем здесь)."""
    called = {"n": 0}

    def boom(*a, **k):
        called["n"] += 1
        raise AssertionError("не должно было дойти до реального запроса")

    monkeypatch.setattr(content.requests, "get", boom)
    result = content.fetch_page_text("http://169.254.169.254/latest/meta-data/")
    assert result == ""
    assert called["n"] == 0


# --- Извлечение текста из офисных форматов ---

def test_extract_docx_text_including_tables():
    from io import BytesIO

    from docx import Document

    doc = Document()
    doc.add_paragraph("Курсовая работа")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Параметр"
    table.rows[0].cells[1].text = "Значение"
    buf = BytesIO()
    doc.save(buf)

    result = content.extract_file_text("файл.docx", buf.getvalue())
    assert result is not None
    assert "Курсовая работа" in result
    assert "Параметр | Значение" in result


def test_extract_file_text_unsupported_extension_returns_none():
    assert content.extract_file_text("архив.zip", b"PK\x03\x04fake") is None


def test_extract_file_text_corrupted_file_returns_none_not_raises():
    assert content.extract_file_text("битый.docx", b"garbage not a real docx") is None


# --- extract_video_frame на реальных видео (сгенерированы ffmpeg) ---

def _make_silent_video(path: str) -> None:
    import subprocess

    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=1:size=320x240:rate=5", "-an", path],
        check=True,
        capture_output=True,
    )


def test_extract_video_frame_from_real_silent_video(tmp_path):
    video_path = str(tmp_path / "silent.mp4")
    _make_silent_video(video_path)

    frame = content.extract_video_frame(video_path)
    assert frame is not None
    assert frame[:2] == b"\xff\xd8"  # JPEG magic bytes — реальный валидный JPEG


def test_extract_video_frame_returns_none_for_garbage_file(tmp_path):
    garbage_path = str(tmp_path / "garbage.mp4")
    with open(garbage_path, "wb") as f:
        f.write(b"not a real video file at all")

    assert content.extract_video_frame(garbage_path) is None


def test_extract_video_frame_returns_none_for_missing_file():
    assert content.extract_video_frame("/no/such/file.mp4") is None


def test_fetch_page_text_never_raises_on_malformed_html(monkeypatch):
    """Реальный пробел: раньше try/except был только вокруг самого HTTP-запроса,
    не вокруг разбора HTML — если бы парсинг страницы сбоил, исключение ушло бы
    наружу необработанным."""

    class FakeResp:
        status_code = 200
        text = "\x00\x01\x02 совсем не html, случайные байты \xff\xfe"

        def raise_for_status(self):
            pass

    monkeypatch.setattr(content.requests, "get", lambda *a, **k: FakeResp())
    result = content.fetch_page_text("http://8.8.8.8/")
    assert result == ""  # не упало, просто ничего не смогло вытащить


def test_fetch_page_text_truncates_to_8000_chars(monkeypatch):
    class FakeResp:
        status_code = 200
        text = "<p>" + "слово " * 3000 + "</p>"

        def raise_for_status(self):
            pass

    monkeypatch.setattr(content.requests, "get", lambda *a, **k: FakeResp())
    result = content.fetch_page_text("http://8.8.8.8/")
    assert len(result) <= 8000
