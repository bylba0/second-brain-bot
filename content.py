"""Тянем и чистим текст со страницы по ссылке, и текст из файлов офисных
форматов (PDF/Word/PowerPoint/Excel) — присланных боту документом."""
import ipaddress
import re
import socket
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

_URL_RE = re.compile(r"https?://\S+")

_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SecondBrainBot/1.0)"}


def extract_url(text: str) -> str | None:
    match = _URL_RE.search(text)
    return match.group(0) if match else None


def _is_safe_url(url: str) -> bool:
    """Простая защита от SSRF — не даём боту сходить по ссылке на приватный
    или служебный адрес (localhost, локальная сеть сервера, cloud-metadata
    эндпоинты вроде 169.254.169.254 — там на некоторых облаках лежат
    чувствительные данные). Не защита от DNS rebinding (сложнее, и вряд ли
    оправдано для личного бота), но отсекает очевидные случаи — ссылку с
    прямым внутренним IP или на localhost.
    """
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return False
        hostname = parsed.hostname
        if not hostname:
            return False
        for family, _, _, _, sockaddr in socket.getaddrinfo(hostname, None):
            ip = ipaddress.ip_address(sockaddr[0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False
        return True
    except (socket.gaierror, ValueError, UnicodeError):
        return False


def fetch_page_text(url: str, timeout: int = 10) -> str:
    if not _is_safe_url(url):
        return ""

    try:
        resp = requests.get(url, headers=_HEADERS, timeout=timeout)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        text = " ".join(paragraphs)
        return text[:8000]  # достаточно для саммаризации, не тащим всю страницу
    except Exception:
        # Сеть, кривой HTML, что угодно ещё — не должно ронять весь разбор
        # заметки, просто не добавляем текст со страницы, работаем с тем,
        # что было (сама подпись/текст) без ссылки
        return ""


# --- Извлечение текста из офисных форматов ---
# Каждый экстрактор возвращает None (не поднимает исключение наружу), если
# файл повреждён/запаролен/пустой — вызывающий код тогда покажет пользователю
# понятное сообщение, а не упадёт с трейсбеком.

def _extract_pdf_text(file_bytes: bytes) -> str | None:
    try:
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages).strip()
        return text or None
    except Exception:
        return None


def _extract_docx_text(file_bytes: bytes) -> str | None:
    try:
        from docx import Document

        doc = Document(BytesIO(file_bytes))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        # текст может быть и в таблицах, не только в параграфах
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    paragraphs.append(" | ".join(cells))
        text = "\n".join(paragraphs).strip()
        return text or None
    except Exception:
        return None


def _extract_pptx_text(file_bytes: bytes) -> str | None:
    try:
        from pptx import Presentation

        prs = Presentation(BytesIO(file_bytes))
        lines = []
        for slide_num, slide in enumerate(prs.slides, start=1):
            slide_lines = []
            for shape in slide.shapes:
                if shape.has_text_frame and shape.text_frame.text.strip():
                    slide_lines.append(shape.text_frame.text.strip())
            if slide_lines:
                lines.append(f"[Слайд {slide_num}] " + " / ".join(slide_lines))
        text = "\n".join(lines).strip()
        return text or None
    except Exception:
        return None


def _extract_xlsx_text(file_bytes: bytes) -> str | None:
    try:
        import openpyxl

        wb = openpyxl.load_workbook(BytesIO(file_bytes), read_only=True, data_only=True)
        lines = []
        for sheet in wb.worksheets:
            for row in sheet.iter_rows(values_only=True):
                cells = [str(c) for c in row if c is not None]
                if cells:
                    lines.append(" | ".join(cells))
        text = "\n".join(lines).strip()
        return text or None
    except Exception:
        return None


_FILE_EXTRACTORS = {
    ".pdf": _extract_pdf_text,
    ".docx": _extract_docx_text,
    ".pptx": _extract_pptx_text,
    ".xlsx": _extract_xlsx_text,
}

OFFICE_EXTENSIONS = frozenset(_FILE_EXTRACTORS.keys())


def extract_file_text(filename: str, file_bytes: bytes) -> str | None:
    """Текст из PDF/Word/PowerPoint/Excel по расширению имени файла. None —
    расширение не входит в поддерживаемые, или извлечение не удалось (файл
    повреждён/запаролен/пустой).
    """
    ext = Path(filename).suffix.lower()
    extractor = _FILE_EXTRACTORS.get(ext)
    if extractor is None:
        return None
    return extractor(file_bytes)


def extract_video_frame(media_path: str) -> bytes | None:
    """Один кадр из видео (первый декодируемый) как JPEG-байты — для случая,
    когда в видео нет звука, но на экране есть текст/контент, который стоит
    проанализировать как картинку (тем же vision-путём, что и для фото).
    Не полноценный анализ видео — не смотрим несколько кадров и не следим
    за изменениями по времени, только один репрезентативный кадр. None —
    видео-поток не нашёлся, или извлечь кадр не получилось.
    """
    try:
        import av

        with av.open(media_path) as container:
            for frame in container.decode(video=0):
                img = frame.to_image()
                buf = BytesIO()
                img.save(buf, format="JPEG")
                return buf.getvalue()
    except Exception:
        pass
    return None
