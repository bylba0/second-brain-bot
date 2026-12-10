"""
Расшифровка голосовых и видео-сообщений в текст — локально, через faster-whisper.
Не привязано к выбору LLM_PROVIDER: работает всегда одинаково, ключей не требует,
модель качается один раз (~75 МБ для tiny) и дальше работает офлайн.

faster-whisper сам умеет декодировать звук из видео-контейнеров (через PyAV) —
отдельно вытаскивать аудио через ffmpeg не нужно, можно скормить .ogg/.mp4 напрямую.
"""
from functools import lru_cache

import av
from faster_whisper import WhisperModel

from config import WHISPER_LANGUAGE, WHISPER_MODEL_SIZE


class NoAudioTrackError(Exception):
    """Файл открылся нормально, но в нём вообще нет звуковой дорожки —
    например, немое видео. Отдельный тип, чтобы бот мог дать пользователю
    понятное сообщение вместо общего 'что-то пошло не так'.
    """


@lru_cache(maxsize=1)
def _get_model() -> WhisperModel:
    # int8 — самое экономичное по памяти квантование, для CPU без GPU достаточно
    return WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")


def _has_audio_track(media_path: str) -> bool:
    """Проверяем заранее, а не ловим по факту — сам faster-whisper/PyAV на
    файле без звука падает голым IndexError глубоко внутри, что и ловить
    неточно (мог быть по другой причине), и непонятно пользователю.
    """
    try:
        with av.open(media_path) as container:
            return len(container.streams.audio) > 0
    except Exception:
        # Не смогли даже открыть контейнер — пусть основной transcribe()
        # сам разбирается и кидает свою ошибку, тут не гадаем заранее
        return True


def transcribe(media_path: str) -> str:
    """Распознать речь в аудио/видео файле."""
    if not _has_audio_track(media_path):
        raise NoAudioTrackError("В файле нет звуковой дорожки — распознавать нечего")

    model = _get_model()
    segments, _info = model.transcribe(media_path, language=WHISPER_LANGUAGE or None)
    return " ".join(segment.text.strip() for segment in segments).strip()
