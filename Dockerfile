FROM python:3.11-slim

WORKDIR /app

# build-essential — сборка некоторых зависимостей (sentence-transformers и т.п.)
# ffmpeg — подстраховка для faster-whisper/PyAV при декодировании голосовых и видео
# nodejs/npm — только для провайдера codex (ChatGPT-подписка вместо API-ключа);
# если codex не используешь, эти пакеты просто не пригодятся, но лишними не мешают
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ffmpeg \
        nodejs \
        npm \
    && rm -rf /var/lib/apt/lists/* \
    && npm install -g @openai/codex

COPY requirements.txt .
# CPU-only torch — без этого sentence-transformers притащит полную CUDA-сборку
# (ненужные nvidia-*/triton пакеты, дольше собирается образ и дольше стартует бот)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# База данных и кэш модели эмбеддингов должны лежать в volume (см. docker-compose.yml),
# иначе при пересборке контейнера заметки и скачанная модель потеряются
ENV DB_PATH=/app/data/second_brain.db
RUN mkdir -p /app/data

# Непривилегированный пользователь вместо root внутри контейнера — на случай
# уязвимости в одной из библиотек, что парсят присланные файлы (PDF/Word/
# PowerPoint/Excel), меньше прав достанется тому, кто ей воспользуется.
# UID 1000 — обычно первый обычный пользователь на большинстве Linux-систем,
# что упрощает совпадение прав с хостом. Если апгрейдишь существующий
# деплой (не с нуля) — см. раздел про миграцию в README, нужно один раз
# поправить владельца папок data/ и codex-auth/ на хосте.
RUN useradd --uid 1000 --create-home --shell /bin/bash app \
    && chown -R app:app /app
USER app
ENV HOME=/home/app

CMD ["python", "bot.py"]
