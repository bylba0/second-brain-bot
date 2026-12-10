#!/usr/bin/env bash
# Интерактивная настройка second-brain-bot — создаёт .env без ручного редактирования.
# Запускать из папки проекта: ./setup.sh
set -e

echo "=== Настройка second-brain-bot ==="
echo

if [ -f .env ]; then
    read -r -p ".env уже существует — перезаписать? (y/N) " overwrite
    if [[ "$overwrite" != "y" && "$overwrite" != "Y" ]]; then
        echo "Оставляю существующий .env как есть."
        exit 0
    fi
fi

read -r -p "Telegram-токен бота (получить у @BotFather): " TELEGRAM_BOT_TOKEN
while [ -z "$TELEGRAM_BOT_TOKEN" ]; do
    read -r -p "Токен обязателен, повтори: " TELEGRAM_BOT_TOKEN
done

echo
echo "Какой провайдер использовать для саммаризации?"
echo "  1) Gemini       — нужен ключ (Google AI Studio)"
echo "  2) OpenAI/ChatGPT — нужен ключ"
echo "  3) Anthropic/Claude — нужен ключ"
echo "  4) Ollama — своя локальная модель, без ключа (Ollama должна быть уже установлена на этой машине)"
echo "  5) Codex CLI — свой аккаунт ChatGPT вместо платного API (даже бесплатный подойдёт; нужны npm + codex login)"
read -r -p "Выбери 1-5 [4]: " PROVIDER_CHOICE
PROVIDER_CHOICE=${PROVIDER_CHOICE:-4}

GEMINI_API_KEY=""
OPENAI_API_KEY=""
ANTHROPIC_API_KEY=""
LLM_PROVIDER="ollama"

case "$PROVIDER_CHOICE" in
    1)
        LLM_PROVIDER="gemini"
        read -r -p "GEMINI_API_KEY: " GEMINI_API_KEY
        ;;
    2)
        LLM_PROVIDER="openai"
        read -r -p "OPENAI_API_KEY: " OPENAI_API_KEY
        ;;
    3)
        LLM_PROVIDER="anthropic"
        read -r -p "ANTHROPIC_API_KEY: " ANTHROPIC_API_KEY
        ;;
    5)
        LLM_PROVIDER="codex"
        echo
        echo "Ок, Codex CLI. Ключа не нужно — авторизация через твою подписку."
        echo "Если ещё не поставлен на этой машине:"
        echo "  npm install -g @openai/codex"
        echo "  codex login   # вход через свой аккаунт ChatGPT (даже бесплатный подойдёт)"
        ;;
    *)
        LLM_PROVIDER="ollama"
        echo
        echo "Ок, Ollama. Если ещё не поставлена на этой машине:"
        echo "  curl -fsSL https://ollama.com/install.sh | sh"
        echo "  ollama pull qwen2.5:1.5b"
        ;;
esac

echo
echo "Ещё ключи можно добавить сразу — тогда в Telegram (/provider) появятся"
echo "кнопки переключения между всеми ими, без правки .env потом."

if [ "$PROVIDER_CHOICE" != "1" ]; then
    read -r -p "Добавить ещё GEMINI_API_KEY? (Enter — пропустить): " EXTRA_GEMINI
    GEMINI_API_KEY=${GEMINI_API_KEY:-$EXTRA_GEMINI}
fi
if [ "$PROVIDER_CHOICE" != "2" ]; then
    read -r -p "Добавить ещё OPENAI_API_KEY? (Enter — пропустить): " EXTRA_OPENAI
    OPENAI_API_KEY=${OPENAI_API_KEY:-$EXTRA_OPENAI}
fi
if [ "$PROVIDER_CHOICE" != "3" ]; then
    read -r -p "Добавить ещё ANTHROPIC_API_KEY? (Enter — пропустить): " EXTRA_ANTHROPIC
    ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY:-$EXTRA_ANTHROPIC}
fi

echo
echo "Ограничить переключение провайдера (/provider) только собой?"
echo "Иначе переключать сможет любой, кто пишет боту — ок для бота на одного человека,"
echo "но важно, если ботом пользуется несколько людей одновременно (заметки у них всё"
echo "равно разные — общий только сам выбор LLM-провайдера)."
read -r -p "Свой Telegram id (узнать у @userinfobot), Enter — чтобы пропустить: " ADMIN_TELEGRAM_ID

cat > .env << EOF
TELEGRAM_BOT_TOKEN=$TELEGRAM_BOT_TOKEN

ADMIN_TELEGRAM_ID=$ADMIN_TELEGRAM_ID

LLM_PROVIDER=$LLM_PROVIDER

GEMINI_API_KEY=$GEMINI_API_KEY
OPENAI_API_KEY=$OPENAI_API_KEY
ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY

OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=qwen2.5:1.5b
OLLAMA_VISION_MODEL=moondream
OLLAMA_NUM_CTX=4096

WHISPER_MODEL_SIZE=small
WHISPER_LANGUAGE=ru

# DB_PATH намеренно не пишем сюда: в Docker он берётся из Dockerfile
# (/app/data — переживает пересборку), а без Docker — из дефолта в config.py.
# Если тут прописать DB_PATH, он перебьёт даже докеровский путь.
EOF

echo
echo "Готово — .env создан."
echo
echo "Дальше:"
echo "  Через Docker:  docker compose up -d --build"
echo "  Без Docker:    python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt"
echo "                 ./install-service.sh   (поднимет бота как systemd-сервис — не убьётся"
echo "                                          при закрытии консоли)"
