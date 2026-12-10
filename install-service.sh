#!/usr/bin/env bash
# Поднимает second-brain-bot как systemd-сервис — переживает закрытие консоли
# и перезагрузку сервера. Альтернатива Docker для тех, кто не хочет контейнер.
# Запускать из папки проекта (где лежит venv/) после setup.sh: ./install-service.sh
set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PYTHON="$PROJECT_DIR/venv/bin/python"
SERVICE_NAME="second-brain-bot"

if [ ! -x "$VENV_PYTHON" ]; then
    echo "Не найден $VENV_PYTHON"
    echo "Сначала поставь venv и зависимости:"
    echo "  python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt"
    exit 1
fi

if [ ! -f "$PROJECT_DIR/.env" ]; then
    echo "Не найден .env в $PROJECT_DIR — сначала запусти ./setup.sh"
    exit 1
fi

echo "Ставлю systemd-сервис '$SERVICE_NAME' (пользователь: $(whoami), папка: $PROJECT_DIR)..."

sudo tee "/etc/systemd/system/$SERVICE_NAME.service" > /dev/null << EOF
[Unit]
Description=second-brain-bot
After=network.target ollama.service

[Service]
Type=simple
User=$(whoami)
WorkingDirectory=$PROJECT_DIR
ExecStart=$VENV_PYTHON $PROJECT_DIR/bot.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now "$SERVICE_NAME"

echo
echo "Готово. Статус:"
sudo systemctl status "$SERVICE_NAME" --no-pager || true
echo
echo "Логи (в реальном времени): journalctl -u $SERVICE_NAME -f"
echo "Перезапустить после обновления кода: sudo systemctl restart $SERVICE_NAME"
