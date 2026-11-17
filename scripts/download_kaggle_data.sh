#!/usr/bin/env bash
set -e

DEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/raw"
mkdir -p "$DEST_DIR"

echo "=== Name That LLM: Завантаження офіційного датасету з Kaggle ==="

# Check Kaggle authentication
if ! kaggle competitions list -s "name-that-llm" >/dev/null 2>&1; then
    echo "⚠️  Помилка авторизації в Kaggle API!"
    echo ""
    echo "Для завантаження даних виконайте ОДНУ з наступних дій:"
    echo "1. Запустіть швидку авторизацію через браузер:"
    echo "      kaggle auth login"
    echo ""
    echo "2. АБО створіть токен на https://www.kaggle.com/settings (кнопка 'Create New Token')"
    echo "   і помістіть файл 'kaggle.json' у папку ~/.kaggle/:"
    echo "      mkdir -p ~/.kaggle"
    echo "      cp ~/Downloads/kaggle.json ~/.kaggle/kaggle.json"
    echo "      chmod 600 ~/.kaggle/kaggle.json"
    echo ""
    echo "3. Також переконайтеся, що ви прийняли правила змагання:"
    echo "      https://www.kaggle.com/competitions/name-that-llm/rules"
    exit 1
fi

echo "✅ Авторизація успішна. Завантажуємо архів 'name-that-llm' у $DEST_DIR..."
kaggle competitions download -c name-that-llm -p "$DEST_DIR"

if [ -f "$DEST_DIR/name-that-llm.zip" ]; then
    echo "📦 Розпаковуємо архів..."
    unzip -o "$DEST_DIR/name-that-llm.zip" -d "$DEST_DIR"
    rm -f "$DEST_DIR/name-that-llm.zip"
    echo "🎉 Успішно! Файли датасету готові в $DEST_DIR:"
    ls -lh "$DEST_DIR"
fi
