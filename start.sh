#!/bin/bash
# Скрипт быстрого запуска приложения

# Проверка наличия виртуального окружения
if [ ! -d "venv" ]; then
    echo "📦 Создание виртуального окружения..."
    python3 -m venv venv
    echo "✅ Виртуальное окружение создано!"
    echo ""
fi

# Активация виртуального окружения
echo "🔧 Активация виртуального окружения..."
source venv/bin/activate

# Установка зависимостей
echo "🚀 Установка зависимостей..."
pip install --upgrade pip
pip install -r requirements.txt

echo ""
echo "✅ Зависимости установлены!"
echo ""
echo "📊 Запуск приложения..."
echo "🌐 Приложение откроется в браузере по адресу http://localhost:8501"
echo ""

streamlit run app.py
