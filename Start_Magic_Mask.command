#!/bin/bash
# Launch Magic Mask Studio (double-click me in Finder)
# 雙擊這個檔案即可啟動 Magic Mask Studio

cd "$(dirname "$0")"

echo "======================================"
echo "    Starting Magic Mask Studio...     "
echo "======================================"

if [ ! -d "venv" ]; then
    echo "ERROR: virtual environment (venv) not found."
    echo "Please run ./setup.sh in Terminal first to install dependencies."
    echo ""
    echo "錯誤：找不到虛擬環境 (venv)。"
    echo "請先在終端機執行 ./setup.sh 來安裝所需的套件！"
    read -p "Press any key to close... (按任意鍵關閉此視窗)"
    exit 1
fi

./venv/bin/python scripts/sam2_magic_mask.py
