#!/usr/bin/env bash
set -e

echo "1/4 download + clean...";  uv run scripts/01_download_clean.py
echo "2/4 training tokenizer...";   uv run scripts/02_train_tokenizer.py
echo "3/4 packing...";              uv run scripts/03_pack.py
