#!/usr/bin/env bash
# One-time build of the Dutch word2vec vector store used by the app.
# Downloads the spaCy model nl_core_news_lg (~568 MB) and trims it to a
# compact float16 store (~90 MB) in model/. Only needed once per machine.
#
# Usage:  ./build_model.sh [num_words]   (default 150000)
set -euo pipefail
cd "$(dirname "$0")"

WORDS="${1:-150000}"

if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-dev.txt
python -m spacy download nl_core_news_lg
python tools/extract_model.py "$WORDS"
echo
echo "Klaar. Start de app met:  ./run.sh"
