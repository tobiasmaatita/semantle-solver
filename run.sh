#!/usr/bin/env bash
# Start the Semantle-solver web app on your home network.
# The phone connects to http://<this-machine-ip>:8000
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8000}"

if [ ! -d .venv ]; then
  python3 -m venv .venv
  ./.venv/bin/pip install --upgrade pip
  ./.venv/bin/pip install -r requirements.txt
fi

if [ ! -f model/vectors.f16.npy ]; then
  echo "Model ontbreekt. Bouw het eenmalig met:  ./build_model.sh"
  echo "(downloadt het spaCy-model en trimt het tot model/vectors.f16.npy)"
  exit 1
fi

echo "Server draait op http://0.0.0.0:${PORT}  (open op je telefoon: http://<ip-van-deze-pc>:${PORT})"
exec ./.venv/bin/uvicorn server.app:app --host 0.0.0.0 --port "${PORT}"
