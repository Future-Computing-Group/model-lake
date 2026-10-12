#!/usr/bin/env bash
# Run ON THE VM. Starts the Streamlit dashboard in the background, bound to localhost only
# (reach it from your PC through the SSH tunnel, see SETUP.md).
set -euo pipefail
cd "$(dirname "$0")/.."

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"; conda activate model-lake
else
  source .venv/bin/activate
fi

mkdir -p logs
nohup streamlit run dashboard/app.py \
  --server.address 127.0.0.1 --server.port 8501 --server.headless true \
  > logs/dashboard.out 2>&1 &
echo $! > logs/dashboard.pid
echo "Dashboard started (pid $(cat logs/dashboard.pid)). Log: logs/dashboard.out"
echo "Stop with: kill \$(cat logs/dashboard.pid)"
