#!/usr/bin/env bash
# Run ON THE VM, from inside the copied project folder:
#   cd ~/model-lake-modular && bash vm_setup/setup_vm.sh
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== 1. Machine check =="
nvidia-smi || echo "WARNING: nvidia-smi not found - no GPU visible"
python3 --version || true
df -h ~ | tail -1

echo "== 2. Python environment (Python 3.10, name: model-lake) =="
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda env list | grep -q '^model-lake ' || conda create -y -n model-lake python=3.10
  conda activate model-lake
else
  echo "conda not found -> using a venv in .venv"
  python3 -m venv .venv
  source .venv/bin/activate
fi
python -m pip install --upgrade pip

echo "== 3. PyTorch (CUDA wheels from PyPI) =="
pip install torch torchvision torchaudio

echo "== 4. Project dependencies =="
pip install -r vm_setup/requirements-vm.txt

echo "== 5. Config =="
if [ ! -f .env ]; then
  cp .env.sample .env
  echo "Created .env from .env.sample - EDIT IT (HF_TOKEN, AWS_*, OLLAMA_URL, MLFLOW_TRACKING_URI)"
fi
mkdir -p logs data/distillation data/harvester_jobs distilled_models

echo "== 6. Sanity check =="
python - <<'PY'
import torch, streamlit, transformers, mlflow
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available(),
      "| gpus:", torch.cuda.device_count())
print("streamlit", streamlit.__version__, "| transformers", transformers.__version__, "| mlflow", mlflow.__version__)
PY
echo "Done. Start the dashboard with: bash vm_setup/start_dashboard.sh"
