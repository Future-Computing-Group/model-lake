# Model Lake on the 5GTN VM (`localai-ai.network.test`)

Assumes the one-time pomerium-cli + `~/.ssh/config` setup from your access notes is done.
Remember the host is **`localai-ai`** (with `-ai`).

## 1. Copy the project (run on your PC, in a normal terminal)

Run from the folder that *contains* `model-lake-modular`
(`/home/atif/Desktop/summer-internship`). A browser tab will ask for 5GTN login + 2FA.

```bash
cd /home/atif/Desktop/summer-internship
rsync -avz --progress \
  --exclude '__pycache__' --exclude '.git' --exclude 'logs' \
  --exclude 'distilled_models' --exclude 'data/distillation' --exclude 'data/harvester_jobs' \
  model-lake-modular abashir24@localai-ai.network.test:~/
```

- This includes your `.env` (secrets travel over SSH; they are not in git). Review it afterwards, see step 3.
- It skips `.git`, caches, logs and the big `distilled_models/` + `data/distillation/` folders. Your small
  `data/model_lake.db` and `registry.json` do go along. If you want old distilled models too, add them later with
  `rsync -avz model-lake-modular/distilled_models abashir24@localai-ai.network.test:~/model-lake-modular/`.
- If `rsync` is missing on either side, use `scp -r` (it will copy everything, caches included).
- Alternative for ongoing work: `git clone` your GitLab repo on the VM and `git pull` after each push (needs an SSH key or token on the VM).

## 2. Install (run on the VM)

```bash
ssh abashir24@localai-ai.network.test
cd ~/model-lake-modular
bash vm_setup/setup_vm.sh
```

This checks the GPU, creates a Python 3.10 env `model-lake` (conda if present, else `.venv`),
installs PyTorch (CUDA wheels), installs the rest from `vm_setup/requirements-vm.txt`, and prints a sanity check.
It needs the VM to reach PyPI; if pip fails with network errors, the VM is probably behind the same allowlist
and you should ask 5gtn-admin@oulu.fi for a PyPI mirror/proxy.

> Why not `conda env create -f environmet.yml`? That file is an exact export from your laptop (CUDA 13.3 builds,
> `prefix: /home/atif/...`), so it usually will not solve on another machine. The pip list was extracted from it instead.
> You can still try it first: `conda env create -f environmet.yml -n model-lake`.

## 3. Fix `.env` for the VM

```bash
nano ~/model-lake-modular/.env
```

Your laptop `.env` points at tunnels that exist only on your laptop:

| Variable | Laptop value | On the VM |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11435` (SSH tunnel to a CSC VM) | `http://localhost:11434` if you run Ollama on this VM, otherwise keep the CSC tunnel running from the VM (needs outbound SSH) |
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` (`oc port-forward`) | Run MLflow locally on the VM (`mlflow server --host 127.0.0.1 --port 5000`) or keep a tunnel |
| `AWS_*`, `HF_TOKEN` | Allas (`https://a3s.fi`) keys | Unchanged, if the VM can reach `a3s.fi` and huggingface.co |

## 4. Run

```bash
cd ~/model-lake-modular
bash vm_setup/start_dashboard.sh        # Streamlit on 127.0.0.1:8501 in the background
python main.py                           # or the CLI harvester (needs conda env / venv active)
```

Workers from your README work the same way, e.g. `python -m evaluation.worker`.
For anything long-running use `tmux` (or `nohup ... &`) so it survives you disconnecting.

## 5. Open the dashboard from your PC

In a **second, separate** terminal on your PC (no prompt appears, that is normal):

```bash
ssh -N -L 8501:localhost:8501 abashir24@localai-ai.network.test
```

Then browse to <http://localhost:8501>.

## Not covered (and why)

- **Kubernetes/Minikube deployments** (`deployment/`, README section 17) need Docker + Minikube on the VM and the hardcoded
  mount path `/home/atif/Desktop/...` changed. Skip unless you need that part.
- **Rahti (`oc`), Puhti, Roihu** access: those logins use your own CSC credentials; set them up on the VM only if the VM is going to drive them.
- **vLLM** (README section 15): `pip install vllm` into a *separate* env, since it pins its own torch.
