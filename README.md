# Model Lake: Quick Start

Run every command from the project folder unless stated otherwise:
`/home/atif/Desktop/summer-internship/model-lake-modular`

## One-time setup (only on a new machine)

```bash
cd /home/atif/Desktop/summer-internship/model-lake-modular
conda activate model-lake
pip install torch torchvision torchaudio
pip install -r vm_setup/requirements-vm.txt
cp .env.sample .env          # then fill in HF_TOKEN and the AWS_* keys
mkdir -p logs data/distillation data/harvester_jobs distilled_models
```

## Every time you start the system

**Terminal 1: MLflow on Rahti** (leave it running)

```bash
oc login https://api.2.rahti.csc.fi:6443 --web
oc project llm-train
oc port-forward svc/mlflow-service 5000:5000 -n llm-train --context="$(oc config current-context)"
```

Run the three commands in this order. Right after `oc login` and `oc project`, the
current context is the new Rahti project, and `--context` keeps the port-forward on
Rahti even when Kubernetes is later switched to Minikube (Terminal 3). The output
`Forwarding from 127.0.0.1:5000 -> 5000` with no prompt afterwards means it is working.

**Terminal 2: Ollama tunnel to the CSC VM** (leave it running; no output is normal)

```bash
ssh -N -L 11435:127.0.0.1:11434 "ubuntu@$(grep '^OLLAMA_VM_HOST=' /home/atif/Desktop/summer-internship/model-lake-modular/.env | cut -d= -f2)"
```

The address of the VM is read from `OLLAMA_VM_HOST` in `.env`, so that it is not stored in this
repository (see `.env.sample`).

**Terminal 3: Minikube and the model mount** (leave it running)

```bash
minikube start
minikube kubectl -- config use-context minikube   # oc login switches the context to Rahti
minikube mount /home/atif/Desktop/summer-internship/model-lake-modular/distilled_models:/model-lake/models
```

**Terminal 4: Dashboard** (leave it running, then open http://localhost:8501)

```bash
cd /home/atif/Desktop/summer-internship/model-lake-modular
conda activate model-lake
streamlit run dashboard/app.py
```

**Terminal 5: Evaluation worker** (only when deployed models should be evaluated; stop with Ctrl+C)

```bash
cd /home/atif/Desktop/summer-internship/model-lake-modular
conda activate model-lake
python -m evaluation.worker
```

**Terminal 6: Check that everything is up** (run once)

```bash
curl http://localhost:5000/health          # MLflow: prints OK
curl http://localhost:11435/api/tags       # Ollama: lists llama3.2:3b
minikube kubectl -- get pods -n model-lake   # Minikube: model pods
```

Old deployments show as Disconnected after a restart because their port-forwards
have stopped. The evaluation worker reconnects them; if one stays Disconnected,
deploy it again from the dashboard.

## Runtime-signal experiment

Run in Terminal 6 once Terminals 1-3 are up (the dashboard is not needed).
Commit the code first so that the distillation records point to a clean Git commit.

```bash
cd /home/atif/Desktop/summer-internship/model-lake-modular
conda activate model-lake
minikube kubectl -- config use-context minikube
git add -A && git commit -m "Runtime-signal experiment"

python -m experiments.run_all
```

`run_all` runs every step on its own and stops when it is finished (a few hours):
it archives earlier results, prepares the models, deploys round A, evaluates it for
one cycle per question (60), deploys round B, evaluates it, stops the deployments,
generates the teacher answers and writes the results to `experiments/output/`.
If a step fails, fix the problem and continue with the step number it prints:

```bash
python -m experiments.run_all --from-step 5
```

## 2,000-prompt distillation

Run in Terminal 6 once Terminals 1-3 are up. It takes several hours (mostly the
teacher writing 2,000 answers) and stops on its own.

```bash
cd /home/atif/Desktop/summer-internship/model-lake-modular
conda activate model-lake
minikube kubectl -- config use-context minikube
git add -A && git commit -m "2,000-prompt distillation"

python -m experiments.distill_2k
```

It distils SmolLM2-135M from TinyLlama on 2,000 prompts (3 epochs) with the normal
distillation worker, compares the student before and after distillation with the
teacher on 200 held-out prompts, deploys the student and its base model, evaluates
them for 60 cycles and writes the results to `experiments/output_2k/`.
If a step fails, continue with the step number it prints:

```bash
python -m experiments.distill_2k --from-step 3
```

## MLflow-only baseline

Replays one lifecycle into a separate local MLflow store and answers the
traceability questions from MLflow alone. No terminal needs to be running, and
the MLflow server on Rahti is not used.

```bash
python -m experiments.mlflow_only_lineage
```

The answers are written to `experiments/output/mlflow_only/report.json`.

## Publishing the code and records

1. Add the VM address to `.env` once (it is read by the SSH tunnel in Terminal 2).
   The address is not written here, so that it stays out of the repository:

   ```bash
   echo "OLLAMA_VM_HOST=<address of the CSC VM>" >> .env
   ```

2. Export the records behind the thesis (Terminal 1 must be running for `--mlflow`):

   ```bash
   python -m experiments.export_records --mlflow
   git add -A && git commit -m "Export records"
   ```

3. Make a cleaned copy for publication. The original repository is not changed:

   ```bash
   pip install git-filter-repo
   bash scripts/make_public_copy.sh --gitleaks
   ```

   Follow the instructions it prints to push the copy to the Future-Computing-Group
   organisation on GitHub. Keep the repository private until the supervisor has
   checked it.

---

## 10. CSC Infrastructure and Operational Setup

Several parts of the Model Lake prototype rely on CSC infrastructure.

The commands below document the main operational setup used during development.

> **Important:**  
> Do not store private credentials, API keys, SSH private keys, or access tokens directly in this repository.  
> Commands that expose credentials should only be used locally.

---

### 10.1 Accessing Rahti with `oc`

Authenticate to CSC Rahti:

```bash
oc login https://api.2.rahti.csc.fi:6443 --web
```

Switch to the project used by the Model Lake services:

```bash
oc project llm-train
```

The current OpenShift project used during development is:

```text
llm-train
```

---

### 10.2 Accessing Puhti via SSH

Connect to Puhti:

```bash
ssh -v abashir@puhti.csc.fi
```

The CSC project/storage context used during development is:

```text
model-lake-data
```

Allas credentials configured through `rclone` can be inspected locally with:

```bash
cat ~/.config/rclone/rclone.conf
```

Copy the required Allas access values into the local environment configuration when needed.

> Do not commit the contents of `rclone.conf` to version control.

---

## 11. MLflow on CSC

MLflow can be deployed to Rahti using the provided Kubernetes/OpenShift configuration.

Apply the MLflow deployment:

```bash
oc apply -f ./k8s/mlflow-deployment-csc.yaml -n llm-train
```

Expose the MLflow service:

```bash
oc expose service mlflow-service -n llm-train --port=5000
```

Increase the route timeout:

```bash
oc annotate route mlflow-service \
    --overwrite \
    haproxy.router.openshift.io/timeout=60s \
    -n llm-train
```

Enable edge TLS termination and redirect insecure traffic:

```bash
oc patch route mlflow-service \
    -n llm-train \
    -p '{"spec":{"tls":{"insecureEdgeTerminationPolicy":"Redirect","termination":"edge"}}}'
```

### Recommended Private Access

For better security, MLflow does not need to remain publicly exposed through an OpenShift route.

Delete the public route:

```bash
oc delete route mlflow-service -n llm-train
```

Then access MLflow using local port forwarding:

```bash
oc port-forward svc/mlflow-service 5000:5000 -n llm-train
```

MLflow is then available locally at:

```text
http://localhost:5000
```

The corresponding project configuration can use:

```env
MLFLOW_TRACKING_URI=http://localhost:5000
```

---

## 12. Ollama on CSC

Ollama can also be deployed as a service in Rahti.

Apply the deployment:

```bash
oc apply -f ./k8s/ollama-deployment-csc.yaml
```

### Download a Model

For example:

```bash
oc exec deployment/ollama \
    -n llm-train \
    -- ollama pull llama3
```

### Remove a Model

```bash
oc exec -it deployment/ollama \
    -n llm-train \
    -- ollama rm llama3
```

### Forward the Ollama Service Locally

```bash
oc port-forward svc/ollama-service 11434:11434 -n llm-train
```

Ollama is then accessible locally at:

```text
http://localhost:11434
```

### Interact with the Model Directly

```bash
oc exec -it deployment/ollama \
    -n llm-train \
    -- ollama run llama3
```

---

## 13. Accessing the Ollama LLM through SSH Port Forwarding

In the current Model Lake configuration, the LLM can also run on a CSC cloud virtual machine and be exposed locally through SSH tunneling.

Create the tunnel:

```bash
ssh -N \
  -L 11435:127.0.0.1:11434 \
  "ubuntu@$(grep '^OLLAMA_VM_HOST=' /home/atif/Desktop/summer-internship/model-lake-modular/.env | cut -d= -f2)"
```

`OLLAMA_VM_HOST` in `.env` holds the address of the VM. It is kept out of the repository.

This maps:

```text
Remote Ollama:
127.0.0.1:11434
```

to:

```text
Local machine:
localhost:11435
```

The Model Lake can then use:

```env
OLLAMA_URL=http://localhost:11435
```

This was the primary access pattern used by the recommender, AI Agent, and evaluation components.

---

## 14. Accessing Other CSC Compute Resources

### Roihu GPU Machine

Connect to the configured Roihu host:

```bash
ssh roihu-gpu
```

This assumes the corresponding SSH host alias is already configured locally.

---

## 15. Running vLLM Locally

A local vLLM server can be started using:

```bash
vllm serve TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --dtype half \
    --max-model-len 2048 \
    --gpu-memory-utilization 0.70 \
    --enforce-eager \
    --no-enable-prefix-caching \
    --max-num-seqs 1 \
    --max-num-batched-tokens 2048 \
    --attention-backend FLASH_ATTN
```

The exact configuration may need to be adjusted depending on the available GPU memory and vLLM version.

---

## 16. Running Background Jobs Manually

Long-running Model Lake jobs are normally launched through the dashboard, but they can also be started manually for debugging.

### Distillation Worker

Run a queued distillation job using:

```bash
python -m distillation.worker JOB_ID
```

Replace:

```text
JOB_ID
```

with an existing distillation job identifier from the Model Lake database.

Example:

```bash
python -m distillation.worker distill_20260908_101530_ab12cd
```

---

### Continuous Evaluation Worker

Start continuous deployed-model evaluation:

```bash
python -m evaluation.worker
```

The worker continuously rotates through the evaluation prompt bank and evaluates Kubernetes-ready deployed models.

---

## 17. Minikube Model Directory Mount

The deployment subsystem expects distilled model artifacts to be accessible inside Minikube.

Mount the local distilled-model directory into Minikube:

```bash
minikube mount \
    /home/atif/Desktop/summer-internship/model-lake-modular/distilled_models:/model-lake/models
```

This maps:

```text
Host:
<project-root>/distilled_models
```

to:

```text
Minikube:
 /model-lake/models
```

The Kubernetes model-serving Pods use this mounted location to access distilled model artifacts.

The mount command must remain running while deployments depend on the mounted directory.

---

## 18. Common Operational Commands

### Select the Rahti Project

```bash
oc project llm-train
```

### Check Current OpenShift Project

```bash
oc project
```

### List Pods

```bash
oc get pods -n llm-train
```

### List Services

```bash
oc get svc -n llm-train
```

### List Routes

```bash
oc get routes -n llm-train
```

### Check Deployment Status

```bash
oc get deployments -n llm-train
```

### View Pod Logs

```bash
oc logs <pod-name> -n llm-train
```

---

## 19. Development Access Summary

During development, the main service relationships were:

```text
Local Model Lake
      │
      ├── localhost:5000
      │      ↓
      │    MLflow
      │
      ├── localhost:11435
      │      ↓
      │    Ollama / Llama 3.2
      │
      └── Minikube
             ↓
        Distilled Model Deployments