# Deployment Module

## 1. Purpose

The Deployment module deploys completed distilled Model Lake artifacts into a local Kubernetes environment running through Minikube.

It is responsible for:

- validating distilled model artifacts,
- exposing the artifact directory to Minikube,
- creating Kubernetes Deployments and Services,
- starting the model-serving container,
- monitoring Pod readiness,
- capturing Pod logs,
- establishing local port forwarding,
- exposing model inference endpoints,
- collecting runtime telemetry,
- and persisting deployment lifecycle information in SQLite.

The module also provides runtime inspection and automatic recovery of failed local port-forward processes.

---

## 2. High-Level Workflow

```text
Completed Distillation Artifact
           │
           ▼
Deployment Job
           │
           ▼
Background Worker
           │
           ▼
Check Minikube
           │
           ▼
Mount distilled_models/
           │
           ▼
Kubernetes Deployment
           │
           ▼
Kubernetes Service
           │
           ▼
Model Pod
           │
           ▼
FastAPI Model Server
           │
           ▼
Kubernetes Readiness
           │
           ▼
Local Port-Forward
           │
           ▼
localhost:<port>
           │
     ┌─────┼────────────┐
     ▼     ▼            ▼
 /health /generate  /telemetry
```

---

## 3. Files

```text
deployment/
├── __init__.py
├── models.py
├── database.py
├── deployer.py
├── runtime.py
└── worker.py
```

### `__init__.py`

Exports:

- `DeploymentConfig`,
- deployment-job creation,
- deployment-job retrieval.

### `models.py`

Defines the configuration used when creating a deployment job.

### `database.py`

Persists deployment lifecycle state and infrastructure metadata.

### `deployer.py`

Performs the actual Minikube/Kubernetes deployment.

### `runtime.py`

Combines persisted deployment information with live Kubernetes and model-server state.

It also repairs failed local port-forwards when requested.

### `worker.py`

Runs deployment outside Streamlit and manages worker-level logging.

---

## 4. Deployment Configuration

Each deployment is represented by a `DeploymentConfig`.

Fields include:

```text
artifact_path
distillation_job_id
namespace
replicas
local_port_start
local_port_end
job_id
```

Default namespace:

```text
model-lake
```

Default local port range:

```text
8101–8199
```

---

## 5. Source Model Artifact

The Deployment module expects a completed Hugging Face model artifact created by the Distillation module.

Typical path:

```text
distilled_models/<distillation_job_id>/
```

The artifact must exist and contain:

```text
config.json
```

Artifacts outside the project's:

```text
distilled_models/
```

directory are rejected.

This is required because the Minikube path is calculated relative to that directory.

---

## 6. Deployment Database

Deployment jobs are stored in:

```text
data/model_lake.db
```

Table:

```text
deployment_jobs
```

The database stores both lifecycle state and Kubernetes metadata.

Fields include:

```text
job_id
distillation_job_id
artifact_path
namespace
replicas
status
progress
current_stage
deployment_name
deployment_uid
service_name
service_uid
service_cluster_ip
selector
pod_names
pod_uids
local_port
port_forward_pid
minikube_mount_pid
pod_log_path
pod_log_pid
health_url
generate_url
telemetry_url
log_path
error_message
deployment_info
created_at
started_at
completed_at
```

---

## 7. Job Lifecycle

A deployment job starts as:

```text
status = queued
progress = 0
current_stage = Queued
```

When the worker starts:

```text
status = running
```

A successful deployment finishes as:

```text
status = completed
progress = 100
current_stage = Completed
```

A failed deployment stores:

```text
status = failed
current_stage = Failed
error_message = ...
```

---

## 8. SQLite Concurrency

The Deployment module enables:

```text
PRAGMA journal_mode=WAL;
```

This allows:

```text
Background Worker → write progress
Streamlit         → read progress
```

at the same time.

---

## 9. Lightweight Database Migration

The prototype includes a small migration helper.

If an existing `deployment_jobs` table is missing newer columns, the module adds them using:

```text
ALTER TABLE
```

This was introduced so older development databases can continue working as additional deployment metadata is added.

This is intentionally lightweight and is not a full database migration framework.

---

## 10. Background Deployment Worker

Deployment does not run directly inside Streamlit.

The dashboard creates a deployment job and launches:

```bash
python -m deployment.worker <job_id>
```

The worker:

1. retrieves the deployment job,
2. marks it as running,
3. creates log files,
4. starts `deploy_model()`,
5. receives progress callbacks,
6. receives metadata callbacks,
7. stores final deployment information,
8. stores failures if deployment does not complete.

---

## 11. Why Deployment Runs in a Background Process

Deployment can take a significant amount of time because the model container must:

- start,
- install dependencies,
- load the model,
- wait for Kubernetes readiness,
- and establish network access.

Running this directly in Streamlit would block the user interface.

Therefore:

```text
Streamlit
   ↓
Create Job
   ↓
Background Worker
   ↓
Deployment
```

keeps the UI responsive.

---

## 12. Deployment Logs

Two separate logs are maintained.

### Deployment Worker Log

Path:

```text
logs/deployment/<job_id>.log
```

Contains orchestration information such as:

```text
Checking Minikube
Starting model mount
Connecting to Kubernetes
Creating Deployment
Creating Service
Waiting for Pod
Starting port-forward
Verifying endpoint
```

### Model Pod Log

Path:

```text
logs/deployment/<job_id>_pod.log
```

Contains output from inside the actual model-serving container.

Examples include:

```text
Installing dependencies
Loading tokenizer
Loading model
Starting model server
Uvicorn startup
Runtime output
```

This separation makes it easier to distinguish:

```text
Infrastructure problems
```

from:

```text
Model-server problems
```

---

## 13. Minikube Requirement

Before deployment, the system verifies that Minikube is running.

Conceptually:

```bash
minikube status
```

If Minikube is unavailable, deployment fails immediately.

---

## 14. Model Directory Mount

The local directory:

```text
<project-root>/distilled_models
```

is mounted into Minikube as:

```text
/model-lake/models
```

Conceptually:

```text
Host
/home/.../model-lake-modular/distilled_models
        │
        ▼
minikube mount
        │
        ▼
Minikube VM
/model-lake/models
```

The selected model artifact is then mounted into the Kubernetes Pod.

---

## 15. Manual Minikube Mount

The same mount can also be started manually:

```bash
minikube mount \
    /home/atif/Desktop/summer-internship/model-lake-modular/distilled_models:/model-lake/models
```

The mount process must remain running while deployed Pods depend on it.

---

## 16. Kubernetes Resource Names

Deployment names are derived from the model artifact directory.

The name is converted into a Kubernetes-safe format:

- lowercase,
- underscores replaced with hyphens,
- unsupported characters removed,
- repeated hyphens collapsed,
- length restricted.

The resulting Deployment name is:

```text
distilled-<safe-model-name>
```

The Service name is:

```text
distilled-<safe-model-name>-svc
```

---

## 17. Kubernetes Namespace

The default namespace is:

```text
model-lake
```

If the namespace does not already exist, the deployment module creates it automatically.

---

## 18. Kubernetes Deployment

The model is deployed using a Kubernetes Deployment.

The current container image is:

```text
python:3.10-slim
```

The container exposes:

```text
8000
```

internally.

The Deployment uses the label:

```text
app=<deployment_name>
```

for Pod selection and Service routing.

---

## 19. Dynamic Model Server

The current prototype does not use a custom prebuilt Docker image for inference.

Instead, the Pod starts from:

```text
python:3.10-slim
```

and then:

```text
1. installs dependencies,
2. writes server.py,
3. starts the FastAPI server.
```

Runtime dependencies include:

```text
torch
transformers
fastapi
uvicorn
pydantic
psutil
```

This makes the prototype self-contained but increases Pod startup time.

---

## 20. Model Storage Inside the Pod

The selected model artifact is mounted read-only at:

```text
/models/current
```

Environment variables passed to the container include:

```text
MODEL_PATH=/models/current
MODEL_NAME=<artifact-folder-name>
```

---

## 21. Current Serving Device

The current embedded model server runs inference on:

```text
CPU
```

with:

```text
torch.float32
```

This means the current Kubernetes deployment is designed as a functional research prototype rather than a GPU-optimized serving architecture.

---

## 22. Resource Configuration

The current model container requests:

```text
CPU:    500m
Memory: 1Gi
```

and has limits of:

```text
CPU:    2
Memory: 4Gi
```

These values may need adjustment for larger student models.

---

## 23. Readiness Probe

Kubernetes uses:

```text
GET /health
```

on:

```text
port 8000
```

to determine application readiness.

Therefore:

```text
Pod created
    ↓
Container starts
    ↓
Dependencies install
    ↓
Model loads
    ↓
FastAPI starts
    ↓
/health returns 200
    ↓
Pod Ready=True
```

A Pod can exist and even have a running container before it becomes Ready.

---

## 24. Pod Creation vs Pod Readiness

These are deliberately handled as separate stages.

### Pod creation

Means:

```text
A Kubernetes Pod object exists.
```

### Pod readiness

Means:

```text
The model application inside the Pod is serving /health successfully.
```

This separation allows the deployment system to start following Pod logs before the model has finished loading.

---

## 25. Resilient Pod Log Follower

A direct:

```bash
kubectl logs -f
```

may fail if the Pod exists but the model container is still in:

```text
ContainerCreating
```

The Deployment module therefore starts a background shell process that:

```text
1. checks whether the Pod exists,
2. waits for model-container to enter Running,
3. attaches kubectl logs -f,
4. retries if the log stream ends unexpectedly,
5. exits if the Pod is deleted.
```

This provides more reliable live Pod logging.

---

## 26. Kubernetes Service

A ClusterIP Service is created for each model.

Conceptually:

```text
Service Port 80
      ↓
Pod Port 8000
```

The Service uses the same application label as the Deployment.

---

## 27. Local Port Allocation

After Kubernetes reports the Deployment ready, the module finds an available local port.

Default range:

```text
8101–8199
```

The first available port is selected.

Example:

```text
8101
8102
8103
...
```

This allows multiple deployed models to be exposed simultaneously.

---

## 28. Local Port Forwarding

A Kubernetes port-forward maps the selected localhost port to Service port 80.

Example:

```text
localhost:8101
       ↓
Kubernetes Service:80
       ↓
model-container:8000
```

This allows the local Streamlit application and Evaluation module to communicate with the Kubernetes deployment.

---

## 29. Model Server Endpoints

Each deployed model exposes three endpoints.

### `/health`

Method:

```text
GET
```

Purpose:

- Kubernetes readiness,
- local connectivity testing.

Example response:

```json
{
    "status": "ready",
    "model": "distill_..."
}
```

---

### `/generate`

Method:

```text
POST
```

Purpose:

- model inference.

Example request:

```json
{
    "text": "What is machine learning?",
    "max_new_tokens": 60
}
```

Example response:

```json
{
    "model": "distill_...",
    "response": "...",
    "inference_time_seconds": 1.234
}
```

---

### `/telemetry`

Method:

```text
GET
```

Purpose:

- lightweight runtime monitoring.

Returned information includes:

```text
model
uptime_seconds
total_requests
total_errors
last_inference_duration_seconds
process_cpu_percent
last_generation_cpu_percent
process_memory_rss_mib
```

The CPU and memory figures describe the model-server process, not the whole container. `process_cpu_percent` is sampled over 0.1 s when the telemetry endpoint is called, usually between generations, and `last_generation_cpu_percent` is the average CPU utilization during the most recent generation, computed from the CPU time of the process. Both are given in percent of one core and can exceed 100%. `process_memory_rss_mib` is the resident set size in MiB.

Servers deployed before these fields were renamed report the first and last figures as `container_cpu_percent` and `container_memory_rss_mb`. The evaluation worker and the dashboard read both names.

---

## 30. Inference Prompt Format

The deployed distilled model receives prompts using the same basic structure used during response-only distillation:

```text
### Instruction:
<request>

### Response:
```

This helps align inference formatting with the student's training format.

---

## 31. Response Cleaning

Because the student was trained with structured instruction/response examples, it may occasionally continue generating another section such as:

```text
### Instruction:
```

or:

```text
### Response:
```

The server detects known continuation markers and cuts the response at the first one found.

This reduces unwanted repeated synthetic-format content.

---

## 32. Generation Settings

The current server uses generation parameters including:

```text
do_sample = True
temperature = 0.6
top_p = 0.9
repetition_penalty = 1.1
```

The caller controls:

```text
max_new_tokens
```

---

## 33. Telemetry CPU Interpretation

CPU telemetry is obtained from the model-server process.

The value can exceed:

```text
100%
```

because process-level CPU utilization may represent consumption across multiple CPU cores.

Therefore, values above 100% do not automatically indicate an error.

---

## 34. Runtime Module

`runtime.py` combines stored deployment metadata with live system state.

It gathers information from:

```text
SQLite
Kubernetes Deployment
Kubernetes Pods
Local process state
Local TCP port
/health
/telemetry
```

The result provides a current runtime view for each deployed model.

---

## 35. Persisted State vs Live State

The Deployment database records what was created.

Example:

```text
deployment_name
service_name
local_port
stored PID
```

But these values do not guarantee that the infrastructure is still healthy.

Therefore the runtime module supplements them with live checks.

Conceptually:

```text
Persisted Database State
          +
Live Kubernetes State
          +
Live Local Connectivity
          +
Application Health
          ↓
Current Runtime State
```

---

## 36. Runtime Status Values

The runtime module derives a user-facing status.

### Running

```text
Pod Ready=True
AND
/health reachable
```

### Disconnected

```text
Pod Ready=True
BUT
local /health unreachable
```

This usually indicates a failed port-forward rather than a failed model.

### Starting

A Pod is running but not yet fully ready/reachable.

### Missing

The database references a Deployment that no longer exists in Kubernetes.

### Unavailable

No sufficient live runtime state can currently be obtained.

---

## 37. Kubernetes Health vs Local Connectivity

This distinction is important.

A model can be:

```text
healthy in Kubernetes
```

while:

```text
unreachable from localhost
```

For example:

```text
Pod Ready=True
port-forward process dead
```

The model itself is still available inside Kubernetes.

Only the local bridge has failed.

---

## 38. Port-Forward Recovery

The runtime module provides:

```python
ensure_port_forward()
```

This performs explicit recovery.

Workflow:

```text
Check /health
    │
    ├── reachable
    │      ↓
    │    Return
    │
    └── unreachable
           ↓
      Verify Kubernetes Service
           ↓
      Check localhost port
           ↓
      Start new port-forward
           ↓
      Wait for /health
           ↓
      Save new PID to SQLite
```

---

## 39. Why Port-Forward Repair Is Explicit

General runtime inspection is read-only.

The dashboard can call:

```text
get_deployment_runtime()
```

without automatically changing infrastructure.

When a component actually needs the endpoint, such as the Evaluation module, it can explicitly call:

```text
ensure_port_forward()
```

This separation avoids unexpected infrastructure changes during simple dashboard refreshes.

---

## 40. Safe Port Recovery

If the stored local port is occupied but the expected Model Lake health endpoint does not respond, the runtime refuses to kill the process automatically.

Reason:

```text
Operating systems can reuse PIDs.
```

Blindly terminating the stored PID could therefore kill an unrelated process.

The system instead reports an error and requires manual investigation.

---

## 41. Runtime Deduplication

The SQLite database stores deployment history.

Re-deploying the same artifact can create several deployment-job rows that refer to the same actual Kubernetes Deployment.

For runtime display, the module deduplicates by:

```text
deployment_name
```

The newest database record wins.

Conceptually:

```text
Job A ──┐
Job B ──┼── same Kubernetes Deployment
Job C ──┘
          ↓
Runtime View
          ↓
Newest Job Only
```

---

## 42. Kubernetes-Unavailable Behaviour

If the Kubernetes API cannot currently be reached, the runtime module still returns database-backed deployment information.

Live values such as:

```text
pod_ready
telemetry
health
```

are marked unavailable.

This prevents the Streamlit page from completely failing when Minikube is temporarily unreachable.

---

## 43. Interaction with Distillation

The Deployment module consumes completed Distillation artifacts.

```text
Distillation
     │
     ▼
distilled_models/<job_id>/
     │
     ▼
Deployment
```

The deployment database also stores:

```text
distillation_job_id
```

so the deployed model remains linked to the job that created it.

---

## 44. Interaction with Evaluation

The Evaluation module depends on Deployment runtime functions for:

- discovering deployed models,
- checking Pod readiness,
- ensuring port-forward connectivity,
- retrieving telemetry.

Conceptually:

```text
Deployment Runtime
      │
      ├── Pod status
      ├── Service metadata
      ├── local port
      ├── port-forward repair
      ├── /health
      └── /telemetry
              │
              ▼
          Evaluation
```

---

## 45. Interaction with the Dashboard

The dashboard reads:

```text
deployment_jobs
```

for lifecycle state and uses `runtime.py` for live runtime information.

During deployment it can display:

### Structured progress

From SQLite:

```text
progress
current_stage
status
```

### Deployment Worker Console

From:

```text
logs/deployment/<job_id>.log
```

### Model Pod Console

From:

```text
logs/deployment/<job_id>_pod.log
```

---

## 46. Complete Deployment Architecture

```text
                     Dashboard
                         │
                         ▼
                Create Deployment Job
                         │
                         ▼
                      SQLite
                         │
                         ▼
                 deployment.worker
                         │
          ┌──────────────┴──────────────┐
          │                             │
          ▼                             ▼
Deployment Worker Log              deploy_model()
                                        │
                              ┌─────────┴─────────┐
                              │                   │
                              ▼                   ▼
                         Minikube Mount       Kubernetes
                                                  │
                                      ┌───────────┴───────────┐
                                      ▼                       ▼
                                  Deployment                Service
                                      │                       │
                                      ▼                       │
                                     Pod                      │
                                      │                       │
                                      ├────► Pod Log          │
                                      │                       │
                                      ▼                       │
                                FastAPI Server                │
                                      │                       │
                                      ▼                       │
                                   Ready                      │
                                      │                       │
                                      └───────────┬───────────┘
                                                  ▼
                                             Port-Forward
                                                  │
                                                  ▼
                                         localhost:8101+
                                                  │
                                  ┌───────────────┼───────────────┐
                                  ▼               ▼               ▼
                              /health         /generate       /telemetry
```

---

## 47. Current Prototype Scope

The current deployment implementation demonstrates:

- deployment of locally distilled models,
- Kubernetes resource creation,
- namespace creation,
- Minikube storage mounting,
- CPU model serving,
- FastAPI inference,
- readiness probes,
- Pod logging,
- local port forwarding,
- automatic port-forward recovery,
- runtime telemetry,
- persisted infrastructure metadata.

It is a research prototype rather than a production serving platform.

---

## 48. Important Operational Requirement

Many shell commands explicitly use:

```text
minikube kubectl
```

while the Python Kubernetes client loads the current kubeconfig using:

```python
config.load_kube_config()
```

Therefore, when using the Deployment module locally, the active Kubernetes context should correspond to the intended Minikube cluster.

This is especially important on development machines that also have access to other Kubernetes/OpenShift environments such as CSC Rahti.

---

## 49. Limitations and Future Work

Possible improvements include:

- dedicated model-serving Docker images,
- eliminating runtime dependency installation,
- GPU-backed Kubernetes inference,
- automatic model resource estimation,
- stronger process lifecycle management,
- persistent Minikube mounts managed outside individual jobs,
- automatic cleanup/deletion of deployments,
- Kubernetes context enforcement,
- liveness probes,
- autoscaling,
- secure network exposure,
- persistent service discovery,
- support for real edge clusters,
- and production-grade observability.

A future implementation could replace the local Minikube workflow with deployment across a real cloud–edge Kubernetes continuum.