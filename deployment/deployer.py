"""
Kubernetes/Minikube deployment engine for distilled Model Lake models.

This module performs the actual deployment of a completed
distillation artifact.

The deployment sequence is:

    Distilled Hugging Face artifact
            ↓
    Validate artifact
            ↓
    Mount local model directory into Minikube
            ↓
    Create/Update Kubernetes Deployment
            ↓
    Create Kubernetes Service
            ↓
    Wait for Pod creation
            ↓
    Follow Pod logs
            ↓
    Wait for /health readiness
            ↓
    Select localhost port
            ↓
    Start Kubernetes port-forward
            ↓
    Verify local health endpoint
            ↓
    Expose:
        /health
        /generate
        /telemetry

The deployed container uses a lightweight Python image and creates
a FastAPI model server dynamically during startup.

The module reports structured progress and infrastructure metadata
through callbacks so the background worker can persist them in
SQLite while deployment is running.
"""

from pathlib import Path

import re
import socket
import subprocess
import time
import urllib.request

from kubernetes import (
    client,
    config,
)

from utils import (
    PROJECT_ROOT,
)


# ============================================================
# MODEL STORAGE CONFIGURATION
# ============================================================
#
# Distilled models live on the host under `distilled_models/`.
# Minikube mount exposes that directory inside the Minikube VM.
#
# Individual Pods later mount the selected model directory through
# a Kubernetes hostPath volume.
# ============================================================

MINIKUBE_MODELS_DIR = (
    "/model-lake/models"
)


# ============================================================
# MODEL-SERVER DEPENDENCIES
# ============================================================
#
# Each model-serving Pod installs its Python packages when it starts.
# Without fixed versions, every new Pod installed the newest release
# of each package. On 2026-12-04 this broke all new deployments:
# opentelemetry-api 1.46.0 changed a function that FastAPI's built-in
# telemetry calls, so every /health request returned HTTP 500 and the
# Pod never became Ready.
#
# The versions below are those installed by the last deployment that
# ran correctly (deploy_20261130_130348_20be91). Pinning them makes
# the model server reproducible. Change them deliberately, and test a
# deployment, when upgrading.
# ============================================================

MODEL_SERVER_PACKAGES = (
    "torch==2.14.1 "
    "transformers==5.20.2 "
    "huggingface-hub==2.5.0 "
    "tokenizers==0.23.3 "
    "safetensors==0.8.0 "
    "fastapi==0.162.5 "
    "starlette==1.7.0 "
    "uvicorn==0.54.0 "
    "pydantic==2.14.4 "
    "pydantic-core==2.50.5 "
    "opentelemetry-api==1.45.2 "
    "psutil==7.2.2"
)


HOST_MODELS_DIR = (
    PROJECT_ROOT
    / "distilled_models"
)


# ============================================================
# KUBERNETES-SAFE RESOURCE NAME
# ============================================================

def make_safe_name(
    name,
):
    """
    Convert an arbitrary artifact directory name into a
    Kubernetes-compatible resource-name component.

    The result contains lowercase alphanumeric characters and
    hyphens only and is shortened to leave space for prefixes and
    suffixes added later.
    """

    name = (
        name
        .lower()
        .replace(
            "_",
            "-"
        )
    )


    name = re.sub(
        r"[^a-z0-9-]",
        "-",
        name,
    )


    name = re.sub(
        r"-+",
        "-",
        name,
    )


    name = (
        name
        .strip("-")
    )


    return (
        name[:45]
        .rstrip("-")
    )


# ============================================================
# LOCAL PORT HELPERS
# ============================================================

def is_port_available(
    port,
):
    """
    Return True when a localhost TCP port can currently be bound.
    """

    with socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM,
    ) as sock:

        try:

            sock.bind(
                (
                    "127.0.0.1",
                    port,
                )
            )


            return True


        except OSError:

            return False


def find_available_port(
    start_port=8101,
    end_port=8199,
):
    """
    Return the first available localhost port in the configured
    Model Lake deployment range.

    Raises
    ------
    RuntimeError
        If no free port exists in the requested interval.
    """

    for port in range(
        start_port,
        end_port + 1,
    ):

        if is_port_available(
            port
        ):

            return port


    raise RuntimeError(
        "No available localhost port "
        f"between {start_port} and {end_port}."
    )


# ============================================================
# MINIKUBE AVAILABILITY
# ============================================================

def ensure_minikube_running():
    """
    Verify that the local Minikube cluster is running.

    Deployment stops immediately when Minikube cannot be reached.
    """

    print(
        "Checking Minikube...",
        flush=True,
    )


    result = subprocess.run(
        [
            "minikube",
            "status",
        ],
        capture_output=True,
        text=True,
    )


    if result.returncode != 0:

        raise RuntimeError(
            "Minikube is not running."
        )


    print(
        "Minikube is running.",
        flush=True,
    )


# ============================================================
# MODEL DIRECTORY MOUNT
# ============================================================

def start_minikube_mount():
    """
    Start a background Minikube mount exposing local distilled
    model artifacts inside the Minikube VM.

    Returns
    -------
    subprocess.Popen
        Background mount process.

    Notes
    -----
    The process must remain alive while deployed Pods depend on
    model files exposed through this mount.
    """

    HOST_MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    print(
        "\nStarting Minikube model mount:",
        flush=True,
    )


    print(
        HOST_MODELS_DIR,
        flush=True,
    )


    print(
        "->",
        flush=True,
    )


    print(
        MINIKUBE_MODELS_DIR,
        flush=True,
    )


    process = subprocess.Popen(
        [
            "minikube",
            "mount",
            (
                f"{HOST_MODELS_DIR}:"
                f"{MINIKUBE_MODELS_DIR}"
            ),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


    # Give the mount process a brief opportunity to initialize.

    time.sleep(
        3
    )


    if process.poll() is not None:

        raise RuntimeError(
            "Minikube model mount "
            "terminated unexpectedly."
        )


    print(
        f"Minikube mount PID: "
        f"{process.pid}",
        flush=True,
    )


    return process


# ============================================================
# WAIT FOR POD OBJECT
# ============================================================

def wait_for_pod_created(
    core_api,
    namespace,
    deployment_name,
    timeout=90,
):
    """
    Wait until Kubernetes creates a Pod for the deployment.

    This function does not require the container to be Running or
    Ready yet. Pod creation is detected separately so Pod logging
    can begin as early as possible.
    """

    selector = (
        f"app={deployment_name}"
    )


    print(
        "\nWaiting for Kubernetes Pod "
        "to be created...",
        flush=True,
    )


    started = (
        time.time()
    )


    while (
        time.time()
        - started
        < timeout
    ):

        pod_list = (
            core_api.list_namespaced_pod(
                namespace=namespace,
                label_selector=selector,
            )
        )


        if pod_list.items:

            # Prefer the newest Pod when a deployment has replaced
            # an older instance.

            pods = sorted(
                pod_list.items,
                key=lambda pod:
                    pod.metadata.creation_timestamp,
                reverse=True,
            )


            pod = (
                pods[0]
            )


            print(
                f"Pod created: "
                f"{pod.metadata.name}",
                flush=True,
            )


            return pod


        time.sleep(
            1
        )


    raise RuntimeError(
        "Timed out waiting for "
        "deployment Pod."
    )


# ============================================================
# POD LOG FOLLOWER
# ============================================================

def start_pod_log_stream(
    pod_name,
    namespace,
    log_path,
):
    """
    Start a resilient background follower for model Pod logs.

    Kubernetes may create the Pod object before the model container
    enters Running state. Attaching `kubectl logs -f` immediately
    can therefore fail while the container is still being created.

    The follower shell:

    1. waits for `model-container` to become Running,
    2. attaches to its live logs,
    3. retries if the stream unexpectedly terminates,
    4. exits when the Pod is deleted.

    Output from the follower is written to the separate Pod log file
    displayed by the deployment dashboard.
    """

    log_path = Path(
        log_path
    )


    log_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    print(
        "\nStarting resilient Pod log stream:",
        flush=True,
    )


    print(
        f"Pod: {pod_name}",
        flush=True,
    )


    print(
        f"Log: {log_path}",
        flush=True,
    )


    # --------------------------------------------------------
    # This script is executed as a separate shell process.
    #
    # It intentionally uses Minikube's kubectl wrapper so it
    # follows the same cluster used by the deployment operation.
    # --------------------------------------------------------

    follower_script = f'''
echo "[Model Lake] Waiting for Pod container to start..."
echo "[Model Lake] Pod: {pod_name}"
echo "[Model Lake] Namespace: {namespace}"
echo ""

while true
do

    POD_EXISTS=$(
        minikube kubectl -- \
        get pod "{pod_name}" \
        -n "{namespace}" \
        --ignore-not-found \
        -o name
    )

    if [ -z "$POD_EXISTS" ]; then

        echo ""
        echo "[Model Lake] Pod no longer exists."
        echo "[Model Lake] Stopping Pod log follower."

        exit 0

    fi


    CONTAINER_RUNNING=$(
        minikube kubectl -- \
        get pod "{pod_name}" \
        -n "{namespace}" \
        -o jsonpath='{{.status.containerStatuses[?(@.name=="model-container")].state.running.startedAt}}' \
        2>/dev/null
    )


    if [ -n "$CONTAINER_RUNNING" ]; then

        echo ""
        echo "[Model Lake] model-container is running."
        echo "[Model Lake] Attaching live Pod logs..."
        echo "============================================================"
        echo ""

        minikube kubectl -- \
        logs \
        -f \
        -n "{namespace}" \
        "{pod_name}" \
        -c model-container \
        --timestamps=true

        EXIT_CODE=$?

        echo ""
        echo "============================================================"
        echo "[Model Lake] Pod log stream ended with code $EXIT_CODE."


        POD_EXISTS=$(
            minikube kubectl -- \
            get pod "{pod_name}" \
            -n "{namespace}" \
            --ignore-not-found \
            -o name
        )


        if [ -z "$POD_EXISTS" ]; then

            echo "[Model Lake] Pod was removed."
            echo "[Model Lake] Log follower finished."

            exit 0

        fi


        echo "[Model Lake] Pod still exists."
        echo "[Model Lake] Retrying log attachment in 2 seconds..."

        sleep 2

    else

        PHASE=$(
            minikube kubectl -- \
            get pod "{pod_name}" \
            -n "{namespace}" \
            -o jsonpath='{{.status.phase}}' \
            2>/dev/null
        )


        WAITING_REASON=$(
            minikube kubectl -- \
            get pod "{pod_name}" \
            -n "{namespace}" \
            -o jsonpath='{{.status.containerStatuses[?(@.name=="model-container")].state.waiting.reason}}' \
            2>/dev/null
        )


        if [ -n "$WAITING_REASON" ]; then

            echo "[Model Lake] Pod phase: $PHASE | Container: $WAITING_REASON"

        else

            echo "[Model Lake] Pod phase: $PHASE | Waiting for model-container..."

        fi


        sleep 2

    fi

done
'''


    log_file = (
        log_path.open(
            "a",
            encoding="utf-8",
            buffering=1,
        )
    )


    process = subprocess.Popen(
        [
            "bash",
            "-c",
            follower_script,
        ],
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


    # The child process owns its duplicated descriptor after Popen,
    # so the parent can close its own handle.

    log_file.close()


    time.sleep(
        1
    )


    if process.poll() is not None:

        raise RuntimeError(
            "Pod log follower terminated "
            "unexpectedly during startup."
        )


    print(
        f"Pod log stream PID: "
        f"{process.pid}",
        flush=True,
    )


    return process


# ============================================================
# WAIT FOR DEPLOYMENT READINESS
# ============================================================

def wait_for_deployment_ready(
    deployment_name,
    namespace,
    timeout=900,
):
    """
    Wait for Kubernetes to consider the Deployment ready.

    Readiness depends on the model container's `/health` endpoint,
    configured through the Deployment readiness probe.
    """

    print(
        "\nWaiting for model Pod "
        "to become Ready...",
        flush=True,
    )


    print(
        "Kubernetes will keep the Pod Not Ready "
        "until /health responds successfully.",
        flush=True,
    )


    result = subprocess.run(
        [
            "minikube",
            "kubectl",
            "--",
            "-n",
            namespace,
            "rollout",
            "status",
            (
                f"deployment/"
                f"{deployment_name}"
            ),
            (
                f"--timeout="
                f"{timeout}s"
            ),
        ]
    )


    if result.returncode != 0:

        raise RuntimeError(
            "Model deployment did not become "
            "Ready within the timeout."
        )


    print(
        "Model Pod is Ready.",
        flush=True,
    )


# ============================================================
# LOCAL PORT FORWARD
# ============================================================

def start_port_forward(
    service_name,
    namespace,
    local_port,
):
    """
    Start a background Kubernetes port-forward.

    Kubernetes Service port 80 is exposed through a selected local
    Model Lake port such as 8101.
    """

    print(
        "\nStarting port-forward:",
        flush=True,
    )


    print(
        f"localhost:{local_port} "
        f"-> {service_name}:80",
        flush=True,
    )


    process = subprocess.Popen(
        [
            "minikube",
            "kubectl",
            "--",
            "port-forward",
            "-n",
            namespace,
            (
                f"service/"
                f"{service_name}"
            ),
            (
                f"{local_port}:80"
            ),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


    time.sleep(
        2
    )


    if process.poll() is not None:

        raise RuntimeError(
            "kubectl port-forward "
            "terminated unexpectedly."
        )


    print(
        f"Port-forward PID: "
        f"{process.pid}",
        flush=True,
    )


    return process


# ============================================================
# VERIFY LOCAL ACCESS
# ============================================================

def verify_local_health(
    local_port,
    attempts=20,
):
    """
    Verify that the deployed model is reachable through the local
    port-forward.

    Kubernetes readiness verifies the application from inside the
    cluster. This additional check confirms that the local Model
    Lake application can also reach the deployment.
    """

    url = (
        f"http://127.0.0.1:"
        f"{local_port}/health"
    )


    print(
        "\nVerifying browser-accessible "
        "localhost endpoint...",
        flush=True,
    )


    for attempt in range(
        1,
        attempts + 1,
    ):

        try:

            with urllib.request.urlopen(
                url,
                timeout=3,
            ) as response:

                if response.status == 200:

                    body = (
                        response
                        .read()
                        .decode(
                            "utf-8"
                        )
                    )


                    print(
                        "Local health endpoint "
                        "is reachable.",
                        flush=True,
                    )


                    print(
                        body,
                        flush=True,
                    )


                    return


        except Exception as exc:

            print(
                f"Local health check "
                f"{attempt}/{attempts}: "
                f"{exc}",
                flush=True,
            )


        time.sleep(
            2
        )


    raise RuntimeError(
        "Pod is Ready but localhost "
        "health endpoint is unavailable."
    )


# ============================================================
# EMBEDDED MODEL SERVER
# ============================================================
#
# The prototype dynamically writes this FastAPI application into
# the model-serving container at startup.
#
# The server:
#
#   - loads the mounted distilled Hugging Face model,
#   - serves inference through `/generate`,
#   - exposes Kubernetes readiness through `/health`,
#   - and reports lightweight process telemetry through `/telemetry`.
#
# The current deployment is CPU-based.
# ============================================================

SERVER_CODE = r'''
import os
import time

import psutil
import torch

from fastapi import (
    FastAPI,
    HTTPException,
)

from pydantic import (
    BaseModel,
)

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "/models/current",
)

MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "distilled-model",
)


print(
    "=" * 60,
    flush=True,
)

print(
    "DISTILLED MODEL SERVER",
    flush=True,
)

print(
    "=" * 60,
    flush=True,
)

print(
    f"Model: {MODEL_NAME}",
    flush=True,
)

print(
    f"Path: {MODEL_PATH}",
    flush=True,
)


# ============================================================
# EXECUTION DEVICE
# ============================================================
#
# The current Kubernetes prototype serves distilled models on CPU.
# ============================================================

device = "cpu"
dtype = torch.float32


# ============================================================
# LOAD TOKENIZER
# ============================================================

print(
    "Loading tokenizer...",
    flush=True,
)


tokenizer = (
    AutoTokenizer
    .from_pretrained(
        MODEL_PATH
    )
)


if tokenizer.pad_token is None:

    tokenizer.pad_token = (
        tokenizer.eos_token
    )


# ============================================================
# LOAD MODEL
# ============================================================

print(
    "Loading model...",
    flush=True,
)


model = (
    AutoModelForCausalLM
    .from_pretrained(
        MODEL_PATH,
        dtype=dtype,
    )
)


model.to(
    device
)


model.eval()


if tokenizer.pad_token_id is not None:

    model.config.pad_token_id = (
        tokenizer.pad_token_id
    )


if hasattr(
    model.config,
    "use_cache",
):

    model.config.use_cache = True


print(
    "Model loaded successfully.",
    flush=True,
)


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI()


# Runtime counters used by the telemetry endpoint.

start_time = (
    time.time()
)

request_count = 0
error_count = 0
last_inference_duration = 0.0

# Average CPU utilization of this process during the most recent
# generation. It is measured from the CPU time consumed between the
# start and the end of `model.generate`, so it describes the work of
# the generation itself rather than the idle moment in which the
# telemetry endpoint is called. None until the first generation.

last_generation_cpu_percent = None


# One handle to this process, shared by `/generate` and `/telemetry`.
# The model server runs as the main process of its container, so the
# process figures are close to, but not the same as, the figures of
# the whole container.

PROCESS = (
    psutil.Process(
        os.getpid()
    )
)


# ============================================================
# GENERATION REQUEST
# ============================================================

class PromptRequest(
    BaseModel
):
    """
    JSON request accepted by `/generate`.
    """

    text: str
    max_new_tokens: int = 100


# ============================================================
# RESPONSE CLEANING
# ============================================================

def clean_response(
    text,
):
    """
    Remove unwanted continuation into another synthetic
    instruction/response block.

    Distilled models were trained using an instruction/response
    format and can occasionally continue generating another section.
    The first known structural marker terminates the returned answer.
    """

    markers = [

        "\n### Instruction:",

        "\n### Question:",

        "\n### Response:",

        "\n### Explanation:",

        "\n## Question",

        "\n## Response",
    ]


    earliest = len(
        text
    )


    for marker in markers:

        position = (
            text.find(
                marker
            )
        )


        if position != -1:

            earliest = min(
                earliest,
                position,
            )


    return (
        text[
            :earliest
        ]
        .strip()
    )


# ============================================================
# HEALTH ENDPOINT
# ============================================================

@app.get(
    "/health"
)

def health():
    """
    Report model-server readiness.

    Kubernetes uses this endpoint for its readiness probe.
    """

    return {

        "status":
            "ready",

        "model":
            MODEL_NAME,
    }


# ============================================================
# INFERENCE ENDPOINT
# ============================================================

@app.post(
    "/generate"
)

def generate(
    req: PromptRequest,
):
    """
    Generate one response from the deployed distilled model.
    """

    global request_count
    global error_count
    global last_inference_duration
    global last_generation_cpu_percent


    request_count += 1


    started = (
        time.time()
    )


    try:

        # Match the instruction/response structure used during
        # response-only student training.

        prompt = (
            "### Instruction:\n"
            f"{req.text}\n\n"
            "### Response:\n"
        )


        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )


        input_length = (
            inputs[
                "input_ids"
            ]
            .shape[1]
        )


        # CPU time of this process before generation. Together with
        # the CPU time after generation, it gives the average CPU
        # utilization during the generation.

        cpu_before = (
            PROCESS.cpu_times()
        )

        generation_started = (
            time.time()
        )


        with torch.inference_mode():

            outputs = model.generate(
                **inputs,
                max_new_tokens=(
                    req.max_new_tokens
                ),
                do_sample=True,
                temperature=0.6,
                top_p=0.9,
                repetition_penalty=1.1,
                eos_token_id=(
                    tokenizer.eos_token_id
                ),
                pad_token_id=(
                    tokenizer.pad_token_id
                ),
            )


        # Average CPU utilization during generation, in percent of
        # one core. It can exceed 100% when PyTorch uses several
        # cores.

        cpu_after = (
            PROCESS.cpu_times()
        )

        generation_seconds = (
            time.time()
            - generation_started
        )

        if generation_seconds > 0:

            last_generation_cpu_percent = round(
                (
                    (cpu_after.user - cpu_before.user)
                    + (cpu_after.system - cpu_before.system)
                )
                / generation_seconds
                * 100,
                2,
            )


        # Decode only newly generated tokens rather than returning
        # the input prompt together with the answer.

        generated_tokens = (
            outputs[
                0,
                input_length:
            ]
        )


        response = (
            tokenizer.decode(
                generated_tokens,
                skip_special_tokens=True,
            )
        )


        response = (
            clean_response(
                response
            )
        )


        last_inference_duration = (
            time.time()
            - started
        )


        return {

            "model":
                MODEL_NAME,

            "response":
                response,

            "inference_time_seconds":
                round(
                    last_inference_duration,
                    4,
                ),
        }


    except Exception as exc:

        error_count += 1


        raise HTTPException(
            status_code=500,
            detail=str(
                exc
            ),
        )


# ============================================================
# TELEMETRY ENDPOINT
# ============================================================

@app.get(
    "/telemetry"
)

def telemetry():
    """
    Return lightweight runtime and process telemetry.

    The figures describe the model-server process, not the whole
    container. CPU percentages are given in percent of one core and
    can exceed 100% when the process uses more than one core. Memory
    is the resident set size in MiB (1 MiB = 1024 * 1024 bytes).

    Field names: earlier versions reported the same process figures
    as `container_cpu_percent` and `container_memory_rss_mb`. They
    were renamed because the values are measured for the process and
    in MiB. The evaluation worker still accepts the old names from
    servers that were deployed before the change.
    """

    memory = (
        PROCESS.memory_info()
    )


    return {

        "model":
            MODEL_NAME,

        "uptime_seconds":
            round(
                time.time()
                - start_time,
                2,
            ),

        "total_requests":
            request_count,

        "total_errors":
            error_count,

        "last_inference_duration_seconds":
            round(
                last_inference_duration,
                4,
            ),

        # CPU utilization sampled over 0.1 s while the telemetry
        # request is handled, usually between generations.

        "process_cpu_percent":
            PROCESS.cpu_percent(
                interval=0.1
            ),

        # Average CPU utilization during the most recent generation.

        "last_generation_cpu_percent":
            last_generation_cpu_percent,

        "process_memory_rss_mib":
            round(
                memory.rss
                / (1024 * 1024),
                2,
            ),
    }


# ============================================================
# SERVER ENTRYPOINT
# ============================================================

if __name__ == "__main__":

    import uvicorn


    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
    )
'''


# ============================================================
# DEPLOY MODEL
# ============================================================

def deploy_model(
    artifact_path,
    namespace="model-lake",
    replicas=1,
    local_port_start=8101,
    local_port_end=8199,
    progress_callback=None,
    metadata_callback=None,
    pod_log_path=None,
):
    """
    Deploy one completed distilled model into Minikube.

    Parameters
    ----------
    artifact_path:
        Local directory containing the Hugging Face model artifact.

    namespace:
        Kubernetes namespace used for Model Lake deployments.

    replicas:
        Desired number of model-server Pods.

    local_port_start, local_port_end:
        Range used to allocate a localhost port for the Service.

    progress_callback:
        Optional callback receiving `(progress, stage)` for database
        and dashboard updates.

    metadata_callback:
        Optional callback receiving infrastructure metadata as soon
        as it becomes available.

    pod_log_path:
        Optional path used by the resilient Pod log follower.

    Returns
    -------
    dict
        Complete deployment metadata including Kubernetes resources,
        process IDs, local port, and model-server URLs.
    """

    model_path = Path(
        artifact_path
    ).resolve()


    # ========================================================
    # VALIDATE MODEL ARTIFACT
    # ========================================================

    if not model_path.exists():

        raise RuntimeError(
            "Artifact does not exist:\n"
            f"{model_path}"
        )


    # A Hugging Face model artifact is expected to contain
    # config.json.

    if not (
        model_path
        / "config.json"
    ).exists():

        raise RuntimeError(
            "Artifact is not a valid "
            "Hugging Face model directory."
        )


    # The Kubernetes hostPath is constructed relative to the
    # shared distilled_models directory. Artifacts elsewhere on the
    # host are therefore rejected.

    try:

        relative_model_path = (
            model_path.relative_to(
                HOST_MODELS_DIR.resolve()
            )
        )


    except ValueError:

        raise RuntimeError(
            "Artifact must be stored under:\n"
            f"{HOST_MODELS_DIR}"
        )


    # ========================================================
    # DERIVE KUBERNETES RESOURCE NAMES
    # ========================================================

    model_folder = (
        relative_model_path.name
    )


    safe_name = (
        make_safe_name(
            model_folder
        )
    )


    deployment_name = (
        f"distilled-"
        f"{safe_name}"
    )


    service_name = (
        f"{deployment_name}-svc"
    )


    minikube_model_path = (
        f"{MINIKUBE_MODELS_DIR}/"
        f"{relative_model_path.as_posix()}"
    )


    print(
        "\n"
        + "=" * 70,
        flush=True,
    )


    print(
        "MODEL LAKE DEPLOYMENT",
        flush=True,
    )


    print(
        "=" * 70,
        flush=True,
    )


    print(
        f"Model: {model_folder}",
        flush=True,
    )


    print(
        f"Host artifact: "
        f"{model_path}",
        flush=True,
    )


    print(
        f"Minikube artifact: "
        f"{minikube_model_path}",
        flush=True,
    )


    # ========================================================
    # VERIFY MINIKUBE + MOUNT MODEL STORAGE
    # ========================================================

    if progress_callback:

        progress_callback(
            5,
            "Checking Minikube",
        )


    ensure_minikube_running()


    if progress_callback:

        progress_callback(
            10,
            "Mounting distilled model storage",
        )


    mount_process = (
        start_minikube_mount()
    )


    if metadata_callback:

        metadata_callback(
            minikube_mount_pid=(
                mount_process.pid
            )
        )


    # ========================================================
    # INITIALIZE KUBERNETES API CLIENTS
    # ========================================================

    if progress_callback:

        progress_callback(
            20,
            "Connecting to Kubernetes",
        )


    config.load_kube_config()


    v1 = (
        client.CoreV1Api()
    )


    apps_v1 = (
        client.AppsV1Api()
    )


    # ========================================================
    # ENSURE NAMESPACE EXISTS
    # ========================================================

    try:

        v1.read_namespace(
            name=namespace
        )


    except client.exceptions.ApiException as exc:

        if exc.status == 404:

            print(
                f"Creating namespace "
                f"'{namespace}'...",
                flush=True,
            )


            v1.create_namespace(
                body=client.V1Namespace(
                    metadata=(
                        client.V1ObjectMeta(
                            name=namespace
                        )
                    )
                )
            )


        else:

            raise


    # ========================================================
    # MODEL CONTAINER STARTUP COMMAND
    # ========================================================
    #
    # The container uses python:3.10-slim.
    #
    # At startup it:
    #
    # 1. installs model-serving dependencies,
    # 2. writes SERVER_CODE into /app/server.py,
    # 3. starts the FastAPI/Uvicorn model server.
    #
    # This keeps the prototype self-contained without requiring a
    # separately built serving image.
    # ========================================================

    # The model-server dependencies are pinned (see
    # MODEL_SERVER_PACKAGES at the top of this module), so that every
    # Pod installs the same versions instead of the newest ones.

    container_command = [

        "bash",

        "-c",

        (
            "mkdir -p /app && "

            "cd /app && "

            "echo "
            "'Installing model server dependencies...' && "

            "pip install --no-cache-dir "
            + MODEL_SERVER_PACKAGES
            + " && "

            "echo "
            "'Dependencies installed.' && "

            "cat << 'EOF' > server.py\n"

            + SERVER_CODE

            + "\nEOF\n"

            "echo "
            "'Starting model server...' && "

            "python -u server.py"
        ),
    ]


    # ========================================================
    # BUILD KUBERNETES DEPLOYMENT
    # ========================================================

    if progress_callback:

        progress_callback(
            30,
            "Creating Kubernetes Deployment",
        )


    deployment = client.V1Deployment(

        metadata=client.V1ObjectMeta(
            name=deployment_name,
            namespace=namespace,
        ),

        spec=client.V1DeploymentSpec(

            replicas=int(
                replicas
            ),

            selector=client.V1LabelSelector(
                match_labels={
                    "app":
                        deployment_name
                }
            ),

            template=client.V1PodTemplateSpec(

                metadata=client.V1ObjectMeta(
                    labels={
                        "app":
                            deployment_name
                    }
                ),

                spec=client.V1PodSpec(

                    containers=[
                        client.V1Container(

                            name=(
                                "model-container"
                            ),

                            image=(
                                "python:3.10-slim"
                            ),

                            command=(
                                container_command
                            ),

                            ports=[
                                client.V1ContainerPort(
                                    container_port=8000
                                )
                            ],

                            env=[
                                client.V1EnvVar(
                                    name=(
                                        "MODEL_PATH"
                                    ),
                                    value=(
                                        "/models/current"
                                    ),
                                ),

                                client.V1EnvVar(
                                    name=(
                                        "MODEL_NAME"
                                    ),
                                    value=(
                                        model_folder
                                    ),
                                ),
                            ],

                            volume_mounts=[
                                client.V1VolumeMount(
                                    name=(
                                        "model-storage"
                                    ),
                                    mount_path=(
                                        "/models/current"
                                    ),
                                    read_only=True,
                                )
                            ],

                            # Kubernetes considers the Pod ready
                            # only when the model server answers
                            # successfully at /health.

                            readiness_probe=client.V1Probe(
                                http_get=(
                                    client.V1HTTPGetAction(
                                        path="/health",
                                        port=8000,
                                    )
                                ),
                                initial_delay_seconds=5,
                                period_seconds=5,
                                timeout_seconds=2,
                                success_threshold=1,
                                failure_threshold=120,
                            ),

                            resources=(
                                client
                                .V1ResourceRequirements(
                                    limits={
                                        "memory":
                                            "4Gi",
                                        "cpu":
                                            "2",
                                    },
                                    requests={
                                        "memory":
                                            "1Gi",
                                        "cpu":
                                            "500m",
                                    },
                                )
                            ),
                        )
                    ],

                    volumes=[
                        client.V1Volume(
                            name=(
                                "model-storage"
                            ),
                            host_path=(
                                client
                                .V1HostPathVolumeSource(
                                    path=(
                                        minikube_model_path
                                    ),
                                    type="Directory",
                                )
                            ),
                        )
                    ],
                ),
            ),
        ),
    )


    # ========================================================
    # CREATE OR REPLACE DEPLOYMENT
    # ========================================================

    try:

        apps_v1.create_namespaced_deployment(
            namespace=namespace,
            body=deployment,
        )


        print(
            f"Deployment "
            f"'{deployment_name}' created.",
            flush=True,
        )


    except client.exceptions.ApiException as exc:

        if exc.status == 409:

            print(
                f"Deployment "
                f"'{deployment_name}' already exists.",
                flush=True,
            )


            print(
                "Updating deployment...",
                flush=True,
            )


            apps_v1.replace_namespaced_deployment(
                name=deployment_name,
                namespace=namespace,
                body=deployment,
            )


            print(
                "Deployment updated.",
                flush=True,
            )


        else:

            raise


    # ========================================================
    # RECORD DEPLOYMENT METADATA
    # ========================================================

    deployment_object = (
        apps_v1.read_namespaced_deployment(
            name=deployment_name,
            namespace=namespace,
        )
    )


    deployment_uid = str(
        deployment_object.metadata.uid
    )


    selector = (
        f"app={deployment_name}"
    )


    if metadata_callback:

        metadata_callback(
            deployment_name=(
                deployment_name
            ),
            deployment_uid=(
                deployment_uid
            ),
            selector=(
                selector
            ),
        )


    # ========================================================
    # CREATE CLUSTERIP SERVICE
    # ========================================================

    if progress_callback:

        progress_callback(
            40,
            "Creating Kubernetes Service",
        )


    service = client.V1Service(

        metadata=client.V1ObjectMeta(
            name=service_name,
            namespace=namespace,
        ),

        spec=client.V1ServiceSpec(

            selector={
                "app":
                    deployment_name
            },

            ports=[
                client.V1ServicePort(
                    port=80,
                    target_port=8000,
                )
            ],

            type="ClusterIP",
        ),
    )


    try:

        v1.create_namespaced_service(
            namespace=namespace,
            body=service,
        )


        print(
            f"Service "
            f"'{service_name}' created.",
            flush=True,
        )


    except client.exceptions.ApiException as exc:

        if exc.status == 409:

            print(
                f"Service "
                f"'{service_name}' "
                "already exists.",
                flush=True,
            )


        else:

            raise


    # ========================================================
    # RECORD SERVICE METADATA
    # ========================================================

    service_object = (
        v1.read_namespaced_service(
            name=service_name,
            namespace=namespace,
        )
    )


    service_uid = str(
        service_object.metadata.uid
    )


    service_cluster_ip = (
        service_object.spec.cluster_ip
    )


    if metadata_callback:

        metadata_callback(
            service_name=(
                service_name
            ),
            service_uid=(
                service_uid
            ),
            service_cluster_ip=(
                service_cluster_ip
            ),
        )


    # ========================================================
    # WAIT FOR POD CREATION
    # ========================================================

    if progress_callback:

        progress_callback(
            45,
            "Waiting for Pod creation",
        )


    pod = wait_for_pod_created(
        core_api=v1,
        namespace=namespace,
        deployment_name=(
            deployment_name
        ),
        timeout=90,
    )


    pod_name = (
        pod.metadata.name
    )


    pod_uid = str(
        pod.metadata.uid
    )


    if metadata_callback:

        metadata_callback(
            pod_names=[
                pod_name
            ],
            pod_uids=[
                pod_uid
            ],
        )


    # ========================================================
    # START POD LOG FOLLOWER
    # ========================================================

    pod_log_process = None


    if pod_log_path:

        pod_log_process = (
            start_pod_log_stream(
                pod_name=(
                    pod_name
                ),
                namespace=namespace,
                log_path=(
                    pod_log_path
                ),
            )
        )


        if metadata_callback:

            metadata_callback(
                pod_log_path=str(
                    pod_log_path
                ),
                pod_log_pid=(
                    pod_log_process.pid
                ),
            )


    # ========================================================
    # WAIT FOR MODEL SERVER READINESS
    # ========================================================

    if progress_callback:

        progress_callback(
            50,
            (
                "Pod started - "
                "waiting for model server"
            ),
        )


    wait_for_deployment_ready(
        deployment_name=(
            deployment_name
        ),
        namespace=namespace,
        timeout=900,
    )


    # ========================================================
    # REFRESH CURRENT POD METADATA
    # ========================================================
    #
    # Kubernetes may replace a Pod while the Deployment is
    # starting. Refresh the final Pod list after readiness.
    # ========================================================

    current_pods = (
        v1.list_namespaced_pod(
            namespace=namespace,
            label_selector=selector,
        )
    )


    pod_names = [
        item.metadata.name
        for item
        in current_pods.items
    ]


    pod_uids = [
        str(
            item.metadata.uid
        )
        for item
        in current_pods.items
    ]


    if metadata_callback:

        metadata_callback(
            pod_names=(
                pod_names
            ),
            pod_uids=(
                pod_uids
            ),
        )


    # ========================================================
    # SELECT LOCALHOST PORT
    # ========================================================

    if progress_callback:

        progress_callback(
            85,
            "Selecting localhost port",
        )


    local_port = (
        find_available_port(
            start_port=(
                local_port_start
            ),
            end_port=(
                local_port_end
            ),
        )
    )


    print(
        f"\nSelected localhost port: "
        f"{local_port}",
        flush=True,
    )


    # ========================================================
    # START LOCAL PORT FORWARD
    # ========================================================

    if progress_callback:

        progress_callback(
            90,
            "Starting port-forward",
        )


    port_forward_process = (
        start_port_forward(
            service_name=(
                service_name
            ),
            namespace=namespace,
            local_port=(
                local_port
            ),
        )
    )


    if metadata_callback:

        metadata_callback(
            local_port=(
                local_port
            ),
            port_forward_pid=(
                port_forward_process.pid
            ),
        )


    # ========================================================
    # VERIFY MODEL LAKE CAN ACCESS DEPLOYMENT
    # ========================================================

    if progress_callback:

        progress_callback(
            95,
            "Verifying localhost endpoint",
        )


    verify_local_health(
        local_port
    )


    # ========================================================
    # BUILD LOCAL RUNTIME URLS
    # ========================================================

    health_url = (
        f"http://127.0.0.1:"
        f"{local_port}/health"
    )


    generate_url = (
        f"http://127.0.0.1:"
        f"{local_port}/generate"
    )


    telemetry_url = (
        f"http://127.0.0.1:"
        f"{local_port}/telemetry"
    )


    # ========================================================
    # COMPLETE DEPLOYMENT METADATA
    # ========================================================

    deployment_info = {

        "model":
            model_folder,

        "artifact_path":
            str(
                model_path
            ),

        "namespace":
            namespace,

        "deployment_name":
            deployment_name,

        "deployment_uid":
            deployment_uid,

        "service_name":
            service_name,

        "service_uid":
            service_uid,

        "service_cluster_ip":
            service_cluster_ip,

        "selector":
            selector,

        "pod_names":
            pod_names,

        "pod_uids":
            pod_uids,

        "replicas":
            int(
                replicas
            ),

        "local_port":
            local_port,

        "port_forward_pid":
            port_forward_process.pid,

        "minikube_mount_pid":
            mount_process.pid,

        "pod_log_path":
            (
                str(
                    pod_log_path
                )
                if pod_log_path
                else None
            ),

        "pod_log_pid":
            (
                pod_log_process.pid
                if pod_log_process
                else None
            ),

        "health_url":
            health_url,

        "generate_url":
            generate_url,

        "telemetry_url":
            telemetry_url,
    }


    if metadata_callback:

        metadata_callback(
            health_url=(
                health_url
            ),
            generate_url=(
                generate_url
            ),
            telemetry_url=(
                telemetry_url
            ),
        )


    if progress_callback:

        progress_callback(
            100,
            "Deployment completed",
        )


    print(
        "\n"
        + "=" * 70,
        flush=True,
    )


    print(
        "MODEL DEPLOYED SUCCESSFULLY",
        flush=True,
    )


    print(
        "=" * 70,
        flush=True,
    )


    print(
        f"Health: "
        f"{health_url}",
        flush=True,
    )


    print(
        f"Inference: "
        f"{generate_url}",
        flush=True,
    )


    print(
        f"Telemetry: "
        f"{telemetry_url}",
        flush=True,
    )


    return deployment_info