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
# CONFIGURATION
# ============================================================

MINIKUBE_MODELS_DIR = (
    "/model-lake/models"
)

HOST_MODELS_DIR = (
    PROJECT_ROOT
    / "distilled_models"
)


# ============================================================
# SAFE NAME
# ============================================================

def make_safe_name(
    name,
):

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
# PORT HELPERS
# ============================================================

def is_port_available(
    port,
):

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
# MINIKUBE
# ============================================================

def ensure_minikube_running():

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
# MODEL MOUNT
# ============================================================

def start_minikube_mount():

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
    Wait only until Kubernetes has created a Pod object.

    The container does NOT need to be running yet.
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
    Start a resilient background Pod log follower.

    Kubernetes may create the Pod object before the
    model-container itself has entered Running state.

    A direct:

        kubectl logs -f <pod>

    can therefore immediately fail with ContainerCreating.

    This background shell waits for the container to become
    Running and only then attaches to its logs.

    If the log stream later terminates unexpectedly, it
    retries the attachment while the Pod still exists.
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


    # ========================================================
    # BACKGROUND FOLLOWER SCRIPT
    # ========================================================
    #
    # Important:
    #
    # 1. Wait until model-container reports Running.
    # 2. Start kubectl logs -f.
    # 3. If logs unexpectedly terminate, retry.
    # 4. Stop if the Pod itself disappears.
    #
    # stdout/stderr from this script go to the Pod log file.
    # ========================================================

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


    # subprocess owns the duplicated file descriptor.
    # Parent can close its own copy safely.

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
# WAIT FOR DEPLOYMENT READY
# ============================================================

def wait_for_deployment_ready(
    deployment_name,
    namespace,
    timeout=900,
):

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
# PORT FORWARD
# ============================================================

def start_port_forward(
    service_name,
    namespace,
    local_port,
):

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
# LOCAL HEALTH VERIFY
# ============================================================

def verify_local_health(
    local_port,
    attempts=20,
):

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

                if (
                    response.status
                    == 200
                ):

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
# MODEL SERVER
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
# CONFIGURATION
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
# DEVICE
# ============================================================

device = "cpu"

dtype = torch.float32


# ============================================================
# TOKENIZER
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
# MODEL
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
# APPLICATION
# ============================================================

app = FastAPI()


start_time = (
    time.time()
)

request_count = 0

error_count = 0

last_inference_duration = 0.0


# ============================================================
# REQUEST
# ============================================================

class PromptRequest(
    BaseModel
):

    text: str

    max_new_tokens: int = 100


# ============================================================
# RESPONSE CLEANER
# ============================================================

def clean_response(
    text,
):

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
# HEALTH
# ============================================================

@app.get(
    "/health"
)

def health():

    return {

        "status":
            "ready",

        "model":
            MODEL_NAME,
    }


# ============================================================
# GENERATE
# ============================================================

@app.post(
    "/generate"
)

def generate(
    req: PromptRequest,
):

    global request_count
    global error_count
    global last_inference_duration


    request_count += 1


    started = (
        time.time()
    )


    try:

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
# TELEMETRY
# ============================================================

@app.get(
    "/telemetry"
)

def telemetry():

    process = (
        psutil.Process(
            os.getpid()
        )
    )


    memory = (
        process.memory_info()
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

        "container_cpu_percent":
            process.cpu_percent(
                interval=0.1
            ),

        "container_memory_rss_mb":
            round(
                memory.rss
                / (1024 * 1024),
                2,
            ),
    }


# ============================================================
# START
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

    model_path = Path(
        artifact_path
    ).resolve()


    # ========================================================
    # VALIDATE ARTIFACT
    # ========================================================

    if not model_path.exists():

        raise RuntimeError(
            "Artifact does not exist:\n"
            f"{model_path}"
        )


    if not (
        model_path
        / "config.json"
    ).exists():

        raise RuntimeError(
            "Artifact is not a valid "
            "Hugging Face model directory."
        )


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
    # RESOURCE NAMES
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


    # ========================================================
    # LOG HEADER
    # ========================================================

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
    # MINIKUBE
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
    # KUBERNETES CLIENT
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
    # NAMESPACE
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
    # CONTAINER COMMAND
    # ========================================================

    container_command = [

        "bash",

        "-c",

        (
            "mkdir -p /app && "

            "cd /app && "

            "echo "
            "'Installing model server dependencies...' && "

            "pip install --no-cache-dir "
            "torch transformers fastapi "
            "uvicorn pydantic psutil && "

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
    # DEPLOYMENT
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

                            # =================================
                            # READINESS PROBE
                            # =================================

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
    # CREATE OR UPDATE DEPLOYMENT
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
    # DEPLOYMENT METADATA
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
    # SERVICE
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
    # SERVICE METADATA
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
    # WAIT FOR POD OBJECT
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
    # START RESILIENT POD LOG STREAM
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
    # WAIT FOR APPLICATION READINESS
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
    # LOCAL PORT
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
    # PORT FORWARD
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
    # VERIFY LOCAL ACCESS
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
    # URLS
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
    # RESULT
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


    # ========================================================
    # COMPLETE
    # ========================================================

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


    return (
        deployment_info
    )