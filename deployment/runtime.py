"""
Runtime inspection and connectivity recovery for deployed models.

The deployment database records what was created when a model was
deployed, but that information alone does not describe the current
runtime state.

This module combines persisted deployment metadata with live state
from:

- Kubernetes Deployments,
- Kubernetes Pods,
- localhost port-forward processes,
- model health endpoints,
- and model telemetry endpoints.

It also provides explicit recovery of failed Kubernetes port-forward
processes.

Important design distinction:

    get_deployment_runtime()
        -> read-only observation

    ensure_port_forward()
        -> performs recovery when a caller requires connectivity

The dashboard can therefore inspect deployment state without
silently changing infrastructure, while components such as the
continuous evaluator can explicitly request connectivity recovery.
"""

import json
import os
import socket
import subprocess
import time
import urllib.request

from kubernetes import (
    client,
    config,
)

from deployment.database import (
    get_deployment_jobs,
    update_deployment_job,
)


# ============================================================
# LOCAL PROCESS CHECK
# ============================================================

def is_process_alive(
    pid,
):
    """
    Return True if a local process with the supplied PID exists.

    PID existence alone does not prove that the process is the
    expected healthy port-forward. Runtime checks therefore combine
    this with port and HTTP health checks.
    """

    if not pid:

        return False


    try:

        os.kill(
            int(
                pid
            ),
            0,
        )


        return True


    except (
        OSError,
        ValueError,
        TypeError,
    ):

        return False


# ============================================================
# LOCAL PORT CHECK
# ============================================================

def is_port_listening(
    port,
    host="127.0.0.1",
    timeout=0.5,
):
    """
    Check whether a TCP service is listening on the requested
    localhost port.
    """

    if not port:

        return False


    try:

        with socket.create_connection(
            (
                host,
                int(
                    port
                ),
            ),
            timeout=timeout,
        ):

            return True


    except OSError:

        return False


# ============================================================
# HTTP JSON HELPER
# ============================================================

def get_json(
    url,
    timeout=2,
):
    """
    Perform an HTTP GET request and return the parsed JSON body.
    """

    with urllib.request.urlopen(
        url,
        timeout=timeout,
    ) as response:

        if response.status != 200:

            raise RuntimeError(
                f"HTTP {response.status}"
            )


        body = (
            response
            .read()
            .decode(
                "utf-8"
            )
        )


    return json.loads(
        body
    )


# ============================================================
# MODEL TELEMETRY
# ============================================================

def fetch_telemetry(
    local_port,
    timeout=2,
):
    """
    Retrieve telemetry from a locally port-forwarded model.

    Returns
    -------
    dict | None
        Parsed telemetry response, or None when the endpoint cannot
        currently be reached.
    """

    if not local_port:

        return None


    url = (
        f"http://127.0.0.1:"
        f"{int(local_port)}/telemetry"
    )


    try:

        return get_json(
            url,
            timeout=timeout,
        )


    except Exception:

        return None


# ============================================================
# MODEL HEALTH
# ============================================================

def fetch_health(
    local_port,
    timeout=2,
):
    """
    Retrieve the deployed model's local `/health` response.

    Returns parsed JSON when reachable, otherwise None.
    """

    if not local_port:

        return None


    url = (
        f"http://127.0.0.1:"
        f"{int(local_port)}/health"
    )


    try:

        return get_json(
            url,
            timeout=timeout,
        )


    except Exception:

        return None


def check_local_health(
    local_port,
    timeout=2,
):
    """
    Return True when the local `/health` endpoint responds
    successfully.
    """

    return (
        fetch_health(
            local_port,
            timeout=timeout,
        )
        is not None
    )


# ============================================================
# KUBERNETES CLIENTS
# ============================================================

def get_kubernetes_clients():
    """
    Load Kubernetes configuration and create Core/Apps API clients.
    """

    config.load_kube_config()


    core_api = (
        client.CoreV1Api()
    )


    apps_api = (
        client.AppsV1Api()
    )


    return (
        core_api,
        apps_api,
    )


# ============================================================
# POD READINESS
# ============================================================

def pod_is_ready(
    pod,
):
    """
    Return True when Kubernetes reports the Pod condition
    `Ready=True`.
    """

    conditions = (
        pod.status.conditions
        or []
    )


    for condition in conditions:

        if (
            condition.type == "Ready"
            and condition.status == "True"
        ):

            return True


    return False


# ============================================================
# POD RESTART COUNT
# ============================================================

def get_restart_count(
    pod,
):
    """
    Sum restart counts across all containers belonging to a Pod.
    """

    statuses = (
        pod.status.container_statuses
        or []
    )


    return sum(
        status.restart_count
        or 0
        for status
        in statuses
    )


# ============================================================
# KUBERNETES SERVICE EXISTENCE
# ============================================================

def kubernetes_service_exists(
    namespace,
    service_name,
):
    """
    Verify that a deployment's Kubernetes Service still exists.
    """

    if not service_name:

        return False


    try:

        core_api, _ = (
            get_kubernetes_clients()
        )


        core_api.read_namespaced_service(
            name=service_name,
            namespace=namespace,
        )


        return True


    except client.exceptions.ApiException as exc:

        if exc.status == 404:

            return False


        raise


    except Exception:

        return False


# ============================================================
# START REPLACEMENT PORT-FORWARD
# ============================================================

def start_runtime_port_forward(
    namespace,
    service_name,
    local_port,
):
    """
    Start a new background Kubernetes port-forward for an existing
    Model Lake Service.
    """

    print(
        "\nStarting Model Lake runtime port-forward...",
        flush=True,
    )


    print(
        f"Service: {service_name}",
        flush=True,
    )


    print(
        f"Namespace: {namespace}",
        flush=True,
    )


    print(
        f"localhost:{local_port} -> "
        f"{service_name}:80",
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
                f"{int(local_port)}:80"
            ),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


    return process


# ============================================================
# ENSURE PORT-FORWARD CONNECTIVITY
# ============================================================

def ensure_port_forward(
    job,
    attempts=20,
    retry_delay=2,
):
    """
    Ensure that a deployed model has a healthy localhost bridge.

    A Kubernetes deployment can remain completely healthy while the
    separate local `kubectl port-forward` process has terminated.

    This function repairs that recoverable condition.

    Recovery flow:

        Local /health reachable?
             │
          Yes│          No
             │           │
             ▼           ▼
          return     Verify Service
                         ↓
                  Check local port
                         ↓
                Start new port-forward
                         ↓
                   Wait for /health
                         ↓
                  Persist new PID

    The function deliberately refuses to kill an unknown process
    when the required local port is already occupied but does not
    serve the expected Model Lake health endpoint.

    Returns
    -------
    dict
        Recovery state containing whether a restart occurred, the
        current PID, local port, and health response.
    """

    job_id = (
        job.get(
            "job_id"
        )
    )


    namespace = (
        job.get(
            "namespace"
        )
        or "model-lake"
    )


    service_name = (
        job.get(
            "service_name"
        )
    )


    local_port = (
        job.get(
            "local_port"
        )
    )


    old_pid = (
        job.get(
            "port_forward_pid"
        )
    )


    # ========================================================
    # VALIDATE DEPLOYMENT METADATA
    # ========================================================

    if not job_id:

        raise RuntimeError(
            "Deployment job has no job_id."
        )


    if not service_name:

        raise RuntimeError(
            "Deployment has no Kubernetes Service."
        )


    if not local_port:

        raise RuntimeError(
            "Deployment has no assigned localhost port."
        )


    local_port = int(
        local_port
    )


    # ========================================================
    # HEALTHY EXISTING FORWARD
    # ========================================================
    #
    # The HTTP health endpoint is the authoritative local
    # connectivity test. A stored PID is not sufficient.
    # ========================================================

    health = (
        fetch_health(
            local_port,
            timeout=2,
        )
    )


    if health is not None:

        return {

            "restarted":
                False,

            "pid":
                old_pid,

            "local_port":
                local_port,

            "health":
                health,
        }


    # ========================================================
    # LOCAL BRIDGE IS BROKEN
    # ========================================================

    print(
        "\n"
        + "-" * 70,
        flush=True,
    )


    print(
        "MODEL LAKE PORT-FORWARD RECOVERY",
        flush=True,
    )


    print(
        "-" * 70,
        flush=True,
    )


    print(
        f"Deployment: "
        f"{job.get('deployment_name')}",
        flush=True,
    )


    print(
        f"Service: "
        f"{service_name}",
        flush=True,
    )


    print(
        f"Stored port-forward PID: "
        f"{old_pid}",
        flush=True,
    )


    print(
        f"Stored localhost port: "
        f"{local_port}",
        flush=True,
    )


    print(
        "Existing localhost health endpoint "
        "is not reachable.",
        flush=True,
    )


    # ========================================================
    # VERIFY REMOTE KUBERNETES SERVICE STILL EXISTS
    # ========================================================

    if not kubernetes_service_exists(
        namespace=namespace,
        service_name=service_name,
    ):

        raise RuntimeError(
            f"Kubernetes Service '{service_name}' "
            f"does not exist in namespace "
            f"'{namespace}'."
        )


    print(
        "Kubernetes Service exists.",
        flush=True,
    )


    # ========================================================
    # PROTECT UNKNOWN LOCAL PROCESSES
    # ========================================================
    #
    # If another process owns the required port, the runtime does
    # not terminate it automatically. PIDs can be recycled by the
    # operating system, so blindly killing the recorded PID could
    # terminate an unrelated process.
    # ========================================================

    if is_port_listening(
        local_port
    ):

        raise RuntimeError(
            f"localhost:{local_port} is already in use, "
            "but the Model Lake health endpoint is not "
            "responding. Refusing to terminate an "
            "unknown process automatically."
        )


    # ========================================================
    # START REPLACEMENT FORWARD
    # ========================================================

    process = (
        start_runtime_port_forward(
            namespace=namespace,
            service_name=service_name,
            local_port=local_port,
        )
    )


    # ========================================================
    # WAIT FOR RESTORED HEALTH
    # ========================================================

    for attempt in range(
        1,
        attempts + 1,
    ):

        if process.poll() is not None:

            raise RuntimeError(
                "New kubectl port-forward process "
                "terminated unexpectedly."
            )


        health = (
            fetch_health(
                local_port,
                timeout=2,
            )
        )


        if health is not None:

            print(
                "Port-forward restored successfully.",
                flush=True,
            )


            print(
                f"New PID: "
                f"{process.pid}",
                flush=True,
            )


            print(
                f"Endpoint: "
                f"http://127.0.0.1:"
                f"{local_port}/health",
                flush=True,
            )


            # Persist the replacement PID so subsequent dashboard
            # and evaluation operations see the current process.

            update_deployment_job(
                job_id,
                port_forward_pid=(
                    process.pid
                ),
            )


            job[
                "port_forward_pid"
            ] = process.pid


            return {

                "restarted":
                    True,

                "pid":
                    process.pid,

                "local_port":
                    local_port,

                "health":
                    health,
            }


        print(
            f"Waiting for restored endpoint "
            f"{attempt}/{attempts}...",
            flush=True,
        )


        time.sleep(
            retry_delay
        )


    # ========================================================
    # RECOVERY FAILED
    # ========================================================

    try:

        process.terminate()


    except Exception:

        pass


    raise RuntimeError(
        "Port-forward started, but the model "
        "health endpoint never became reachable."
    )


# ============================================================
# BUILD LIVE STATE FOR ONE DEPLOYMENT
# ============================================================

def get_deployment_runtime(
    job,
    core_api,
    apps_api,
):
    """
    Combine persisted deployment metadata with live runtime state.

    This function is intentionally read-only. It does not repair
    port-forwards automatically.

    Information is gathered from:

    - the deployment database,
    - Kubernetes Deployment state,
    - Kubernetes Pod state,
    - local process state,
    - local TCP state,
    - `/health`,
    - and `/telemetry`.

    Returns
    -------
    dict
        Combined lifecycle and runtime representation.
    """

    namespace = (
        job.get(
            "namespace"
        )
        or "model-lake"
    )


    deployment_name = (
        job.get(
            "deployment_name"
        )
    )


    service_name = (
        job.get(
            "service_name"
        )
    )


    selector = (
        job.get(
            "selector"
        )
    )


    local_port = (
        job.get(
            "local_port"
        )
    )


    # ========================================================
    # BASE DATABASE-BACKED STATE
    # ========================================================

    runtime = {

        "job_id":
            job.get(
                "job_id"
            ),

        "distillation_job_id":
            job.get(
                "distillation_job_id"
            ),

        "artifact_path":
            job.get(
                "artifact_path"
            ),

        "created_at":
            job.get(
                "created_at"
            ),

        "completed_at":
            job.get(
                "completed_at"
            ),

        "namespace":
            namespace,

        "deployment_name":
            deployment_name,

        "deployment_uid":
            job.get(
                "deployment_uid"
            ),

        "service_name":
            service_name,

        "service_uid":
            job.get(
                "service_uid"
            ),

        "service_cluster_ip":
            job.get(
                "service_cluster_ip"
            ),

        "selector":
            selector,

        "local_port":
            local_port,

        "port_forward_pid":
            job.get(
                "port_forward_pid"
            ),

        "pod_names":
            [],

        "pod_uids":
            [],

        "pod_phases":
            [],

        "pod_ready":
            False,

        "restart_count":
            0,

        "desired_replicas":
            0,

        "available_replicas":
            0,

        "kubernetes_status":
            "Unknown",

        "health":
            None,

        "telemetry":
            None,

        "port_forward_alive":
            False,

        "local_port_listening":
            False,

        "endpoint_reachable":
            False,

        "runtime_status":
            "Unknown",
    }


    # ========================================================
    # LIVE KUBERNETES DEPLOYMENT STATE
    # ========================================================

    if deployment_name:

        try:

            deployment = (
                apps_api
                .read_namespaced_deployment(
                    name=deployment_name,
                    namespace=namespace,
                )
            )


            runtime[
                "desired_replicas"
            ] = (
                deployment
                .spec
                .replicas
                or 0
            )


            runtime[
                "available_replicas"
            ] = (
                deployment
                .status
                .available_replicas
                or 0
            )


            if (
                runtime[
                    "available_replicas"
                ]
                > 0
            ):

                runtime[
                    "kubernetes_status"
                ] = "Available"


            else:

                runtime[
                    "kubernetes_status"
                ] = "Unavailable"


        except client.exceptions.ApiException as exc:

            if exc.status == 404:

                runtime[
                    "kubernetes_status"
                ] = "Missing"


            else:

                runtime[
                    "kubernetes_status"
                ] = "Error"


        except Exception:

            runtime[
                "kubernetes_status"
            ] = "Error"


    # ========================================================
    # LIVE POD STATE
    # ========================================================

    if selector:

        try:

            pod_list = (
                core_api
                .list_namespaced_pod(
                    namespace=namespace,
                    label_selector=selector,
                )
            )


            for pod in pod_list.items:

                runtime[
                    "pod_names"
                ].append(
                    pod.metadata.name
                )


                runtime[
                    "pod_uids"
                ].append(
                    str(
                        pod.metadata.uid
                    )
                )


                runtime[
                    "pod_phases"
                ].append(
                    pod.status.phase
                    or "Unknown"
                )


                runtime[
                    "restart_count"
                ] += (
                    get_restart_count(
                        pod
                    )
                )


                if pod_is_ready(
                    pod
                ):

                    runtime[
                        "pod_ready"
                    ] = True


        except Exception:

            # Runtime inspection should remain useful even if Pod
            # state cannot temporarily be retrieved.

            pass


    # ========================================================
    # LOCAL BRIDGE STATE
    # ========================================================

    runtime[
        "port_forward_alive"
    ] = is_process_alive(
        runtime[
            "port_forward_pid"
        ]
    )


    runtime[
        "local_port_listening"
    ] = is_port_listening(
        local_port
    )


    # ========================================================
    # MODEL HEALTH + TELEMETRY
    # ========================================================

    health = (
        fetch_health(
            local_port
        )
    )


    telemetry = (
        fetch_telemetry(
            local_port
        )
    )


    runtime[
        "health"
    ] = health


    runtime[
        "telemetry"
    ] = telemetry


    runtime[
        "endpoint_reachable"
    ] = (
        health is not None
    )


    # ========================================================
    # DERIVE USER-FACING RUNTIME STATUS
    # ========================================================
    #
    # Running:
    #   Kubernetes reports Ready and localhost health works.
    #
    # Disconnected:
    #   Kubernetes reports Ready, but the local bridge is missing.
    #
    # Starting:
    #   A Pod is Running but not yet Ready/reachable.
    #
    # Missing:
    #   The persisted deployment has no corresponding Kubernetes
    #   Deployment anymore.
    # ========================================================

    if (
        runtime[
            "pod_ready"
        ]
        and runtime[
            "endpoint_reachable"
        ]
    ):

        runtime[
            "runtime_status"
        ] = "Running"


    elif (
        runtime[
            "pod_ready"
        ]
        and not runtime[
            "endpoint_reachable"
        ]
    ):

        runtime[
            "runtime_status"
        ] = "Disconnected"


    elif (
        runtime[
            "pod_phases"
        ]
        and any(
            phase == "Running"
            for phase
            in runtime[
                "pod_phases"
            ]
        )
    ):

        runtime[
            "runtime_status"
        ] = "Starting"


    elif (
        runtime[
            "kubernetes_status"
        ]
        == "Missing"
    ):

        runtime[
            "runtime_status"
        ] = "Missing"


    elif runtime[
        "pod_phases"
    ]:

        runtime[
            "runtime_status"
        ] = (
            runtime[
                "pod_phases"
            ][0]
        )


    else:

        runtime[
            "runtime_status"
        ] = "Unavailable"


    return runtime


# ============================================================
# DEDUPLICATE DEPLOYMENT HISTORY
# ============================================================

def deduplicate_deployment_jobs(
    jobs,
):
    """
    Collapse historical database rows into one record per live
    Kubernetes Deployment.

    Re-deploying the same artifact can create another deployment-job
    history row while updating the same Kubernetes Deployment.

    Because `get_deployment_jobs()` returns newest entries first,
    the newest record for each deployment name is retained.
    """

    unique_jobs = []

    seen_deployments = set()


    for job in jobs:

        deployment_name = (
            job.get(
                "deployment_name"
            )
        )


        if not deployment_name:

            continue


        if deployment_name in seen_deployments:

            continue


        seen_deployments.add(
            deployment_name
        )


        unique_jobs.append(
            job
        )


    return unique_jobs


# ============================================================
# GET ALL DEPLOYED MODEL RUNTIMES
# ============================================================

def get_deployed_models_runtime(
    limit=100,
):
    """
    Return combined live runtime information for completed Model
    Lake deployments.

    Historical deployment rows pointing to the same Kubernetes
    Deployment are deduplicated before inspection.

    If Kubernetes cannot currently be reached, database-backed
    information is still returned so the dashboard remains usable.
    """

    jobs = (
        get_deployment_jobs(
            limit=limit
        )
    )


    # Only completed jobs with an actual Kubernetes Deployment
    # name represent deployable runtime entries.

    jobs = [
        job
        for job in jobs
        if (
            job.get(
                "status"
            )
            == "completed"
            and job.get(
                "deployment_name"
            )
        )
    ]


    jobs = (
        deduplicate_deployment_jobs(
            jobs
        )
    )


    if not jobs:

        return []


    # ========================================================
    # TRY TO CONNECT TO KUBERNETES
    # ========================================================

    try:

        (
            core_api,
            apps_api,
        ) = (
            get_kubernetes_clients()
        )


    except Exception:

        # ----------------------------------------------------
        # Kubernetes may be temporarily unavailable even though
        # persisted deployment records still exist.
        #
        # Return a degraded database-backed view instead of making
        # the dashboard fail completely.
        # ----------------------------------------------------

        results = []


        for job in jobs:

            results.append(
                {
                    **job,

                    "pod_names":
                        job.get(
                            "pod_names"
                        )
                        or [],

                    "pod_uids":
                        job.get(
                            "pod_uids"
                        )
                        or [],

                    "pod_phases":
                        [],

                    "pod_ready":
                        False,

                    "restart_count":
                        0,

                    "desired_replicas":
                        0,

                    "available_replicas":
                        0,

                    "kubernetes_status":
                        "Unavailable",

                    "health":
                        None,

                    "telemetry":
                        None,

                    "port_forward_alive":
                        is_process_alive(
                            job.get(
                                "port_forward_pid"
                            )
                        ),

                    "local_port_listening":
                        is_port_listening(
                            job.get(
                                "local_port"
                            )
                        ),

                    "endpoint_reachable":
                        False,

                    "runtime_status":
                        "Unavailable",
                }
            )


        return results


    # ========================================================
    # BUILD LIVE STATE
    # ========================================================

    results = []


    for job in jobs:

        results.append(
            get_deployment_runtime(
                job=job,
                core_api=core_api,
                apps_api=apps_api,
            )
        )


    return results