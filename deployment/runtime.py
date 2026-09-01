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
# PROCESS CHECK
# ============================================================

def is_process_alive(
    pid,
):
    """
    Check whether a local process PID currently exists.

    Note:
    PID existence alone does not prove that the expected
    port-forward is healthy. We always combine this with
    port and health checks.
    """

    if not pid:
        return False

    try:

        os.kill(
            int(pid),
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
# PORT CHECK
# ============================================================

def is_port_listening(
    port,
    host="127.0.0.1",
    timeout=0.5,
):
    """
    Check whether something is listening on a localhost port.
    """

    if not port:
        return False

    try:

        with socket.create_connection(

            (
                host,
                int(port),
            ),

            timeout=timeout,

        ):

            return True

    except OSError:

        return False


# ============================================================
# JSON GET
# ============================================================

def get_json(
    url,
    timeout=2,
):
    """
    Perform a simple HTTP GET and parse JSON.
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
# TELEMETRY
# ============================================================

def fetch_telemetry(
    local_port,
    timeout=2,
):
    """
    Read telemetry from a locally port-forwarded model.

    Returns None if the endpoint cannot be reached.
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
# HEALTH
# ============================================================

def fetch_health(
    local_port,
    timeout=2,
):
    """
    Read the model health endpoint.

    Returns parsed JSON or None.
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


# ============================================================
# BOOLEAN HEALTH CHECK
# ============================================================

def check_local_health(
    local_port,
    timeout=2,
):
    """
    Return True when the model's localhost /health
    endpoint responds successfully.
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
    Create Kubernetes API clients.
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
# POD READY CHECK
# ============================================================

def pod_is_ready(
    pod,
):
    """
    Return True when Kubernetes reports Pod Ready=True.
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
# RESTART COUNT
# ============================================================

def get_restart_count(
    pod,
):
    """
    Sum restart counts across containers in a Pod.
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
# SERVICE CHECK
# ============================================================

def kubernetes_service_exists(
    namespace,
    service_name,
):
    """
    Verify that the Kubernetes Service still exists.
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
# START PORT FORWARD
# ============================================================

def start_runtime_port_forward(
    namespace,
    service_name,
    local_port,
):
    """
    Start a new background kubectl port-forward process.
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
# ENSURE PORT FORWARD
# ============================================================

def ensure_port_forward(
    job,
    attempts=20,
    retry_delay=2,
):
    """
    Ensure that a deployed Model Lake model has a working
    localhost port-forward.

    If the original kubectl port-forward process has died,
    a new one is automatically created.

    The new PID is persisted back into deployment_jobs.

    Returns:
        {
            "restarted": bool,
            "pid": int,
            "local_port": int,
            "health": dict
        }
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
    # VALIDATE METADATA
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
    # EXISTING FORWARD IS HEALTHY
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
    # FORWARD IS BROKEN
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
    # VERIFY KUBERNETES SERVICE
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
    # CHECK LOCAL PORT
    # ========================================================

    if is_port_listening(
        local_port
    ):
        """
        Something else owns this port.

        Do NOT kill it automatically because an old PID
        can theoretically have been reused by another
        operating-system process.
        """

        raise RuntimeError(
            f"localhost:{local_port} is already in use, "
            "but the Model Lake health endpoint is not "
            "responding. Refusing to terminate an "
            "unknown process automatically."
        )


    # ========================================================
    # START NEW FORWARD
    # ========================================================

    process = (
        start_runtime_port_forward(

            namespace=namespace,

            service_name=service_name,

            local_port=local_port,
        )
    )


    # ========================================================
    # WAIT FOR PROCESS + HEALTH
    # ========================================================

    for attempt in range(
        1,
        attempts + 1,
    ):

        if (
            process.poll()
            is not None
        ):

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


            # ================================================
            # UPDATE DATABASE
            # ================================================

            update_deployment_job(

                job_id,

                port_forward_pid=(
                    process.pid
                ),
            )


            # Also update the in-memory object so code that
            # continues using this dictionary gets the
            # current PID.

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
    # FAILED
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
# ONE DEPLOYMENT RUNTIME
# ============================================================

def get_deployment_runtime(
    job,
    core_api,
    apps_api,
):
    """
    Combine persisted Model Lake deployment metadata with
    live Kubernetes and model telemetry state.

    This function is read-only. It does NOT automatically
    repair port-forwards. The evaluator explicitly invokes
    ensure_port_forward() when it needs the model.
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
    # BASE RESULT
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
    # DEPLOYMENT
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
    # PODS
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

            pass


    # ========================================================
    # LOCAL PROCESS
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
    # HEALTH + TELEMETRY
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
    # EFFECTIVE STATUS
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
        """
        Kubernetes application is healthy, but the local
        bridge is gone.

        We call this Disconnected rather than Starting.
        """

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
# DEDUPLICATE DEPLOYMENTS
# ============================================================

def deduplicate_deployment_jobs(
    jobs,
):
    """
    deployment_jobs contains the history of deployment
    invocations.

    Re-deploying the same artifact can therefore produce
    multiple SQLite rows for the same Kubernetes Deployment.

    For live runtime purposes we only want ONE record for
    each actual Kubernetes Deployment.

    get_deployment_jobs() already returns newest first,
    therefore the first record for each deployment_name wins.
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
# ALL DEPLOYED MODELS
# ============================================================

def get_deployed_models_runtime(
    limit=100,
):
    """
    Return live runtime information for successfully deployed
    models.

    Duplicate historical deployment records pointing to the
    same Kubernetes Deployment are removed.

    Newest deployment record wins.
    """

    jobs = (
        get_deployment_jobs(
            limit=limit
        )
    )


    # ========================================================
    # COMPLETED DEPLOYMENTS ONLY
    # ========================================================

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


    # ========================================================
    # DEDUPLICATE
    # ========================================================

    jobs = (
        deduplicate_deployment_jobs(
            jobs
        )
    )


    if not jobs:

        return []


    # ========================================================
    # KUBERNETES CLIENT
    # ========================================================

    try:

        (
            core_api,
            apps_api,
        ) = (
            get_kubernetes_clients()
        )


    except Exception:

        # Kubernetes itself cannot currently be reached.
        # Still return database-backed information so the
        # Streamlit page remains functional.

        results = []


        for job in jobs:

            results.append({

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
            })


        return results


    # ========================================================
    # LIVE RUNTIME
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