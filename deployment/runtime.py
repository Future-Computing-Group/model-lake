import os
import urllib.request
import json

from kubernetes import (
    client,
    config,
)

from deployment.database import (
    get_deployment_jobs,
)


# ============================================================
# PROCESS CHECK
# ============================================================

def is_process_alive(
    pid,
):
    """
    Check whether a local background process is still alive.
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
# TELEMETRY
# ============================================================

def fetch_telemetry(
    local_port,
    timeout=2,
):
    """
    Read telemetry from a locally port-forwarded model.

    Returns None when the endpoint is not reachable.
    """

    if not local_port:
        return None


    url = (
        f"http://127.0.0.1:"
        f"{local_port}/telemetry"
    )


    try:

        with urllib.request.urlopen(
            url,
            timeout=timeout,
        ) as response:

            if response.status != 200:
                return None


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
    Check the locally exposed model health endpoint.
    """

    if not local_port:
        return None


    url = (
        f"http://127.0.0.1:"
        f"{local_port}/health"
    )


    try:

        with urllib.request.urlopen(
            url,
            timeout=timeout,
        ) as response:

            if response.status != 200:
                return None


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


    except Exception:

        return None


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
    Determine whether Kubernetes reports a Pod as Ready.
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
    Sum restart counts across all containers.
    """

    statuses = (
        pod.status.container_statuses
        or []
    )


    return sum(
        status.restart_count or 0
        for status in statuses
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
    Combine persisted Model Lake deployment information
    with live Kubernetes and telemetry state.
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
                deployment.spec.replicas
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


            runtime[
                "kubernetes_status"
            ] = "Available"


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


    # ========================================================
    # HEALTH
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
# ALL DEPLOYED MODELS
# ============================================================

def get_deployed_models_runtime(
    limit=100,
):
    """
    Return live information for completed deployments.

    Newest deployments are returned first.
    """

    jobs = (
        get_deployment_jobs(
            limit=limit
        )
    )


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


    if not jobs:
        return []


    try:

        (
            core_api,
            apps_api,
        ) = get_kubernetes_clients()


    except Exception:

        # Still return database-backed data even when
        # Minikube/Kubernetes cannot currently be reached.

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

                "endpoint_reachable":
                    False,

                "runtime_status":
                    "Unavailable",
            })


        return results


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