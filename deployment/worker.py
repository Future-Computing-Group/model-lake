import sys
import traceback

from contextlib import (
    redirect_stderr,
    redirect_stdout,
)

from pathlib import (
    Path,
)


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)

if str(PROJECT_ROOT) not in sys.path:

    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )


# ============================================================
# IMPORTS
# ============================================================

from deployment.database import (
    get_deployment_job,
    update_deployment_job,
    utc_now_iso,
)

from deployment.deployer import (
    deploy_model,
)


# ============================================================
# LOG DIRECTORY
# ============================================================

LOG_DIR = (
    PROJECT_ROOT
    / "logs"
    / "deployment"
)

LOG_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# WORKER
# ============================================================

def run_worker(
    job_id,
):

    job = get_deployment_job(
        job_id
    )

    if job is None:

        raise RuntimeError(
            f"Unknown deployment job: "
            f"{job_id}"
        )


    # ========================================================
    # LOG PATHS
    # ========================================================

    worker_log_path = (
        LOG_DIR
        / f"{job_id}.log"
    )

    pod_log_path = (
        LOG_DIR
        / f"{job_id}_pod.log"
    )


    update_deployment_job(

        job_id,

        log_path=str(
            worker_log_path
        ),

        pod_log_path=str(
            pod_log_path
        ),

        status="running",

        progress=1,

        current_stage=(
            "Starting deployment"
        ),

        started_at=(
            utc_now_iso()
        ),

        error_message=None,
    )


    # ========================================================
    # WORKER LOG
    # ========================================================

    with worker_log_path.open(

        "a",

        encoding="utf-8",

        buffering=1,

    ) as worker_log:

        with redirect_stdout(
            worker_log
        ), redirect_stderr(
            worker_log
        ):

            try:

                print(
                    "=" * 70,
                    flush=True,
                )

                print(
                    "MODEL LAKE DEPLOYMENT WORKER",
                    flush=True,
                )

                print(
                    "=" * 70,
                    flush=True,
                )

                print(
                    f"Job: {job_id}",
                    flush=True,
                )

                print(
                    f"Artifact: "
                    f"{job['artifact_path']}",
                    flush=True,
                )

                print(
                    f"Pod log: "
                    f"{pod_log_path}",
                    flush=True,
                )

                print(
                    "=" * 70,
                    flush=True,
                )


                # ============================================
                # PROGRESS CALLBACK
                # ============================================

                def progress_callback(
                    progress,
                    stage,
                ):

                    update_deployment_job(

                        job_id,

                        progress=int(
                            progress
                        ),

                        current_stage=(
                            stage
                        ),
                    )


                # ============================================
                # METADATA CALLBACK
                # ============================================

                def metadata_callback(
                    **metadata,
                ):

                    update_deployment_job(

                        job_id,

                        **metadata,
                    )


                # ============================================
                # DEPLOY
                # ============================================

                deployment_info = (
                    deploy_model(

                        artifact_path=(
                            job[
                                "artifact_path"
                            ]
                        ),

                        namespace=(
                            job[
                                "namespace"
                            ]
                        ),

                        replicas=int(
                            job[
                                "replicas"
                            ]
                        ),

                        progress_callback=(
                            progress_callback
                        ),

                        metadata_callback=(
                            metadata_callback
                        ),

                        pod_log_path=(
                            pod_log_path
                        ),
                    )
                )


                # ============================================
                # SAVE FINAL INFORMATION
                # ============================================

                update_deployment_job(

                    job_id,

                    status="completed",

                    progress=100,

                    current_stage="Completed",

                    deployment_name=(
                        deployment_info[
                            "deployment_name"
                        ]
                    ),

                    deployment_uid=(
                        deployment_info[
                            "deployment_uid"
                        ]
                    ),

                    service_name=(
                        deployment_info[
                            "service_name"
                        ]
                    ),

                    service_uid=(
                        deployment_info[
                            "service_uid"
                        ]
                    ),

                    service_cluster_ip=(
                        deployment_info[
                            "service_cluster_ip"
                        ]
                    ),

                    selector=(
                        deployment_info[
                            "selector"
                        ]
                    ),

                    pod_names=(
                        deployment_info[
                            "pod_names"
                        ]
                    ),

                    pod_uids=(
                        deployment_info[
                            "pod_uids"
                        ]
                    ),

                    local_port=(
                        deployment_info[
                            "local_port"
                        ]
                    ),

                    port_forward_pid=(
                        deployment_info[
                            "port_forward_pid"
                        ]
                    ),

                    minikube_mount_pid=(
                        deployment_info[
                            "minikube_mount_pid"
                        ]
                    ),

                    pod_log_path=(
                        deployment_info[
                            "pod_log_path"
                        ]
                    ),

                    pod_log_pid=(
                        deployment_info[
                            "pod_log_pid"
                        ]
                    ),

                    health_url=(
                        deployment_info[
                            "health_url"
                        ]
                    ),

                    generate_url=(
                        deployment_info[
                            "generate_url"
                        ]
                    ),

                    telemetry_url=(
                        deployment_info[
                            "telemetry_url"
                        ]
                    ),

                    deployment_info=(
                        deployment_info
                    ),

                    completed_at=(
                        utc_now_iso()
                    ),
                )


                print(
                    "\nDeployment metadata saved "
                    "to Model Lake database.",
                    flush=True,
                )


            except Exception as exc:

                error_message = (

                    f"{type(exc).__name__}: "
                    f"{exc}"
                )

                update_deployment_job(

                    job_id,

                    status="failed",

                    current_stage="Failed",

                    error_message=(
                        error_message
                    ),

                    completed_at=(
                        utc_now_iso()
                    ),
                )

                print(
                    "\n"
                    + "=" * 70,
                    flush=True,
                )

                print(
                    "DEPLOYMENT FAILED",
                    flush=True,
                )

                print(
                    "=" * 70,
                    flush=True,
                )

                print(
                    error_message,
                    flush=True,
                )

                print(
                    traceback.format_exc(),
                    flush=True,
                )

                raise


# ============================================================
# ENTRYPOINT
# ============================================================

if __name__ == "__main__":

    if len(
        sys.argv
    ) != 2:

        print(
            "Usage:"
        )

        print(
            "python -m deployment.worker "
            "<job_id>"
        )

        sys.exit(
            1
        )

    try:

        run_worker(
            sys.argv[1]
        )

    except Exception:

        sys.exit(
            1
        )