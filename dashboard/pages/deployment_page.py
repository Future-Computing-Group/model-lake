import subprocess
import sys

import streamlit as st

from deployment import (
    DeploymentConfig,
    create_deployment_job,
    get_deployment_job,
)

from utils import (
    PROJECT_ROOT,
)


# ============================================================
# SETTINGS
# ============================================================

REFRESH_INTERVAL = "2s"

CONSOLE_HEIGHT = 320

MAX_LOG_CHARACTERS = 40000


# ============================================================
# START WORKER
# ============================================================

def start_deployment_worker(
    job_id,
):

    process = subprocess.Popen(

        [
            sys.executable,
            "-m",
            "deployment.worker",
            job_id,
        ],

        cwd=str(
            PROJECT_ROOT
        ),

        stdout=subprocess.DEVNULL,

        stderr=subprocess.DEVNULL,

        start_new_session=True,
    )

    return process.pid


# ============================================================
# READ LOG
# ============================================================

def read_log(
    log_path,
    waiting_message,
):

    if not log_path:

        return waiting_message

    try:

        with open(

            log_path,

            "r",

            encoding="utf-8",

            errors="replace",

        ) as handle:

            text = handle.read()

        if len(
            text
        ) > MAX_LOG_CHARACTERS:

            text = (

                "[Earlier output omitted]\n\n"

                + text[
                    -MAX_LOG_CHARACTERS:
                ]
            )

        if not text.strip():

            return waiting_message

        return text

    except FileNotFoundError:

        return waiting_message

    except Exception as exc:

        return (
            f"Could not read log:\n"
            f"{exc}"
        )


# ============================================================
# ONE CONSOLE
# ============================================================

def render_console(
    title,
    text,
):

    st.markdown(
        f"### {title}"
    )

    with st.container(

        height=CONSOLE_HEIGHT,

        border=True,

    ):

        st.code(
            text,
            language=None,
        )


# ============================================================
# BOTH CONSOLES
# ============================================================

def render_logs(
    job,
):

    worker_text = (
        read_log(

            job.get(
                "log_path"
            ),

            (
                "Waiting for deployment "
                "worker output..."
            ),
        )
    )

    render_console(
        "Deployment Console",
        worker_text,
    )


    pod_names = (
        job.get(
            "pod_names"
        )
        or []
    )

    if pod_names:

        st.caption(
            "Current Pod: "
            + ", ".join(
                pod_names
            )
        )

    pod_text = (
        read_log(

            job.get(
                "pod_log_path"
            ),

            (
                "Waiting for Kubernetes Pod...\n\n"
                "Pod logs will appear here as soon "
                "as the model container starts."
            ),
        )
    )

    render_console(
        "Model Pod Console",
        pod_text,
    )


# ============================================================
# STATUS METRICS
# ============================================================

def render_status(
    job,
):

    status = (
        job.get(
            "status",
            "unknown"
        )
        or "unknown"
    )

    progress = int(
        job.get(
            "progress",
            0
        )
        or 0
    )

    stage = (
        job.get(
            "current_stage",
            "Waiting..."
        )
        or "Waiting..."
    )

    col1, col2, col3 = (
        st.columns(
            [
                1,
                1,
                2,
            ]
        )
    )

    col1.metric(
        "Status",
        status.capitalize(),
    )

    col2.metric(
        "Progress",
        f"{progress}%",
    )

    col3.metric(
        "Current Stage",
        stage,
    )

    st.progress(

        min(
            max(
                progress,
                0
            ),
            100
        )

        / 100
    )

    return status


# ============================================================
# LIVE DEPLOYMENT
# ============================================================

@st.fragment(
    run_every=REFRESH_INTERVAL
)
def render_live_deployment(
    job_id,
):

    job = get_deployment_job(
        job_id
    )

    if not job:

        st.error(
            "Deployment job could not be found."
        )

        return

    status = (
        render_status(
            job
        )
    )

    if status == "queued":

        st.info(
            "Deployment job is queued."
        )

    elif status == "running":

        st.info(
            "Deployment is running in the background. "
            "Pod startup may take several minutes while "
            "dependencies and the model are loaded."
        )

    render_logs(
        job
    )

    if status in [
        "completed",
        "failed",
    ]:

        st.rerun()


# ============================================================
# FINISHED DEPLOYMENT
# ============================================================

def render_finished_deployment(
    job,
):

    status = (
        render_status(
            job
        )
    )

    if status == "completed":

        st.success(
            "Model deployed successfully."
        )

        info = (
            job.get(
                "deployment_info"
            )
            or {}
        )

        # ====================================================
        # KUBERNETES INFO
        # ====================================================

        st.markdown(
            "### Kubernetes Resources"
        )

        k1, k2, k3 = (
            st.columns(3)
        )

        k1.metric(
            "Namespace",
            job.get(
                "namespace",
                "N/A"
            ),
        )

        k2.metric(
            "Local Port",
            job.get(
                "local_port",
                "N/A"
            ),
        )

        k3.metric(
            "Pods",
            len(
                job.get(
                    "pod_names"
                )
                or []
            ),
        )

        st.markdown(
            "**Deployment**"
        )

        st.code(
            job.get(
                "deployment_name",
                ""
            ),
            language=None,
        )

        st.markdown(
            "**Service**"
        )

        st.code(
            job.get(
                "service_name",
                ""
            ),
            language=None,
        )

        pod_names = (
            job.get(
                "pod_names"
            )
            or []
        )

        if pod_names:

            st.markdown(
                "**Current Pod(s)**"
            )

            st.code(
                "\n".join(
                    pod_names
                ),
                language=None,
            )

        # ====================================================
        # ENDPOINTS
        # ====================================================

        st.markdown(
            "### Model Endpoints"
        )

        health_url = (
            job.get(
                "health_url"
            )
            or info.get(
                "health_url"
            )
            or ""
        )

        generate_url = (
            job.get(
                "generate_url"
            )
            or info.get(
                "generate_url"
            )
            or ""
        )

        telemetry_url = (
            job.get(
                "telemetry_url"
            )
            or info.get(
                "telemetry_url"
            )
            or ""
        )

        st.code(
            (
                f"Health:    {health_url}\n"
                f"Inference: {generate_url}\n"
                f"Telemetry: {telemetry_url}"
            ),
            language=None,
        )

        if health_url:

            st.link_button(
                "Open Health Endpoint",
                health_url,
            )

        if telemetry_url:

            st.link_button(
                "Open Telemetry Endpoint",
                telemetry_url,
            )

        if not st.session_state.get(
            f"deployment_toast_"
            f"{job['job_id']}",
            False,
        ):

            st.toast(
                "Model deployment completed!",
                icon="✅",
            )

            st.session_state[
                f"deployment_toast_"
                f"{job['job_id']}"
            ] = True


    elif status == "failed":

        st.error(
            "Deployment failed."
        )

        error_message = (
            job.get(
                "error_message"
            )
        )

        if error_message:

            st.markdown(
                "### Error"
            )

            st.code(
                error_message,
                language=None,
            )


    # Keep both logs available even after finish/failure.

    render_logs(
        job
    )


    st.divider()

    if st.button(
        "Back to Distilled Models",
        key=(
            f"deployment_back_"
            f"{job['job_id']}"
        ),
    ):

        st.session_state.pop(
            "active_deployment_job_id",
            None,
        )

        st.session_state.pop(
            "active_deployment_worker_pid",
            None,
        )

        st.session_state[
            "dashboard_page"
        ] = "DistilledModels"

        st.rerun()


# ============================================================
# PAGE
# ============================================================

def render_deployment_page():

    artifact_path = (
        st.session_state.get(
            "selected_artifact_path"
        )
    )

    distillation_job_id = (
        st.session_state.get(
            "selected_distilled_job_id"
        )
    )

    model_name = (
        st.session_state.get(
            "selected_distilled_model",
            "Distilled Model"
        )
    )


    # ========================================================
    # NO MODEL
    # ========================================================

    if not artifact_path:

        st.warning(
            "No distilled model selected."
        )

        if st.button(
            "← Back to Distilled Models"
        ):

            st.session_state[
                "dashboard_page"
            ] = "DistilledModels"

            st.rerun()

        return


    # ========================================================
    # BACK
    # ========================================================

    if st.button(
        "← Back to Distilled Models"
    ):

        st.session_state[
            "dashboard_page"
        ] = "DistilledModels"

        st.rerun()


    # ========================================================
    # HEADER
    # ========================================================

    st.title(
        "Deploy Model"
    )

    st.caption(
        "Deploy a distilled model to the "
        "Model Lake Kubernetes environment."
    )

    st.divider()


    # ========================================================
    # SELECTED MODEL
    # ========================================================

    st.subheader(
        "Selected Model"
    )

    st.markdown(
        f"**{model_name}**"
    )

    st.code(
        artifact_path,
        language=None,
    )


    # ========================================================
    # ACTIVE DEPLOYMENT
    # ========================================================

    active_job_id = (
        st.session_state.get(
            "active_deployment_job_id"
        )
    )

    if active_job_id:

        job = get_deployment_job(
            active_job_id
        )

        if not job:

            st.error(
                "Deployment job not found."
            )

            return

        st.divider()

        st.subheader(
            "Deployment Job"
        )

        st.caption(
            f"Job ID: "
            f"{active_job_id}"
        )

        if job.get(
            "status"
        ) in [
            "queued",
            "running",
        ]:

            render_live_deployment(
                active_job_id
            )

        else:

            render_finished_deployment(
                job
            )

        return


    # ========================================================
    # CONFIGURATION
    # ========================================================

    st.divider()

    st.subheader(
        "Deployment Configuration"
    )

    namespace = (
        st.text_input(

            "Kubernetes Namespace",

            value="model-lake",
        )
    )

    replicas = (
        st.number_input(

            "Replicas",

            min_value=1,

            max_value=5,

            value=1,

            step=1,
        )
    )

    st.info(
        "The deployment dashboard will show both "
        "the Model Lake deployment process and the "
        "live Kubernetes Pod logs. The Pod will only "
        "be marked Ready once its /health endpoint "
        "responds successfully."
    )


    # ========================================================
    # START DEPLOYMENT
    # ========================================================

    if st.button(

        "Deploy Model",

        type="primary",
    ):

        try:

            config = DeploymentConfig(

                artifact_path=(
                    artifact_path
                ),

                distillation_job_id=(
                    distillation_job_id
                ),

                namespace=(
                    namespace
                ),

                replicas=int(
                    replicas
                ),
            )

            job_id = (
                create_deployment_job(
                    config
                )
            )

            pid = (
                start_deployment_worker(
                    job_id
                )
            )

            st.session_state[
                "active_deployment_job_id"
            ] = job_id

            st.session_state[
                "active_deployment_worker_pid"
            ] = pid

            st.toast(
                "Deployment started",
                icon="🚀",
            )

            st.rerun()

        except Exception as exc:

            st.error(
                "Could not start deployment."
            )

            st.exception(
                exc
            )