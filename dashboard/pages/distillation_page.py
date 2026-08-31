import subprocess
import sys

import streamlit as st

from distillation.database import (
    create_distillation_job,
    get_distillation_job,
)

from distillation.model_selector import (
    AVAILABLE_STUDENT_MODELS,
)

from distillation.models import (
    DistillationConfig,
)

from utils import (
    PROJECT_ROOT,
)


# ============================================================
# START BACKGROUND WORKER
# ============================================================

def start_distillation_worker(
    job_id: str,
):
    """
    Launch the distillation worker as a separate
    background Python process.
    """

    command = [
        sys.executable,
        "-m",
        "distillation.worker",
        job_id,
    ]

    process = subprocess.Popen(
        command,

        cwd=str(
            PROJECT_ROOT
        ),

        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,

        start_new_session=True,
    )

    return process.pid


# ============================================================
# READ LOG FILE
# ============================================================

def read_distillation_log(
    log_path,
    max_characters=30000,
):
    """
    Read the latest portion of a distillation log.
    """

    if not log_path:
        return "Waiting for worker log..."

    try:

        with open(
            log_path,
            "r",
            encoding="utf-8",
            errors="replace",
        ) as handle:

            text = handle.read()

        if len(text) > max_characters:

            text = (
                "[Earlier log output omitted]\n\n"
                + text[-max_characters:]
            )

        return text

    except FileNotFoundError:

        return (
            "Worker has started. "
            "Waiting for log file..."
        )

    except Exception as e:

        return (
            f"Could not read worker log: {e}"
        )


# ============================================================
# JOB STATUS PANEL
# ============================================================

def render_job_status(
    job_id: str,
):
    """
    Render status, progress and console output
    for one distillation job.
    """

    job = get_distillation_job(
        job_id
    )

    if job is None:

        st.error(
            f"Distillation job '{job_id}' "
            "could not be found."
        )

        return


    # ========================================================
    # STATUS HEADER
    # ========================================================

    st.divider()

    st.subheader(
        "Distillation Job"
    )


    status = (
        job.get(
            "status",
            "unknown",
        )
    )

    progress = int(
        job.get(
            "progress",
            0,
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


    status_col1, status_col2, status_col3 = (
        st.columns(
            [
                1,
                1,
                2,
            ]
        )
    )


    status_col1.metric(
        "Status",
        status.capitalize(),
    )


    status_col2.metric(
        "Progress",
        f"{progress}%",
    )


    status_col3.metric(
        "Current Stage",
        stage,
    )


    # ========================================================
    # PROGRESS BAR
    # ========================================================

    st.progress(
        min(
            max(
                progress,
                0,
            ),
            100,
        )
        / 100
    )


    # ========================================================
    # RESULT STATUS
    # ========================================================

    if status == "completed":

        st.success(
            "Distillation completed successfully."
        )


        artifact_path = (
            job.get(
                "artifact_path"
            )
        )


        if artifact_path:

            st.markdown(
                "**Distilled Model Artifact**"
            )

            st.code(
                artifact_path,
                language=None,
            )


        training_summary = (
            job.get(
                "training_summary"
            )
        )


        if training_summary:

            with st.expander(
                "Training Summary"
            ):

                st.json(
                    training_summary
                )


    elif status == "failed":

        st.error(
            "Distillation failed."
        )


        error_message = (
            job.get(
                "error_message"
            )
        )


        if error_message:

            st.code(
                error_message,
                language=None,
            )


    elif status == "queued":

        st.info(
            "Distillation job is queued."
        )


    elif status == "running":

        st.info(
            "Distillation is currently running "
            "in the background."
        )


    # ========================================================
    # LIVE CONSOLE
    # ========================================================

    st.markdown(
        "### Console"
    )


    log_text = (
        read_distillation_log(
            job.get(
                "log_path"
            )
        )
    )


    st.code(
        log_text,
        language=None,
    )


    # ========================================================
    # REFRESH
    # ========================================================

    refresh_col1, refresh_col2 = (
        st.columns(
            [
                1,
                4,
            ]
        )
    )


    with refresh_col1:

        if st.button(
            "Refresh Status",
            use_container_width=True,
            key=f"refresh_{job_id}",
        ):

            st.rerun()


    # ========================================================
    # CLEAR FINISHED JOB FROM PAGE
    # ========================================================

    if status in [
        "completed",
        "failed",
    ]:

        with refresh_col2:

            if st.button(
                "Start Another Distillation",
                use_container_width=False,
                key=f"new_distillation_{job_id}",
            ):

                st.session_state.pop(
                    "active_distillation_job_id",
                    None,
                )

                st.rerun()


# ============================================================
# DISTILLATION PAGE
# ============================================================

def render_distillation_page():
    """
    Render model distillation configuration and job status.
    """

    # ========================================================
    # SELECTED TEACHER
    # ========================================================

    model_id = (
        st.session_state.get(
            "selected_model_id"
        )
    )


    if not model_id:

        st.warning(
            "No teacher model has been selected."
        )

        if st.button(
            "← Back to Model Catalog"
        ):

            st.session_state[
                "dashboard_page"
            ] = "Models"

            st.rerun()

        return


    # ========================================================
    # BACK BUTTON
    # ========================================================

    if st.button(
        "← Back to Model Catalog"
    ):

        st.session_state[
            "dashboard_page"
        ] = "Models"

        st.rerun()


    # ========================================================
    # HEADER
    # ========================================================

    st.title(
        "Model Distillation"
    )

    st.caption(
        "Create a lightweight student model using "
        "knowledge distilled from a selected Model Lake model."
    )


    st.divider()


    # ========================================================
    # TEACHER MODEL
    # ========================================================

    st.subheader(
        "Teacher Model"
    )


    st.code(
        model_id,
        language=None,
    )


    st.info(
        "This model was selected from the Model Lake catalog "
        "and will be used as the teacher model."
    )


    # ========================================================
    # ACTIVE JOB
    # ========================================================

    active_job_id = (
        st.session_state.get(
            "active_distillation_job_id"
        )
    )


    if active_job_id:

        render_job_status(
            active_job_id
        )

        return


    # ========================================================
    # CONFIGURATION
    # ========================================================

    st.divider()

    st.subheader(
        "Distillation Configuration"
    )

    st.caption(
        "Select a lightweight SmolLM2 student and "
        "configure the training job."
    )


    # ========================================================
    # STUDENT MODEL
    # ========================================================

    st.markdown(
        "### Student Model"
    )


    student_names = list(
        AVAILABLE_STUDENT_MODELS.keys()
    )


    default_index = (
        1
        if len(student_names) > 1
        else 0
    )


    selected_student_name = (
        st.radio(
            "Choose the student model",
            options=student_names,
            index=default_index,
            key="distillation_student_model",
        )
    )


    student_info = (
        AVAILABLE_STUDENT_MODELS[
            selected_student_name
        ]
    )


    student_col1, student_col2 = (
        st.columns(
            [
                2,
                1,
            ]
        )
    )


    with student_col1:

        st.markdown(
            "**Hugging Face ID**"
        )

        st.code(
            student_info[
                "hf_id"
            ],
            language=None,
        )


    with student_col2:

        st.markdown(
            "**Student Size**"
        )

        if (
            selected_student_name
            == "SmolLM2-135M"
        ):

            st.write(
                "135M parameters"
            )

        elif (
            selected_student_name
            == "SmolLM2-360M"
        ):

            st.write(
                "360M parameters"
            )

        else:

            st.write(
                selected_student_name
            )


    st.caption(
        student_info.get(
            "note",
            ""
        )
    )


    # ========================================================
    # TRAINING SETTINGS
    # ========================================================

    st.divider()

    st.markdown(
        "### Training Settings"
    )


    setting_col1, setting_col2 = (
        st.columns(2)
    )


    with setting_col1:

        num_samples = (
            st.number_input(
                "Teacher Samples",
                min_value=5,
                max_value=1000,
                value=100,
                step=5,
                key="distillation_num_samples",
                help=(
                    "Number of prompts that will be "
                    "answered by the teacher model."
                ),
            )
        )


    with setting_col2:

        epochs = (
            st.number_input(
                "Training Epochs",
                min_value=1,
                max_value=10,
                value=1,
                step=1,
                key="distillation_epochs",
            )
        )


    learning_rate = (
        st.selectbox(
            "Learning Rate",
            options=[
                1e-5,
                2e-5,
                5e-5,
                1e-4,
            ],
            index=2,
            format_func=(
                lambda value:
                f"{value:.0e}"
            ),
            key="distillation_learning_rate",
        )
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    st.divider()

    st.markdown(
        "### Configuration Summary"
    )


    summary_col1, summary_col2 = (
        st.columns(2)
    )


    with summary_col1:

        st.markdown(
            "**Teacher**"
        )

        st.code(
            model_id,
            language=None,
        )


        st.markdown(
            "**Student**"
        )

        st.code(
            student_info[
                "hf_id"
            ],
            language=None,
        )


    with summary_col2:

        st.metric(
            "Teacher Samples",
            int(
                num_samples
            ),
        )

        st.metric(
            "Epochs",
            int(
                epochs
            ),
        )


        st.caption(
            f"Learning rate: "
            f"{learning_rate:.0e}"
        )


    # ========================================================
    # WARNING
    # ========================================================

    st.divider()


    st.warning(
        "The selected teacher model will be downloaded "
        "and loaded for synthetic-response generation. "
        "Large or non-generative Hugging Face models may "
        "not be compatible with this distillation pipeline."
    )


    # ========================================================
    # START DISTILLATION
    # ========================================================

    action_col1, action_col2 = (
        st.columns(
            [
                3,
                1,
            ]
        )
    )


    with action_col2:

        start_distillation = (
            st.button(
                "Start Distillation",
                type="primary",
                use_container_width=True,
            )
        )


    # ========================================================
    # CREATE + START JOB
    # ========================================================

    if start_distillation:

        try:

            # ------------------------------------------------
            # CREATE CONFIGURATION
            # ------------------------------------------------

            config = DistillationConfig(

                teacher_model=(
                    model_id
                ),

                student_model=(
                    student_info[
                        "hf_id"
                    ]
                ),

                num_samples=int(
                    num_samples
                ),

                epochs=int(
                    epochs
                ),

                learning_rate=float(
                    learning_rate
                ),
            )


            # ------------------------------------------------
            # CREATE SQLITE JOB
            # ------------------------------------------------

            job_id = (
                create_distillation_job(
                    config
                )
            )


            # ------------------------------------------------
            # LAUNCH BACKGROUND WORKER
            # ------------------------------------------------

            pid = (
                start_distillation_worker(
                    job_id
                )
            )


            # ------------------------------------------------
            # STORE CURRENT JOB
            # ------------------------------------------------

            st.session_state[
                "active_distillation_job_id"
            ] = job_id


            st.session_state[
                "active_distillation_worker_pid"
            ] = pid


            st.toast(
                "Distillation started",
                icon="🚀",
            )


            st.rerun()


        except Exception as e:

            st.error(
                "Could not start the "
                "distillation job."
            )

            st.exception(
                e
            )