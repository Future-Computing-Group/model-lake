from pathlib import Path

import pandas as pd
import streamlit as st

from distillation.database import (
    get_completed_distillation_jobs,
)


# ============================================================
# HELPERS
# ============================================================

def format_model_name(
    model_id: str,
):
    """
    Return only the model name portion of a Hugging Face ID.
    """

    if not model_id:
        return "Unknown"

    return str(
        model_id
    ).split("/")[-1]


def format_date(
    value,
):
    """
    Format ISO timestamp for display.
    """

    if not value:
        return "N/A"

    try:

        timestamp = pd.to_datetime(
            value,
            utc=True,
        )

        return timestamp.strftime(
            "%d %b %Y %H:%M"
        )

    except Exception:

        return str(
            value
        )


def get_final_loss(
    training_summary,
):
    """
    Extract a useful final loss value from
    the stored training summary when available.
    """

    if not isinstance(
        training_summary,
        dict,
    ):

        return None


    metrics = (
        training_summary.get(
            "metrics"
        )
    )


    if isinstance(
        metrics,
        dict,
    ):

        for key in [
            "train_loss",
            "loss",
        ]:

            value = metrics.get(
                key
            )

            if value is not None:

                try:

                    return float(
                        value
                    )

                except Exception:

                    pass


    if isinstance(
        metrics,
        list,
    ):

        for item in reversed(
            metrics
        ):

            if not isinstance(
                item,
                dict,
            ):
                continue


            if (
                item.get(
                    "loss"
                )
                is not None
            ):

                try:

                    return float(
                        item[
                            "loss"
                        ]
                    )

                except Exception:

                    pass


    return None


# ============================================================
# DISTILLED MODELS PAGE
# ============================================================

def render_distilled_models_page():
    """
    Display successfully distilled models stored locally.
    """

    # ========================================================
    # HEADER
    # ========================================================

    st.title(
        "Distilled Models"
    )


    st.caption(
        "Browse successfully distilled model artifacts "
        "stored locally in the Model Lake."
    )


    # ========================================================
    # LOAD MODELS
    # ========================================================

    with st.spinner(
        "Loading distilled models..."
    ):

        try:

            jobs = (
                get_completed_distillation_jobs(
                    limit=200
                )
            )

        except Exception as e:

            st.error(
                f"Could not load distilled models: {e}"
            )

            return


    if not jobs:

        st.info(
            "No successfully distilled models are available yet."
        )

        return


    # ========================================================
    # SUMMARY
    # ========================================================

    total_models = len(
        jobs
    )


    unique_teachers = len(
        {
            job.get(
                "teacher_model"
            )
            for job in jobs
            if job.get(
                "teacher_model"
            )
        }
    )


    unique_students = len(
        {
            job.get(
                "student_model"
            )
            for job in jobs
            if job.get(
                "student_model"
            )
        }
    )


    summary_col1, summary_col2, summary_col3 = (
        st.columns(
            3
        )
    )


    summary_col1.metric(
        "Distilled Models",
        total_models,
    )


    summary_col2.metric(
        "Teacher Models",
        unique_teachers,
    )


    summary_col3.metric(
        "Student Bases",
        unique_students,
    )


    st.divider()


    # ========================================================
    # SEARCH + FILTER
    # ========================================================

    st.subheader(
        "Search & Filter"
    )


    search_col, student_col = (
        st.columns(
            [
                2,
                1,
            ]
        )
    )


    with search_col:

        search_query = (
            st.text_input(
                "Search Distilled Models",

                placeholder=(
                    "Teacher, student, job ID..."
                ),

                key=(
                    "distilled_models_search"
                ),
            )
        )


    student_options = sorted(
        {
            job.get(
                "student_model"
            )
            for job in jobs
            if job.get(
                "student_model"
            )
        }
    )


    with student_col:

        selected_student = (
            st.selectbox(
                "Student Model",

                options=[
                    "All"
                ]
                + student_options,

                key=(
                    "distilled_models_student_filter"
                ),
            )
        )


    # ========================================================
    # FILTER JOBS
    # ========================================================

    filtered_jobs = jobs


    if search_query:

        query = (
            search_query
            .strip()
            .lower()
        )


        filtered_jobs = [
            job
            for job in filtered_jobs
            if (
                query
                in str(
                    job.get(
                        "teacher_model",
                        ""
                    )
                ).lower()

                or query
                in str(
                    job.get(
                        "student_model",
                        ""
                    )
                ).lower()

                or query
                in str(
                    job.get(
                        "job_id",
                        ""
                    )
                ).lower()
            )
        ]


    if (
        selected_student
        != "All"
    ):

        filtered_jobs = [
            job
            for job in filtered_jobs
            if job.get(
                "student_model"
            )
            == selected_student
        ]


    if not filtered_jobs:

        st.info(
            "No distilled models match the current filters."
        )

        return


    # ========================================================
    # TABLE
    # ========================================================

    st.divider()


    st.subheader(
        "Model Lake Distilled Artifacts"
    )


    st.caption(
        "Newest successfully created models are shown first."
    )


    # ========================================================
    # TABLE HEADER
    # ========================================================

    header_columns = st.columns(
        [
            2.2,   # Distilled model
            2.4,   # Teacher
            1.8,   # Student
            0.8,   # Samples
            0.8,   # Epochs
            0.9,   # Loss
            1.4,   # Created
            1.3,   # Status
            1.3,   # Actions
        ]
    )


    headers = [
        "Model",
        "Teacher",
        "Student",
        "Samples",
        "Epochs",
        "Loss",
        "Created",
        "Status",
        "Actions",
    ]


    for column, header in zip(
        header_columns,
        headers,
    ):

        column.markdown(
            f"**{header}**"
        )


    st.divider()


    # ========================================================
    # TABLE ROWS
    # ========================================================

    for index, job in enumerate(
        filtered_jobs
    ):

        row_columns = st.columns(
            [
                2.2,
                2.4,
                1.8,
                0.8,
                0.8,
                0.9,
                1.4,
                1.3,
                1.3,
            ]
        )


        job_id = str(
            job.get(
                "job_id",
                "Unknown",
            )
        )


        teacher_model = str(
            job.get(
                "teacher_model",
                "Unknown",
            )
        )


        student_model = str(
            job.get(
                "student_model",
                "Unknown",
            )
        )


        artifact_path = str(
            job.get(
                "artifact_path",
                "",
            )
        )


        training_summary = (
            job.get(
                "training_summary"
            )
        )


        training_examples = (
            training_summary.get(
                "training_examples"
            )
            if isinstance(
                training_summary,
                dict,
            )
            else None
        )


        if training_examples is None:

            training_examples = (
                job.get(
                    "num_samples",
                    "N/A",
                )
            )


        epochs = (
            training_summary.get(
                "epochs"
            )
            if isinstance(
                training_summary,
                dict,
            )
            else None
        )


        if epochs is None:

            epochs = (
                job.get(
                    "epochs",
                    "N/A",
                )
            )


        final_loss = (
            get_final_loss(
                training_summary
            )
        )


        created_at = (
            job.get(
                "completed_at"
            )
            or job.get(
                "created_at"
            )
        )


        model_name = (
            format_model_name(
                student_model
            )
            + " distilled"
        )


        # ----------------------------------------------------
        # MODEL
        # ----------------------------------------------------

        row_columns[0].markdown(
            f"**{model_name}**"
        )


        row_columns[0].caption(
            job_id
        )


        # ----------------------------------------------------
        # TEACHER
        # ----------------------------------------------------

        row_columns[1].write(
            teacher_model
        )


        # ----------------------------------------------------
        # STUDENT
        # ----------------------------------------------------

        row_columns[2].write(
            format_model_name(
                student_model
            )
        )


        # ----------------------------------------------------
        # SAMPLES
        # ----------------------------------------------------

        row_columns[3].write(
            str(
                training_examples
            )
        )


        # ----------------------------------------------------
        # EPOCHS
        # ----------------------------------------------------

        row_columns[4].write(
            str(
                epochs
            )
        )


        # ----------------------------------------------------
        # LOSS
        # ----------------------------------------------------

        if final_loss is not None:

            row_columns[5].write(
                f"{final_loss:.4f}"
            )

        else:

            row_columns[5].write(
                "N/A"
            )


        # ----------------------------------------------------
        # CREATED
        # ----------------------------------------------------

        row_columns[6].write(
            format_date(
                created_at
            )
        )


        # ----------------------------------------------------
        # STATUS
        # ----------------------------------------------------

        artifact_exists = (
            bool(
                artifact_path
            )
            and Path(
                artifact_path
            ).exists()
        )


        if artifact_exists:

            row_columns[7].success(
                "Ready"
            )

        else:

            row_columns[7].warning(
                "Missing"
            )


        # ----------------------------------------------------
        # ACTIONS
        # ----------------------------------------------------

        if row_columns[8].button(
            "Deploy",
            key=(
                f"deploy_distilled_"
                f"{index}_"
                f"{job_id}"
            ),
            use_container_width=True,
            disabled=(
                not artifact_exists
            ),
        ):

            st.session_state[
                "selected_distilled_job_id"
            ] = job_id


            st.session_state[
                "selected_artifact_path"
            ] = artifact_path


            st.session_state[
                "selected_distilled_model"
            ] = model_name


            st.session_state[
                "dashboard_page"
            ] = "Deployment"


            st.rerun()


        st.markdown(
            (
                "<hr style='margin: 4px 0; "
                "opacity: 0.15;'>"
            ),
            unsafe_allow_html=True,
        )


    # ========================================================
    # FOOTER
    # ========================================================

    st.caption(
        f"Showing {len(filtered_jobs)} "
        f"of {len(jobs)} distilled models."
    )