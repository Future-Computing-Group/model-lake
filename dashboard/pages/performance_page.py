import pandas as pd
import streamlit as st

from deployment.runtime import (
    get_deployed_models_runtime,
)

from evaluation.database import (
    get_evaluation_results,
)


# ============================================================
# SETTINGS
# ============================================================

MAX_HISTORY_ROWS = 5000


# ============================================================
# MODEL NAME
# ============================================================

def get_model_name(
    model,
):

    artifact_path = (
        model.get(
            "artifact_path"
        )
        or ""
    )

    if artifact_path:

        return (
            artifact_path
            .rstrip("/")
            .split("/")[-1]
        )

    return (
        model.get(
            "deployment_name"
        )
        or "Unknown Model"
    )


# ============================================================
# DATE PARSING
# ============================================================

def prepare_evaluation_dataframe(
    records,
):

    if not records:

        return pd.DataFrame()

    df = pd.DataFrame(
        records
    )

    if "timestamp" in df.columns:

        df[
            "timestamp"
        ] = pd.to_datetime(

            df[
                "timestamp"
            ],

            utc=True,

            errors="coerce",
        )

        df = (
            df
            .dropna(
                subset=[
                    "timestamp"
                ]
            )
            .sort_values(
                "timestamp"
            )
            .reset_index(
                drop=True
            )
        )

    return df


# ============================================================
# LATEST VALUE
# ============================================================

def latest_value(
    df,
    column,
):

    if (
        df.empty
        or column not in df.columns
    ):

        return None

    values = pd.to_numeric(

        df[
            column
        ],

        errors="coerce",
    ).dropna()

    if values.empty:

        return None

    return values.iloc[-1]


# ============================================================
# MEAN VALUE
# ============================================================

def mean_value(
    df,
    column,
):

    if (
        df.empty
        or column not in df.columns
    ):

        return None

    values = pd.to_numeric(

        df[
            column
        ],

        errors="coerce",
    ).dropna()

    if values.empty:

        return None

    return float(
        values.mean()
    )


# ============================================================
# FORMATTERS
# ============================================================

def format_score(
    value,
):

    if value is None:

        return "N/A"

    try:

        return (
            f"{float(value):.3f}"
        )

    except Exception:

        return "N/A"


def format_latency(
    value,
):

    if value is None:

        return "N/A"

    try:

        return (
            f"{float(value):.3f} s"
        )

    except Exception:

        return "N/A"


# ============================================================
# MODEL SELECTOR
# ============================================================

def choose_model(
    models,
):

    if not models:

        return None

    model_by_job = {

        model.get(
            "job_id"
        ):
            model

        for model in models

        if model.get(
            "job_id"
        )
    }

    if not model_by_job:

        return None

    job_ids = list(
        model_by_job.keys()
    )


    # ========================================================
    # INITIAL SELECTION
    # ========================================================

    requested_job_id = (
        st.session_state.get(
            "selected_performance_deployment_job_id"
        )
    )

    if (
        "performance_model_selector"
        not in st.session_state
    ):

        if requested_job_id in model_by_job:

            st.session_state[
                "performance_model_selector"
            ] = requested_job_id

        else:

            st.session_state[
                "performance_model_selector"
            ] = job_ids[0]


    # ========================================================
    # HANDLE REMOVED MODEL
    # ========================================================

    if (
        st.session_state[
            "performance_model_selector"
        ]
        not in model_by_job
    ):

        st.session_state[
            "performance_model_selector"
        ] = job_ids[0]


    # ========================================================
    # SELECTBOX
    # ========================================================

    selected_job_id = (
        st.selectbox(

            "Model",

            options=job_ids,

            key="performance_model_selector",

            format_func=lambda job_id:
                (
                    get_model_name(
                        model_by_job[
                            job_id
                        ]
                    )
                    + "  ·  "
                    + (
                        model_by_job[
                            job_id
                        ].get(
                            "runtime_status"
                        )
                        or "Unknown"
                    )
                ),
        )
    )


    st.session_state[
        "selected_performance_deployment_job_id"
    ] = selected_job_id


    return model_by_job[
        selected_job_id
    ]


# ============================================================
# SUMMARY METRICS
# ============================================================

def render_summary(
    df,
):

    completed = (
        df.copy()
    )

    if "status" in completed.columns:

        completed = (
            completed[
                completed[
                    "status"
                ]
                == "completed"
            ]
        )


    latest_similarity = (
        latest_value(
            completed,
            "similarity_score",
        )
    )


    average_similarity = (
        mean_value(
            completed,
            "similarity_score",
        )
    )


    average_latency = (
        mean_value(
            completed,
            "model_latency_seconds",
        )
    )


    evaluation_count = (
        len(
            completed
        )
    )


    col1, col2, col3, col4 = (
        st.columns(4)
    )


    col1.metric(

        "Latest Similarity",

        format_score(
            latest_similarity
        ),
    )


    col2.metric(

        "Average Similarity",

        format_score(
            average_similarity
        ),
    )


    col3.metric(

        "Average Latency",

        format_latency(
            average_latency
        ),
    )


    col4.metric(

        "Evaluations",

        evaluation_count,
    )


# ============================================================
# PERFORMANCE CHARTS
# ============================================================

def render_performance_charts(
    df,
):

    completed = (
        df.copy()
    )

    if "status" in completed.columns:

        completed = (
            completed[
                completed[
                    "status"
                ]
                == "completed"
            ]
        )

    if completed.empty:

        st.info(
            "No successful evaluation records "
            "are available for this model yet."
        )

        return


    st.subheader(
        "Model Performance"
    )


    st.caption(
        "Quality is measured as semantic similarity "
        "between the deployed model response and the "
        "reference CSC LLM response."
    )


    # ========================================================
    # SEMANTIC SIMILARITY
    # ========================================================

    similarity_df = (
        completed[
            [
                "timestamp",
                "similarity_score",
            ]
        ]
        .copy()
    )


    similarity_df[
        "similarity_score"
    ] = pd.to_numeric(

        similarity_df[
            "similarity_score"
        ],

        errors="coerce",
    )


    similarity_df = (
        similarity_df
        .dropna()
        .set_index(
            "timestamp"
        )
    )


    if not similarity_df.empty:

        st.markdown(
            "#### Semantic Similarity"
        )


        st.line_chart(

            similarity_df,

            y="similarity_score",

            use_container_width=True,
        )


    # ========================================================
    # LATENCY
    # ========================================================

    latency_df = (
        completed[
            [
                "timestamp",
                "model_latency_seconds",
            ]
        ]
        .copy()
    )


    latency_df[
        "model_latency_seconds"
    ] = pd.to_numeric(

        latency_df[
            "model_latency_seconds"
        ],

        errors="coerce",
    )


    latency_df = (
        latency_df
        .dropna()
        .set_index(
            "timestamp"
        )
    )


    if not latency_df.empty:

        st.markdown(
            "#### Inference Latency"
        )


        st.line_chart(

            latency_df,

            y="model_latency_seconds",

            use_container_width=True,
        )


# ============================================================
# TELEMETRY CHARTS
# ============================================================

def render_telemetry_charts(
    df,
):

    completed = (
        df.copy()
    )


    if "status" in completed.columns:

        completed = (
            completed[
                completed[
                    "status"
                ]
                == "completed"
            ]
        )


    if completed.empty:

        return


    st.subheader(
        "Runtime Telemetry"
    )


    st.caption(
        "Telemetry snapshots are captured after each "
        "evaluation request."
    )


    # ========================================================
    # MEMORY
    # ========================================================

    memory_df = (
        completed[
            [
                "timestamp",
                "telemetry_memory_mb",
            ]
        ]
        .copy()
    )


    memory_df[
        "telemetry_memory_mb"
    ] = pd.to_numeric(

        memory_df[
            "telemetry_memory_mb"
        ],

        errors="coerce",
    )


    memory_df = (
        memory_df
        .dropna()
        .set_index(
            "timestamp"
        )
    )


    if not memory_df.empty:

        st.markdown(
            "#### Memory Usage"
        )


        st.line_chart(

            memory_df,

            y="telemetry_memory_mb",

            use_container_width=True,
        )


    # ========================================================
    # CPU
    # ========================================================

    cpu_df = (
        completed[
            [
                "timestamp",
                "telemetry_cpu_percent",
            ]
        ]
        .copy()
    )


    cpu_df[
        "telemetry_cpu_percent"
    ] = pd.to_numeric(

        cpu_df[
            "telemetry_cpu_percent"
        ],

        errors="coerce",
    )


    cpu_df = (
        cpu_df
        .dropna()
        .set_index(
            "timestamp"
        )
    )


    if not cpu_df.empty:

        st.markdown(
            "#### CPU Usage"
        )


        st.line_chart(

            cpu_df,

            y="telemetry_cpu_percent",

            use_container_width=True,
        )


# ============================================================
# HISTORY
# ============================================================

def render_history_table(
    df,
):

    st.subheader(
        "Evaluation History"
    )


    if df.empty:

        st.info(
            "No evaluation history is available."
        )

        return


    columns = [

        "timestamp",
        "prompt_id",
        "prompt_text",
        "similarity_score",
        "model_latency_seconds",
        "telemetry_memory_mb",
        "telemetry_cpu_percent",
        "status",
    ]


    available_columns = [

        column

        for column in columns

        if column in df.columns
    ]


    display_df = (
        df[
            available_columns
        ]
        .copy()
        .sort_values(
            "timestamp",
            ascending=False,
        )
    )


    rename_map = {

        "timestamp":
            "Time",

        "prompt_id":
            "Prompt",

        "prompt_text":
            "Question",

        "similarity_score":
            "Similarity",

        "model_latency_seconds":
            "Latency (s)",

        "telemetry_memory_mb":
            "Memory (MB)",

        "telemetry_cpu_percent":
            "CPU (%)",

        "status":
            "Status",
    }


    display_df = (
        display_df.rename(
            columns=rename_map
        )
    )


    st.dataframe(

        display_df,

        use_container_width=True,

        hide_index=True,
    )


# ============================================================
# PAGE CONTENT
# ============================================================

def render_performance_content():

    # ========================================================
    # GET DEPLOYED MODELS
    # ========================================================

    try:

        models = (
            get_deployed_models_runtime(
                limit=100
            )
        )

    except Exception as exc:

        st.error(
            "Could not load deployed models."
        )

        st.exception(
            exc
        )

        return


    if not models:

        st.info(
            "No deployed models are available."
        )

        return


    # ========================================================
    # MODEL SELECTOR
    # ========================================================

    selected_model = (
        choose_model(
            models
        )
    )


    if not selected_model:

        return


    job_id = (
        selected_model.get(
            "job_id"
        )
    )


    model_name = (
        get_model_name(
            selected_model
        )
    )


    # ========================================================
    # MODEL HEADER
    # ========================================================

    st.markdown(
        f"### {model_name}"
    )


    header1, header2, header3 = (
        st.columns(3)
    )


    header1.metric(

        "Runtime Status",

        selected_model.get(
            "runtime_status",
            "Unknown"
        ),
    )


    header2.metric(

        "Local Port",

        selected_model.get(
            "local_port"
        )
        or "N/A",
    )


    header3.metric(

        "Restarts",

        selected_model.get(
            "restart_count",
            0
        ),
    )


    # ========================================================
    # LOAD EVALUATION HISTORY
    # ========================================================

    records = (
        get_evaluation_results(

            deployment_job_id=(
                job_id
            ),

            limit=(
                MAX_HISTORY_ROWS
            ),
        )
    )


    df = (
        prepare_evaluation_dataframe(
            records
        )
    )


    if df.empty:

        st.info(
            "This model has not been evaluated yet. "
            "Start the evaluation worker and wait for "
            "the first evaluation cycle."
        )

        return


    # ========================================================
    # SUMMARY
    # ========================================================

    st.divider()


    render_summary(
        df
    )


    # ========================================================
    # PERFORMANCE
    # ========================================================

    st.divider()


    render_performance_charts(
        df
    )


    # ========================================================
    # TELEMETRY
    # ========================================================

    st.divider()


    render_telemetry_charts(
        df
    )


    # ========================================================
    # HISTORY
    # ========================================================

    st.divider()


    render_history_table(
        df
    )


# ============================================================
# PAGE
# ============================================================

def render_performance_page():

    # ========================================================
    # BACK BUTTON
    # ========================================================

    back_col, refresh_col, _ = (
        st.columns(
            [
                1.4,
                1,
                4,
            ]
        )
    )


    with back_col:

        if st.button(
            "← Deployed Models",
            use_container_width=True,
        ):

            st.session_state[
                "dashboard_page"
            ] = "DeployedModels"

            st.rerun()


    with refresh_col:

        if st.button(
            "Refresh",
            use_container_width=True,
        ):

            st.rerun()


    # ========================================================
    # HEADER
    # ========================================================

    st.title(
        "Model Performance"
    )


    st.caption(
        "Historical quality and runtime performance "
        "for deployed Model Lake models."
    )


    st.info(
        "Evaluation history is collected by the background "
        "evaluation worker and stored in the Model Lake "
        "database."
    )


    st.divider()


    # ========================================================
    # CONTENT
    # ========================================================

    render_performance_content()