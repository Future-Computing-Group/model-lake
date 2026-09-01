import json
import os
import subprocess
import sys

from datetime import (
    datetime,
    timezone,
)

from pathlib import (
    Path,
)

import streamlit as st


from harvester.huggingface_harvester import (
    HARVEST_CATEGORIES,
    HARVEST_SORT_OPTIONS,
)

from utils import (
    PROJECT_ROOT,
)


# ============================================================
# SETTINGS
# ============================================================

REFRESH_INTERVAL = "2s"


HARVEST_LOG_DIR = (
    PROJECT_ROOT
    / "logs"
    / "harvester"
)


HARVEST_JOB_DIR = (
    PROJECT_ROOT
    / "data"
    / "harvester_jobs"
)


HARVEST_LOG_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


HARVEST_JOB_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# TIME
# ============================================================

def utc_now_iso():

    return (
        datetime.now(
            timezone.utc
        )
        .isoformat()
    )


# ============================================================
# JOB ID
# ============================================================

def create_job_id():

    return (
        datetime.now(
            timezone.utc
        )
        .strftime(
            "harvest_%Y%m%d_%H%M%S"
        )
    )


# ============================================================
# PATHS
# ============================================================

def get_job_paths(
    job_id,
):

    return {

        "config":
            (
                HARVEST_JOB_DIR
                / f"{job_id}_config.json"
            ),

        "status":
            (
                HARVEST_JOB_DIR
                / f"{job_id}_status.json"
            ),

        "log":
            (
                HARVEST_LOG_DIR
                / f"{job_id}.log"
            ),
    }


# ============================================================
# JSON
# ============================================================

def write_json(
    path,
    data,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    with open(
        path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
        )


def read_json(
    path,
):

    if not path.exists():

        return None


    try:

        with open(
            path,
            "r",
            encoding="utf-8",
        ) as file:

            return (
                json.load(
                    file
                )
            )

    except Exception:

        return None


# ============================================================
# LOG
# ============================================================

def read_log(
    path,
    max_chars=30000,
):

    if not path.exists():

        return ""


    try:

        text = (
            path.read_text(
                encoding="utf-8",
                errors="replace",
            )
        )


        if len(
            text
        ) > max_chars:

            text = (
                text[
                    -max_chars:
                ]
            )


        return text


    except Exception:

        return ""


# ============================================================
# PROCESS ALIVE
# ============================================================

def is_process_alive(
    pid,
):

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
        TypeError,
        ValueError,
    ):

        return False


# ============================================================
# START HARVEST
# ============================================================

def start_harvest_job(
    categories,
    models_per_category,
    sort_by,
    skip_existing,
):

    job_id = (
        create_job_id()
    )


    paths = (
        get_job_paths(
            job_id
        )
    )


    configuration = {

        "job_id":
            job_id,

        "created_at":
            utc_now_iso(),

        "categories":
            categories,

        "models_per_category":
            int(
                models_per_category
            ),

        "sort_by":
            sort_by,

        "skip_existing":
            bool(
                skip_existing
            ),

        "status_path":
            str(
                paths[
                    "status"
                ]
            ),

        "log_path":
            str(
                paths[
                    "log"
                ]
            ),
    }


    write_json(
        paths[
            "config"
        ],
        configuration,
    )


    # ========================================================
    # LOG FILE
    # ========================================================

    log_handle = open(
        paths[
            "log"
        ],
        "a",
        encoding="utf-8",
        buffering=1,
    )


    # ========================================================
    # SPAWN WORKER
    # ========================================================

    process = subprocess.Popen(

        [
            sys.executable,
            "-m",
            "harvester.worker",

            str(
                paths[
                    "config"
                ]
            ),
        ],

        cwd=str(
            PROJECT_ROOT
        ),

        stdout=log_handle,

        stderr=subprocess.STDOUT,

        start_new_session=True,
    )


    # The child process inherits the file descriptor, so the
    # Streamlit process can close its own handle.

    log_handle.close()


    configuration[
        "pid"
    ] = process.pid


    write_json(
        paths[
            "config"
        ],
        configuration,
    )


    st.session_state[
        "harvester_job_id"
    ] = job_id


    st.session_state[
        "harvester_pid"
    ] = process.pid


    return job_id


# ============================================================
# CONFIGURATION PANEL
# ============================================================

def render_harvester_configuration():

    st.subheader(
        "Harvest Configuration"
    )


    st.caption(
        "Select which Hugging Face model categories "
        "should be discovered and added to the Model Lake."
    )


    # ========================================================
    # CATEGORY SELECTOR
    # ========================================================

    category_labels = list(
        HARVEST_CATEGORIES.keys()
    )


    default_labels = [

        "Text Generation",
    ]


    selected_labels = (
        st.multiselect(

            "Model Categories",

            options=(
                category_labels
            ),

            default=(
                default_labels
            ),

            help=(
                "Each category is queried independently "
                "from Hugging Face."
            ),
        )
    )


    selected_categories = [

        HARVEST_CATEGORIES[
            label
        ]

        for label
        in selected_labels
    ]


    # ========================================================
    # SETTINGS
    # ========================================================

    setting_col1, setting_col2 = (
        st.columns(2)
    )


    with setting_col1:

        models_per_category = (
            st.number_input(

                "Models per Category",

                min_value=1,

                max_value=100,

                value=10,

                step=1,

                help=(
                    "Maximum number of Hugging Face "
                    "models requested from each "
                    "selected category."
                ),
            )
        )


    with setting_col2:

        sort_label = (
            st.selectbox(

                "Sort Models By",

                options=list(
                    HARVEST_SORT_OPTIONS.keys()
                ),

                index=0,
            )
        )


    sort_by = (
        HARVEST_SORT_OPTIONS[
            sort_label
        ]
    )


    # ========================================================
    # SKIP EXISTING
    # ========================================================

    skip_existing = (
        st.checkbox(

            "Skip models already indexed in Model Lake",

            value=True,

            help=(
                "Existing Hugging Face model IDs found "
                "in MLflow will not be processed again."
            ),
        )
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    requested_total = (

        len(
            selected_categories
        )

        * int(
            models_per_category
        )
    )


    st.info(
        (
            f"This harvest can inspect up to "
            f"**{requested_total} models** across "
            f"**{len(selected_categories)} categories**."
        )
    )


    return {

        "categories":
            selected_categories,

        "models_per_category":
            int(
                models_per_category
            ),

        "sort_by":
            sort_by,

        "skip_existing":
            skip_existing,
    }


# ============================================================
# ACTIVE JOB
# ============================================================

def get_active_job():

    job_id = (
        st.session_state.get(
            "harvester_job_id"
        )
    )


    if not job_id:

        return None


    paths = (
        get_job_paths(
            job_id
        )
    )


    config = (
        read_json(
            paths[
                "config"
            ]
        )
        or {}
    )


    status = (
        read_json(
            paths[
                "status"
            ]
        )
        or {}
    )


    return {

        "job_id":
            job_id,

        "paths":
            paths,

        "config":
            config,

        "status":
            status,
    }


# ============================================================
# JOB STATUS
# ============================================================

def render_job_status(
    job,
):

    status = (
        job.get(
            "status"
        )
        or {}
    )


    config = (
        job.get(
            "config"
        )
        or {}
    )


    paths = (
        job[
            "paths"
        ]
    )


    pid = (
        config.get(
            "pid"
        )
    )


    job_status = (
        status.get(
            "status"
        )
        or (
            "running"

            if is_process_alive(
                pid
            )

            else "starting"
        )
    )


    st.divider()


    st.subheader(
        "Harvest Status"
    )


    # ========================================================
    # STATUS METRICS
    # ========================================================

    col1, col2, col3, col4 = (
        st.columns(4)
    )


    col1.metric(
        "Status",
        job_status.title(),
    )


    col2.metric(
        "Harvested",
        status.get(
            "harvested",
            0,
        ),
    )


    col3.metric(
        "Skipped",
        status.get(
            "skipped",
            0,
        ),
    )


    col4.metric(
        "Failed",
        status.get(
            "failed",
            0,
        ),
    )


    # ========================================================
    # PROGRESS
    # ========================================================

    processed = int(
        status.get(
            "processed",
            0,
        )
        or 0
    )


    total = int(
        status.get(
            "total",
            0,
        )
        or 0
    )


    if total > 0:

        progress_value = min(
            1.0,

            processed
            / total,
        )


        st.progress(
            progress_value,

            text=(
                f"Processed "
                f"{processed} / {total}"
            ),
        )


    # ========================================================
    # CURRENT ACTIVITY
    # ========================================================

    category = (
        status.get(
            "category"
        )
    )


    current_model = (
        status.get(
            "current_model"
        )
    )


    activity_col1, activity_col2 = (
        st.columns(2)
    )


    activity_col1.markdown(
        "**Current Category**"
    )

    activity_col1.code(
        category
        or "N/A",
        language=None,
    )


    activity_col2.markdown(
        "**Current Model**"
    )

    activity_col2.code(
        current_model
        or "N/A",
        language=None,
    )


    # ========================================================
    # ERROR
    # ========================================================

    if (
        job_status
        == "failed"
    ):

        st.error(
            status.get(
                "error_message"
            )
            or "Harvester worker failed."
        )


    # ========================================================
    # COMPLETED
    # ========================================================

    if (
        job_status
        == "completed"
    ):

        st.success(
            "Harvest completed. Newly harvested models "
            "are now available through the Model Lake "
            "catalog."
        )


    # ========================================================
    # LIVE CONSOLE
    # ========================================================

    st.markdown(
        "#### Harvester Console"
    )


    log_text = (
        read_log(
            paths[
                "log"
            ]
        )
    )


    st.code(
        (
            log_text
            if log_text
            else "Waiting for harvester output..."
        ),

        language="text",
    )


# ============================================================
# LIVE JOB PANEL
# ============================================================

@st.fragment(
    run_every=REFRESH_INTERVAL
)
def render_live_job_panel():

    job = (
        get_active_job()
    )


    if not job:

        return


    render_job_status(
        job
    )


# ============================================================
# PAGE
# ============================================================

def render_harvester_page():

    st.title(
        "Model Harvester"
    )


    st.caption(
        "Discover Hugging Face models and ingest their "
        "metadata and lineage into the Model Lake."
    )


    st.info(
        "Full model metadata and lineage are stored in "
        "Allas, while searchable model information is "
        "indexed in MLflow."
    )


    st.divider()


    # ========================================================
    # CHECK CURRENT JOB
    # ========================================================

    existing_job = (
        get_active_job()
    )


    existing_status = (

        (
            existing_job
            .get(
                "status",
                {}
            )
            .get(
                "status"
            )
        )

        if existing_job

        else None
    )


    existing_pid = (

        (
            existing_job
            .get(
                "config",
                {}
            )
            .get(
                "pid"
            )
        )

        if existing_job

        else None
    )


    job_is_running = (

        existing_status
        == "running"

        or is_process_alive(
            existing_pid
        )
    )


    # ========================================================
    # CONFIGURATION
    # ========================================================

    settings = (
        render_harvester_configuration()
    )


    st.write("")


    # ========================================================
    # START BUTTON
    # ========================================================

    if not settings[
        "categories"
    ]:

        st.warning(
            "Select at least one model category."
        )


    start_disabled = (

        job_is_running

        or not settings[
            "categories"
        ]
    )


    if st.button(

        (
            "Harvesting in Progress..."

            if job_is_running

            else "Start Harvesting"
        ),

        type="primary",

        use_container_width=True,

        disabled=start_disabled,
    ):

        job_id = (
            start_harvest_job(

                categories=(
                    settings[
                        "categories"
                    ]
                ),

                models_per_category=(
                    settings[
                        "models_per_category"
                    ]
                ),

                sort_by=(
                    settings[
                        "sort_by"
                    ]
                ),

                skip_existing=(
                    settings[
                        "skip_existing"
                    ]
                ),
            )
        )


        st.success(
            f"Harvester started: "
            f"{job_id}"
        )


        st.rerun()


    # ========================================================
    # RUNNING NOTICE
    # ========================================================

    if job_is_running:

        st.caption(
            "The harvester runs as an independent "
            "background worker. You can navigate to "
            "another dashboard page while it continues."
        )


    # ========================================================
    # LIVE STATUS
    # ========================================================

    render_live_job_panel()