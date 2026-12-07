"""
SQLite persistence layer for Model Lake evaluation results.

The evaluation system continuously compares deployed models against
a reference LLM. Each comparison produces both model-quality and
runtime information.

This module stores those results in the shared Model Lake SQLite
database.

Each evaluation record can contain:

- prompt information,
- reference model response and latency,
- deployed model response and latency,
- semantic similarity score,
- deployment identifiers,
- runtime telemetry,
- evaluation status,
- and failure information.

The stored history is later used by the dashboard to display model
performance and evaluation trends over time.
"""

import sqlite3
import uuid

from datetime import (
    datetime,
    timezone,
)

from utils import (
    PROJECT_ROOT,
)


# ============================================================
# DATABASE
# ============================================================
#
# Evaluation results share the central Model Lake SQLite database
# with other local lifecycle components.
# ============================================================

DATABASE_PATH = (
    PROJECT_ROOT
    / "data"
    / "model_lake.db"
)


# ============================================================
# TIME
# ============================================================

def utc_now_iso():
    """
    Return the current UTC timestamp in ISO 8601 format.

    UTC is used so evaluation records remain comparable regardless
    of the local timezone of the machine running the worker.
    """

    return (
        datetime.now(
            timezone.utc
        )
        .isoformat()
    )


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_connection():
    """
    Open and configure a SQLite connection.

    The database directory is created automatically when required.

    WAL mode is enabled because the evaluation worker may write
    results while the Streamlit dashboard is reading evaluation
    history at the same time.
    """

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=30,
    )


    # Return query results as dictionary-like rows.

    connection.row_factory = (
        sqlite3.Row
    )


    # Write-Ahead Logging improves concurrent read/write behavior
    # for the worker and dashboard processes.

    connection.execute(
        "PRAGMA journal_mode=WAL;"
    )


    return connection


# ============================================================
# INITIALIZE DATABASE
# ============================================================

def initialize_evaluation_database():
    """
    Create the evaluation results table and indexes if needed.

    The operation is idempotent and can therefore be called safely
    whenever evaluation functionality starts.
    """

    with get_connection() as connection:

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS evaluation_results (

                evaluation_id TEXT PRIMARY KEY,

                timestamp TEXT NOT NULL,

                prompt_id TEXT NOT NULL,

                prompt_category TEXT,

                prompt_text TEXT NOT NULL,

                reference_model TEXT NOT NULL,

                reference_response TEXT,

                reference_latency_seconds REAL,

                deployment_job_id TEXT NOT NULL,

                deployment_name TEXT,

                model_name TEXT,

                model_response TEXT,

                similarity_score REAL,

                model_latency_seconds REAL,

                telemetry_uptime_seconds REAL,

                telemetry_total_requests INTEGER,

                telemetry_total_errors INTEGER,

                telemetry_last_inference_duration_seconds REAL,

                telemetry_cpu_percent REAL,

                telemetry_memory_mb REAL,

                local_port INTEGER,

                status TEXT NOT NULL,

                error_message TEXT,

                telemetry_generation_cpu_percent REAL
            )
            """
        )


        # ----------------------------------------------------
        # Databases created before the generation CPU figure was
        # added do not have its column. Adding it keeps the
        # existing rows, which simply have no value in it.
        # ----------------------------------------------------

        existing_columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(evaluation_results)"
            )
        }

        if (
            "telemetry_generation_cpu_percent"
            not in existing_columns
        ):

            connection.execute(
                """
                ALTER TABLE evaluation_results
                ADD COLUMN telemetry_generation_cpu_percent REAL
                """
            )


        # ----------------------------------------------------
        # Supports efficient retrieval of evaluation history for
        # an individual deployed model.
        # ----------------------------------------------------

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_evaluation_deployment_time

            ON evaluation_results (
                deployment_job_id,
                timestamp
            )
            """
        )


        # ----------------------------------------------------
        # Supports queries grouped or filtered by evaluation
        # prompt.
        # ----------------------------------------------------

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_evaluation_prompt

            ON evaluation_results (
                prompt_id
            )
            """
        )


        connection.commit()


# ============================================================
# TELEMETRY FIELDS
# ============================================================

def first_present(
    values,
    *keys,
):
    """
    Return the value of the first key that is present in `values`.

    Used to read telemetry fields that were renamed, so that model
    servers deployed before and after the renaming are both read.
    """

    for key in keys:

        if key in values:

            return values[key]

    return None


# ============================================================
# EVALUATION ID
# ============================================================

def make_evaluation_id():
    """
    Generate a unique identifier for one evaluation record.

    The identifier combines a human-readable UTC timestamp with a
    shortened UUID suffix to reduce the chance of collisions.
    """

    timestamp = (
        datetime.now(
            timezone.utc
        )
        .strftime(
            "%Y%m%d_%H%M%S"
        )
    )


    suffix = (
        uuid.uuid4()
        .hex[:8]
    )


    return (
        f"eval_{timestamp}_{suffix}"
    )


# ============================================================
# SAVE RESULT
# ============================================================

def save_evaluation_result(
    *,
    prompt_id,
    prompt_category,
    prompt_text,
    reference_model,
    reference_response,
    reference_latency_seconds,
    deployment_job_id,
    deployment_name,
    model_name,
    model_response,
    similarity_score,
    model_latency_seconds,
    telemetry=None,
    local_port=None,
    status="completed",
    error_message=None,
):
    """
    Persist one reference-vs-deployed-model evaluation.

    Parameters
    ----------
    prompt_id, prompt_category, prompt_text:
        Information identifying the evaluation prompt.

    reference_model:
        Name of the LLM used as the comparison reference.

    reference_response:
        Text produced by the reference model.

    reference_latency_seconds:
        Reference-model inference duration.

    deployment_job_id, deployment_name:
        Identifiers linking the result to a deployed Model Lake
        instance.

    model_name:
        Human-readable identifier for the deployed model artifact.

    model_response:
        Response produced by the deployed model.

    similarity_score:
        Semantic similarity between the reference and deployed-model
        responses.

    model_latency_seconds:
        Inference latency of the deployed model.

    telemetry:
        Optional telemetry returned by the deployment runtime,
        including CPU, memory, request counts, errors, and uptime.

    local_port:
        Local port used to access the deployed model through the
        Kubernetes port-forward.

    status:
        Evaluation result state, normally `completed` or `failed`.

    error_message:
        Error information when evaluation fails.

    Returns
    -------
    str
        Unique evaluation record identifier.
    """

    initialize_evaluation_database()


    telemetry = (
        telemetry
        or {}
    )


    evaluation_id = (
        make_evaluation_id()
    )


    with get_connection() as connection:

        connection.execute(
            """
            INSERT INTO evaluation_results (

                evaluation_id,
                timestamp,

                prompt_id,
                prompt_category,
                prompt_text,

                reference_model,
                reference_response,
                reference_latency_seconds,

                deployment_job_id,
                deployment_name,
                model_name,
                model_response,

                similarity_score,
                model_latency_seconds,

                telemetry_uptime_seconds,
                telemetry_total_requests,
                telemetry_total_errors,
                telemetry_last_inference_duration_seconds,
                telemetry_cpu_percent,
                telemetry_memory_mb,
                telemetry_generation_cpu_percent,

                local_port,

                status,
                error_message
            )

            VALUES (
                ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?,
                ?, ?, ?, ?, ?, ?, ?,
                ?,
                ?, ?
            )
            """,

            (
                evaluation_id,
                utc_now_iso(),

                prompt_id,
                prompt_category,
                prompt_text,

                reference_model,
                reference_response,
                reference_latency_seconds,

                deployment_job_id,
                deployment_name,
                model_name,
                model_response,

                similarity_score,
                model_latency_seconds,

                telemetry.get(
                    "uptime_seconds"
                ),

                telemetry.get(
                    "total_requests"
                ),

                telemetry.get(
                    "total_errors"
                ),

                telemetry.get(
                    "last_inference_duration_seconds"
                ),

                # Process CPU and memory. The model server reports
                # them as `process_cpu_percent` and
                # `process_memory_rss_mib`; servers deployed before
                # the renaming still use the `container_*` names.
                # The database columns keep their original names so
                # that earlier rows and analyses remain valid.

                first_present(
                    telemetry,
                    "process_cpu_percent",
                    "container_cpu_percent",
                ),

                first_present(
                    telemetry,
                    "process_memory_rss_mib",
                    "container_memory_rss_mb",
                ),

                telemetry.get(
                    "last_generation_cpu_percent"
                ),

                local_port,

                status,
                error_message,
            ),
        )


        connection.commit()


    return evaluation_id


# ============================================================
# GET RESULTS
# ============================================================

def get_evaluation_results(
    deployment_job_id=None,
    limit=1000,
):
    """
    Return evaluation history ordered from newest to oldest.

    Parameters
    ----------
    deployment_job_id:
        Optional deployment identifier. When supplied, only results
        associated with that deployed model are returned.

    limit:
        Maximum number of records to retrieve.

    Returns
    -------
    list[dict]
        Evaluation records represented as standard dictionaries.
    """

    initialize_evaluation_database()


    with get_connection() as connection:

        if deployment_job_id:

            rows = connection.execute(
                """
                SELECT *
                FROM evaluation_results

                WHERE deployment_job_id = ?

                ORDER BY timestamp DESC

                LIMIT ?
                """,

                (
                    deployment_job_id,
                    limit,
                ),

            ).fetchall()


        else:

            rows = connection.execute(
                """
                SELECT *
                FROM evaluation_results

                ORDER BY timestamp DESC

                LIMIT ?
                """,

                (
                    limit,
                ),

            ).fetchall()


    return [
        dict(
            row
        )
        for row in rows
    ]


# ============================================================
# LATEST RESULT
# ============================================================

def get_latest_evaluation_for_model(
    deployment_job_id,
):
    """
    Return the most recent evaluation for one deployment.

    This helper is useful for dashboard summaries where only the
    latest known evaluation state is required.

    Parameters
    ----------
    deployment_job_id:
        Identifier of the deployment job.

    Returns
    -------
    dict | None
        Most recent evaluation record, or None when no evaluation
        has yet been stored.
    """

    initialize_evaluation_database()


    with get_connection() as connection:

        row = connection.execute(
            """
            SELECT *
            FROM evaluation_results

            WHERE deployment_job_id = ?

            ORDER BY timestamp DESC

            LIMIT 1
            """,

            (
                deployment_job_id,
            ),

        ).fetchone()


    if row is None:

        return None


    return dict(
        row
    )