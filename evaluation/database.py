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
    Return current UTC time in ISO format.
    """

    return (
        datetime.now(
            timezone.utc
        )
        .isoformat()
    )


# ============================================================
# CONNECTION
# ============================================================

def get_connection():
    """
    Open SQLite connection.
    """

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=30,
    )


    connection.row_factory = (
        sqlite3.Row
    )


    connection.execute(
        "PRAGMA journal_mode=WAL;"
    )


    return connection


# ============================================================
# INITIALIZE DATABASE
# ============================================================

def initialize_evaluation_database():
    """
    Create the evaluation results table.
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

                error_message TEXT
            )
            """
        )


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
# EVALUATION ID
# ============================================================

def make_evaluation_id():
    """
    Generate unique evaluation record ID.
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
    Save one comparison between the reference LLM
    and one deployed Model Lake model.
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

                local_port,

                status,

                error_message
            )

            VALUES (

                ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?,
                ?, ?, ?, ?, ?, ?,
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

                telemetry.get(
                    "container_cpu_percent"
                ),

                telemetry.get(
                    "container_memory_rss_mb"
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
    Return evaluation history newest first.

    Optionally restrict to one deployment.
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
    Return the newest evaluation for one deployed model.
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