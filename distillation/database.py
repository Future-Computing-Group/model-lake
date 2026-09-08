"""
SQLite persistence layer for Model Lake distillation jobs.

Distillation can take significantly longer than a normal Streamlit
interaction, so each job is represented as a persistent database
record.

The database allows independent components to share the same job
state:

    Streamlit dashboard
            │
            ├── creates job
            │
            ▼
    SQLite distillation_jobs
            ▲
            │
            ├── background worker updates status/progress
            │
            └── dashboard reads current state

Each job stores:

- teacher and student models,
- training hyperparameters,
- lifecycle state and progress,
- generated synthetic-dataset location,
- distilled artifact location,
- worker log location,
- training metrics/summary,
- timestamps,
- and error information.

The same SQLite database is shared with other local Model Lake
components.
"""

import json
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
# PATHS
# ============================================================

DATA_DIR = (
    PROJECT_ROOT
    / "data"
)

DATA_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


DATABASE_PATH = (
    DATA_DIR
    / "model_lake.db"
)


# ============================================================
# TIME HELPER
# ============================================================

def utc_now_iso():
    """
    Return the current UTC timestamp as an ISO-8601 string.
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
    Create and configure a SQLite connection.

    WAL mode is enabled because the Streamlit dashboard may read job
    status while a background distillation worker is updating the
    same database.

    Foreign-key enforcement is also enabled for consistency with the
    wider Model Lake database configuration.
    """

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


    connection.execute(
        "PRAGMA foreign_keys=ON;"
    )


    return connection


# ============================================================
# INITIALIZE DATABASE
# ============================================================

def initialize_database():
    """
    Create the distillation job table when it does not yet exist.

    The table contains both the immutable job configuration and the
    mutable lifecycle information updated while the job executes.
    """

    with get_connection() as connection:

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS distillation_jobs (

                job_id TEXT PRIMARY KEY,

                teacher_model TEXT NOT NULL,

                student_model TEXT NOT NULL,

                num_samples INTEGER NOT NULL,

                epochs INTEGER NOT NULL,

                learning_rate REAL NOT NULL,

                max_train_length INTEGER NOT NULL,

                max_prompt_tokens INTEGER NOT NULL,

                per_device_train_batch_size INTEGER NOT NULL,

                gradient_accumulation_steps INTEGER NOT NULL,

                max_new_tokens INTEGER NOT NULL,

                temperature REAL NOT NULL,

                top_p REAL NOT NULL,

                seed INTEGER NOT NULL,

                status TEXT NOT NULL,

                progress INTEGER NOT NULL DEFAULT 0,

                current_stage TEXT,

                artifact_path TEXT,

                synthetic_dataset_path TEXT,

                log_path TEXT,

                training_summary TEXT,

                error_message TEXT,

                created_at TEXT NOT NULL,

                started_at TEXT,

                completed_at TEXT
            )
            """
        )


# ============================================================
# JOB ID
# ============================================================

def make_job_id():
    """
    Generate a readable unique identifier for a distillation job.

    The identifier combines a UTC timestamp with a short random UUID
    suffix, making jobs both easy to recognize and unlikely to
    collide.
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
        .hex[:6]
    )


    return (
        f"distill_{timestamp}_{suffix}"
    )


# ============================================================
# CREATE JOB
# ============================================================

def create_distillation_job(
    config,
    log_path=None,
):
    """
    Insert a new queued distillation job into the database.

    Parameters
    ----------
    config:
        DistillationConfig containing the complete requested training
        configuration.

    log_path:
        Optional path where the background worker's console output
        will be stored.

    Returns
    -------
    str
        Model Lake distillation job identifier.

    Notes
    -----
    A newly created job begins with:

        status = "queued"
        progress = 0
        current_stage = "Queued"

    The background worker updates these values as the pipeline
    progresses.
    """

    initialize_database()


    job_id = (
        config.job_id
        or make_job_id()
    )


    created_at = (
        utc_now_iso()
    )


    with get_connection() as connection:

        connection.execute(
            """
            INSERT INTO distillation_jobs (

                job_id,
                teacher_model,
                student_model,

                num_samples,
                epochs,
                learning_rate,

                max_train_length,
                max_prompt_tokens,

                per_device_train_batch_size,
                gradient_accumulation_steps,

                max_new_tokens,
                temperature,
                top_p,
                seed,

                status,
                progress,
                current_stage,

                log_path,
                created_at
            )

            VALUES (
                ?, ?, ?,
                ?, ?, ?,
                ?, ?,
                ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?
            )
            """,

            (
                job_id,

                config.teacher_model,
                config.student_model,

                config.num_samples,
                config.epochs,
                config.learning_rate,

                config.max_train_length,
                config.max_prompt_tokens,

                config.per_device_train_batch_size,
                config.gradient_accumulation_steps,

                config.max_new_tokens,
                config.temperature,
                config.top_p,
                config.seed,

                "queued",
                0,
                "Queued",

                (
                    str(
                        log_path
                    )
                    if log_path
                    else None
                ),

                created_at,
            ),
        )


    return job_id


# ============================================================
# GET ONE JOB
# ============================================================

def get_distillation_job(
    job_id: str,
):
    """
    Retrieve one distillation job by ID.

    The stored training summary is serialized as JSON in SQLite.
    When possible, it is converted back into a Python dictionary
    before the job is returned.

    Returns
    -------
    dict | None
        Distillation job, or None when the requested ID does not
        exist.
    """

    initialize_database()


    with get_connection() as connection:

        row = connection.execute(
            """
            SELECT *
            FROM distillation_jobs

            WHERE job_id = ?
            """,

            (
                job_id,
            ),
        ).fetchone()


    if row is None:

        return None


    job = dict(
        row
    )


    if job.get(
        "training_summary"
    ):

        try:

            job[
                "training_summary"
            ] = json.loads(
                job[
                    "training_summary"
                ]
            )

        except Exception:

            # Preserve the original database value if parsing fails.

            pass


    return job


# ============================================================
# GET JOBS
# ============================================================

def get_distillation_jobs(
    limit: int = 100,
):
    """
    Return recent distillation jobs ordered newest first.

    Parameters
    ----------
    limit:
        Maximum number of job records to return.
    """

    initialize_database()


    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT *
            FROM distillation_jobs

            ORDER BY created_at DESC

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
# UPDATE JOB
# ============================================================

def update_distillation_job(
    job_id: str,
    **fields,
):
    """
    Update selected lifecycle fields of a distillation job.

    Only an explicit set of fields is allowed to be modified. This
    prevents accidental changes to the original teacher/student
    configuration or training hyperparameters after job creation.

    Supported mutable fields include:

    - status,
    - progress,
    - current pipeline stage,
    - artifact and dataset paths,
    - worker log path,
    - training summary,
    - error information,
    - start/completion timestamps.
    """

    if not fields:

        return


    allowed_fields = {

        "status",
        "progress",
        "current_stage",

        "artifact_path",
        "synthetic_dataset_path",
        "log_path",

        "training_summary",
        "error_message",

        "started_at",
        "completed_at",
    }


    filtered = {

        key: value

        for key, value
        in fields.items()

        if key in allowed_fields
    }


    if not filtered:

        return


    # --------------------------------------------------------
    # Complex training metrics are stored as JSON text so they
    # can be persisted in a normal SQLite column.
    # --------------------------------------------------------

    if (
        "training_summary"
        in filtered

        and isinstance(
            filtered[
                "training_summary"
            ],
            (
                dict,
                list,
            ),
        )
    ):

        filtered[
            "training_summary"
        ] = json.dumps(
            filtered[
                "training_summary"
            ],
            default=str,
        )


    assignments = ", ".join(

        f"{column} = ?"

        for column
        in filtered.keys()
    )


    values = list(
        filtered.values()
    )


    values.append(
        job_id
    )


    with get_connection() as connection:

        connection.execute(
            f"""
            UPDATE distillation_jobs

            SET {assignments}

            WHERE job_id = ?
            """,

            values,
        )


# ============================================================
# JOB -> CONFIGURATION
# ============================================================

def job_to_config(
    job,
):
    """
    Reconstruct a DistillationConfig from a database job record.

    This is useful for a background worker that receives only a job
    ID and needs to recreate the original training configuration.
    """

    from .models import (
        DistillationConfig,
    )


    return DistillationConfig(

        job_id=job[
            "job_id"
        ],

        teacher_model=job[
            "teacher_model"
        ],

        student_model=job[
            "student_model"
        ],

        num_samples=int(
            job[
                "num_samples"
            ]
        ),

        epochs=int(
            job[
                "epochs"
            ]
        ),

        learning_rate=float(
            job[
                "learning_rate"
            ]
        ),

        max_train_length=int(
            job[
                "max_train_length"
            ]
        ),

        max_prompt_tokens=int(
            job[
                "max_prompt_tokens"
            ]
        ),

        per_device_train_batch_size=int(
            job[
                "per_device_train_batch_size"
            ]
        ),

        gradient_accumulation_steps=int(
            job[
                "gradient_accumulation_steps"
            ]
        ),

        max_new_tokens=int(
            job[
                "max_new_tokens"
            ]
        ),

        temperature=float(
            job[
                "temperature"
            ]
        ),

        top_p=float(
            job[
                "top_p"
            ]
        ),

        seed=int(
            job[
                "seed"
            ]
        ),
    )


# ============================================================
# COMPLETED DISTILLATION JOBS
# ============================================================

def get_completed_distillation_jobs(
    limit: int = 100,
):
    """
    Return completed jobs that produced a model artifact.

    This function is used by later lifecycle stages, particularly
    deployment, to discover distilled models that are ready to run.

    Only jobs satisfying both conditions are returned:

        status = "completed"
        artifact_path is available

    Results are ordered newest first.
    """

    initialize_database()


    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT *
            FROM distillation_jobs

            WHERE status = 'completed'

              AND artifact_path IS NOT NULL

              AND artifact_path != ''

            ORDER BY completed_at DESC,
                     created_at DESC

            LIMIT ?
            """,

            (
                limit,
            ),
        ).fetchall()


    jobs = []


    for row in rows:

        job = dict(
            row
        )


        if job.get(
            "training_summary"
        ):

            try:

                job[
                    "training_summary"
                ] = json.loads(
                    job[
                        "training_summary"
                    ]
                )

            except Exception:

                pass


        jobs.append(
            job
        )


    return jobs