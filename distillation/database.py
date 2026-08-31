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
    Return current UTC time as ISO-8601 string.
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
    Create a SQLite connection.

    WAL mode improves reliability when Streamlit and the
    background worker access the database simultaneously.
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
    Create the distillation job table if required.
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
    Generate a readable unique job identifier.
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
    Store a new queued distillation job.
    """

    initialize_database()

    job_id = (
        config.job_id
        or make_job_id()
    )

    created_at = utc_now_iso()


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
                    str(log_path)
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
    Retrieve one distillation job.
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


    job = dict(row)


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


    return job


# ============================================================
# GET JOBS
# ============================================================

def get_distillation_jobs(
    limit: int = 100,
):
    """
    Return newest distillation jobs first.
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
        dict(row)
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
    Update selected columns for a job.

    Only explicitly allowed fields can be modified.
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
# JOB -> CONFIG
# ============================================================

def job_to_config(
    job,
):
    """
    Reconstruct DistillationConfig from a database row.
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

def get_completed_distillation_jobs(
    limit: int = 100,
):
    """
    Return completed distillation jobs with valid artifact paths.

    Newest models are returned first.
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
            ORDER BY completed_at DESC, created_at DESC
            LIMIT ?
            """,
            (
                limit,
            ),
        ).fetchall()


    jobs = []


    for row in rows:

        job = dict(row)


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