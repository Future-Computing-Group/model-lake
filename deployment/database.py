"""
SQLite persistence layer for Model Lake deployment jobs.

Deployment is a multi-stage background operation involving local
processes, Minikube, Kubernetes resources, model-server startup,
port forwarding, and runtime endpoints.

This module stores the lifecycle state and infrastructure metadata
associated with each deployment job.

A deployment record can contain:

- source distillation job and artifact path,
- Kubernetes Deployment and Service identifiers,
- Pod names and UIDs,
- local port-forward information,
- Minikube mount information,
- worker and Pod log locations,
- inference/health/telemetry URLs,
- progress and status,
- timestamps,
- and failure information.

The same SQLite database is shared with other Model Lake lifecycle
modules.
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
# DATABASE PATH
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
    Return the current UTC timestamp in ISO-8601 format.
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

    WAL mode improves concurrent access because the background
    deployment worker can update job state while Streamlit reads
    the same database.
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
# LIGHTWEIGHT DATABASE MIGRATION
# ============================================================

def ensure_column(
    connection,
    table_name,
    column_name,
    definition,
):
    """
    Add a column to an existing SQLite table when it is missing.

    This helper allows older development databases to remain usable
    as deployment metadata fields are added to the prototype.

    It is intentionally lightweight and is not intended to replace
    a full database migration framework.
    """

    columns = connection.execute(
        f"PRAGMA table_info({table_name})"
    ).fetchall()


    existing = {
        row["name"]
        for row in columns
    }


    if column_name not in existing:

        connection.execute(
            f"""
            ALTER TABLE {table_name}
            ADD COLUMN {column_name} {definition}
            """
        )


# ============================================================
# INITIALIZE DATABASE
# ============================================================

def initialize_database():
    """
    Create the deployment job table and apply compatible schema
    additions required by newer versions of the prototype.
    """

    with get_connection() as connection:

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS deployment_jobs (

                job_id TEXT PRIMARY KEY,

                distillation_job_id TEXT NOT NULL,

                artifact_path TEXT NOT NULL,

                namespace TEXT NOT NULL,

                replicas INTEGER NOT NULL,

                status TEXT NOT NULL,

                progress INTEGER NOT NULL DEFAULT 0,

                current_stage TEXT,

                deployment_name TEXT,

                deployment_uid TEXT,

                service_name TEXT,

                service_uid TEXT,

                service_cluster_ip TEXT,

                selector TEXT,

                pod_names TEXT,

                pod_uids TEXT,

                local_port INTEGER,

                port_forward_pid INTEGER,

                minikube_mount_pid INTEGER,

                pod_log_path TEXT,

                pod_log_pid INTEGER,

                health_url TEXT,

                generate_url TEXT,

                telemetry_url TEXT,

                log_path TEXT,

                error_message TEXT,

                deployment_info TEXT,

                created_at TEXT NOT NULL,

                started_at TEXT,

                completed_at TEXT
            )
            """
        )


        # ----------------------------------------------------
        # Development-time migration support.
        #
        # Existing databases created before these fields were
        # introduced are upgraded in place.
        # ----------------------------------------------------

        migrations = {

            "deployment_uid":
                "TEXT",

            "service_uid":
                "TEXT",

            "service_cluster_ip":
                "TEXT",

            "selector":
                "TEXT",

            "pod_names":
                "TEXT",

            "pod_uids":
                "TEXT",

            "pod_log_path":
                "TEXT",

            "pod_log_pid":
                "INTEGER",

            "health_url":
                "TEXT",

            "generate_url":
                "TEXT",

            "telemetry_url":
                "TEXT",
        }


        for name, definition in migrations.items():

            ensure_column(
                connection,
                "deployment_jobs",
                name,
                definition,
            )


        connection.commit()


# ============================================================
# JOB ID
# ============================================================

def make_job_id():
    """
    Generate a readable unique deployment-job identifier.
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
        f"deploy_{timestamp}_{suffix}"
    )


# ============================================================
# CREATE JOB
# ============================================================

def create_deployment_job(
    config,
):
    """
    Persist a new queued deployment job.

    Parameters
    ----------
    config:
        DeploymentConfig containing the model artifact,
        originating distillation job, namespace, and replica count.

    Returns
    -------
    str
        Deployment job identifier.

    Notes
    -----
    New jobs begin with:

        status = "queued"
        progress = 0
        current_stage = "Queued"
    """

    initialize_database()


    job_id = (
        config.job_id
        or make_job_id()
    )


    with get_connection() as connection:

        connection.execute(
            """
            INSERT INTO deployment_jobs (

                job_id,
                distillation_job_id,
                artifact_path,
                namespace,
                replicas,

                status,
                progress,
                current_stage,

                created_at
            )

            VALUES (
                ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?
            )
            """,

            (
                job_id,

                config.distillation_job_id,

                config.artifact_path,

                config.namespace,

                int(
                    config.replicas
                ),

                "queued",

                0,

                "Queued",

                utc_now_iso(),
            ),
        )


        connection.commit()


    return job_id


# ============================================================
# DESERIALIZE DATABASE RECORD
# ============================================================

def deserialize_job(
    row,
):
    """
    Convert an SQLite row into a normal Python deployment record.

    Some database fields contain JSON-serialized structures. These
    are converted back to dictionaries/lists when possible.
    """

    if row is None:

        return None


    job = dict(
        row
    )


    if job.get(
        "deployment_info"
    ):

        try:

            job[
                "deployment_info"
            ] = json.loads(
                job[
                    "deployment_info"
                ]
            )

        except Exception:

            pass


    for field in [
        "pod_names",
        "pod_uids",
    ]:

        if job.get(
            field
        ):

            try:

                job[
                    field
                ] = json.loads(
                    job[
                        field
                    ]
                )

            except Exception:

                pass


    return job


# ============================================================
# GET ONE JOB
# ============================================================

def get_deployment_job(
    job_id,
):
    """
    Return one deployment job by its identifier.

    Returns None when the requested job does not exist.
    """

    initialize_database()


    with get_connection() as connection:

        row = connection.execute(
            """
            SELECT *
            FROM deployment_jobs

            WHERE job_id = ?
            """,

            (
                job_id,
            ),

        ).fetchone()


    return deserialize_job(
        row
    )


# ============================================================
# GET DEPLOYMENT HISTORY
# ============================================================

def get_deployment_jobs(
    limit=100,
):
    """
    Return recent deployment jobs ordered newest first.
    """

    initialize_database()


    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT *
            FROM deployment_jobs

            ORDER BY created_at DESC

            LIMIT ?
            """,

            (
                limit,
            ),

        ).fetchall()


    return [
        deserialize_job(
            row
        )
        for row in rows
    ]


# ============================================================
# UPDATE JOB
# ============================================================

def update_deployment_job(
    job_id,
    **fields,
):
    """
    Update selected mutable fields of a deployment job.

    Only explicitly allowed fields can be changed. This protects
    the original source configuration, such as the artifact path
    and originating distillation job, from accidental modification.

    Complex values such as deployment metadata and Pod lists are
    JSON-serialized before storage.
    """

    if not fields:

        return


    initialize_database()


    allowed = {

        "status",
        "progress",
        "current_stage",

        "deployment_name",
        "deployment_uid",

        "service_name",
        "service_uid",
        "service_cluster_ip",

        "selector",

        "pod_names",
        "pod_uids",

        "local_port",
        "port_forward_pid",

        "minikube_mount_pid",

        "pod_log_path",
        "pod_log_pid",

        "health_url",
        "generate_url",
        "telemetry_url",

        "log_path",

        "error_message",

        "deployment_info",

        "started_at",
        "completed_at",
    }


    fields = {

        key:
            value

        for key, value
        in fields.items()

        if key in allowed
    }


    if not fields:

        return


    # --------------------------------------------------------
    # Persist structured values as JSON text.
    # --------------------------------------------------------

    for field in [
        "deployment_info",
        "pod_names",
        "pod_uids",
    ]:

        if field in fields:

            if isinstance(
                fields[
                    field
                ],
                (
                    dict,
                    list,
                ),
            ):

                fields[
                    field
                ] = json.dumps(
                    fields[
                        field
                    ],
                    default=str,
                )


    assignments = ", ".join(
        f"{key} = ?"
        for key in fields
    )


    values = list(
        fields.values()
    )


    values.append(
        job_id
    )


    with get_connection() as connection:

        connection.execute(
            f"""
            UPDATE deployment_jobs

            SET {assignments}

            WHERE job_id = ?
            """,

            values,
        )


        connection.commit()