"""
Background process for Model Lake distillation jobs.

Distillation can require several minutes and substantial GPU
resources. Running the complete pipeline directly inside Streamlit
would block the web interface and make the application difficult to
use.

The dashboard therefore launches this module as a separate Python
process:

    python -m distillation.worker <job_id>

The worker:

1. loads the persisted distillation job,
2. creates a job-specific log file,
3. records that log path in SQLite,
4. redirects standard output and error to the log,
5. executes the complete distillation pipeline.

The Streamlit dashboard can independently read:

    SQLite
        -> job status, progress, current stage

    Log file
        -> detailed worker console output

This provides the live distillation progress shown in the web
interface while keeping the long-running training process separate
from Streamlit.
"""

import os
import sys

from contextlib import (
    redirect_stderr,
    redirect_stdout,
)

from pathlib import (
    Path,
)


# ============================================================
# PROJECT ROOT
# ============================================================
#
# The worker runs as an independent Python process. Explicitly
# adding the repository root ensures project modules remain
# importable regardless of the process working directory.
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)


if str(
    PROJECT_ROOT
) not in sys.path:

    sys.path.insert(
        0,
        str(
            PROJECT_ROOT
        ),
    )


# ============================================================
# PROJECT IMPORTS
# ============================================================

from distillation.database import (
    get_distillation_job,
    update_distillation_job,
)

from distillation.pipeline import (
    run_distillation_job,
)

from utils import (
    PROJECT_ROOT,
)


# ============================================================
# TOKENIZER ENVIRONMENT
# ============================================================
#
# Hugging Face tokenizers can create their own worker threads.
# Disabling tokenizer parallelism avoids unnecessary warnings and
# potential process/thread interactions in the background worker.
# ============================================================

os.environ[
    "TOKENIZERS_PARALLELISM"
] = "false"


# ============================================================
# LOG DIRECTORY
# ============================================================

LOG_DIR = (
    PROJECT_ROOT
    / "logs"
    / "distillation"
)


LOG_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# RUN BACKGROUND WORKER
# ============================================================

def run_worker(
    job_id: str,
):
    """
    Execute one distillation job and persist its console output.

    Parameters
    ----------
    job_id:
        Identifier of a previously created distillation job.

    Raises
    ------
    RuntimeError
        If no corresponding job exists in the SQLite database.

    Notes
    -----
    Both stdout and stderr are redirected to:

        logs/distillation/<job_id>.log

    The file is line-buffered so new messages become available to
    the dashboard quickly while the worker is still running.
    """

    job = get_distillation_job(
        job_id
    )


    if job is None:

        raise RuntimeError(
            f"Unknown distillation job: "
            f"{job_id}"
        )


    log_path = (
        LOG_DIR
        / f"{job_id}.log"
    )


    # Store the log location with the job so the dashboard does
    # not need to reconstruct filesystem paths itself.

    update_distillation_job(
        job_id,
        log_path=str(
            log_path
        ),
    )


    # --------------------------------------------------------
    # Open in append mode so existing diagnostic information is
    # preserved if the worker is restarted for the same job.
    #
    # buffering=1 enables line buffering, which is important for
    # near-live display of worker output in Streamlit.
    # --------------------------------------------------------

    with log_path.open(
        "a",
        encoding="utf-8",
        buffering=1,
    ) as log_file:

        with redirect_stdout(
            log_file
        ), redirect_stderr(
            log_file
        ):

            print(
                "=" * 70,
                flush=True,
            )


            print(
                "MODEL LAKE BACKGROUND WORKER",
                flush=True,
            )


            print(
                "=" * 70,
                flush=True,
            )


            print(
                f"Job: {job_id}",
                flush=True,
            )


            print(
                f"Log: {log_path}",
                flush=True,
            )


            print(
                "=" * 70,
                flush=True,
            )


            # The pipeline itself handles progress tracking,
            # completion state, provenance, and failure recording.

            run_distillation_job(
                job_id
            )


# ============================================================
# COMMAND-LINE ENTRYPOINT
# ============================================================

if __name__ == "__main__":

    if len(
        sys.argv
    ) != 2:

        print(
            "Usage:"
        )


        print(
            "python -m distillation.worker "
            "<job_id>"
        )


        sys.exit(
            1
        )


    job_id = (
        sys.argv[1]
        .strip()
    )


    try:

        run_worker(
            job_id
        )


    except Exception:

        # run_distillation_job() already records the failure in
        # SQLite and writes the traceback into the worker log. The
        # worker therefore only needs to return a non-zero process
        # exit code here.

        sys.exit(
            1
        )