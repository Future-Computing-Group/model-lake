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

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)


if str(PROJECT_ROOT) not in sys.path:

    sys.path.insert(
        0,
        str(PROJECT_ROOT),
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
# ENVIRONMENT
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
# RUN WORKER
# ============================================================

def run_worker(
    job_id: str,
):
    """
    Execute a distillation job while writing stdout/stderr
    to a persistent log file.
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


    update_distillation_job(

        job_id,

        log_path=str(
            log_path
        ),
    )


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


            run_distillation_job(
                job_id
            )


# ============================================================
# CLI ENTRYPOINT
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

        # Pipeline itself already records the failure
        # in SQLite and writes the traceback to the log.

        sys.exit(
            1
        )