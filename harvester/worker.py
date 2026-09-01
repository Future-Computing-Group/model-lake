import argparse
import json
import sys
import traceback

from datetime import (
    datetime,
    timezone,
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


if str(
    PROJECT_ROOT
) not in sys.path:

    sys.path.insert(
        0,
        str(
            PROJECT_ROOT
        ),
    )


from harvester.huggingface_harvester import (
    harvest_models,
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
# JSON HELPERS
# ============================================================

def read_json(
    path,
):

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(
            file
        )


def write_json_atomic(
    path,
    data,
):
    """
    Write JSON safely so Streamlit never reads a partially
    written status file.
    """

    path = Path(
        path
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    temporary_path = (
        path.with_suffix(
            path.suffix
            + ".tmp"
        )
    )


    with open(
        temporary_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
        )


    temporary_path.replace(
        path
    )


# ============================================================
# WORKER
# ============================================================

def run_worker(
    config_path,
):

    config_path = Path(
        config_path
    )


    configuration = (
        read_json(
            config_path
        )
    )


    job_id = (
        configuration[
            "job_id"
        ]
    )


    status_path = Path(
        configuration[
            "status_path"
        ]
    )


    status = {

        "job_id":
            job_id,

        "status":
            "running",

        "stage":
            "starting",

        "created_at":
            configuration.get(
                "created_at"
            ),

        "started_at":
            utc_now_iso(),

        "completed_at":
            None,

        "categories":
            configuration.get(
                "categories",
                [],
            ),

        "models_per_category":
            configuration.get(
                "models_per_category",
                10,
            ),

        "sort_by":
            configuration.get(
                "sort_by",
                "downloads",
            ),

        "skip_existing":
            configuration.get(
                "skip_existing",
                True,
            ),

        "category":
            None,

        "processed":
            0,

        "total":
            0,

        "current_model":
            None,

        "harvested":
            0,

        "skipped":
            0,

        "failed":
            0,

        "error_message":
            None,
    }


    write_json_atomic(
        status_path,
        status,
    )


    # ========================================================
    # PROGRESS CALLBACK
    # ========================================================

    def progress_callback(
        progress,
    ):

        status.update(
            progress
        )

        status[
            "status"
        ] = "running"

        write_json_atomic(
            status_path,
            status,
        )


    # ========================================================
    # RUN
    # ========================================================

    print(
        "=" * 70,
        flush=True,
    )

    print(
        "MODEL LAKE HARVESTER WORKER",
        flush=True,
    )

    print(
        "=" * 70,
        flush=True,
    )

    print(
        f"Job ID: {job_id}",
        flush=True,
    )


    try:

        result = (
            harvest_models(

                categories=(
                    configuration.get(
                        "categories"
                    )
                ),

                models_per_category=(
                    configuration.get(
                        "models_per_category",
                        10,
                    )
                ),

                sort_by=(
                    configuration.get(
                        "sort_by",
                        "downloads",
                    )
                ),

                skip_existing=(
                    configuration.get(
                        "skip_existing",
                        True,
                    )
                ),

                progress_callback=(
                    progress_callback
                ),
            )
        )


        status[
            "status"
        ] = "completed"

        status[
            "stage"
        ] = "completed"

        status[
            "completed_at"
        ] = utc_now_iso()

        status[
            "current_model"
        ] = None

        status[
            "harvested"
        ] = len(
            result.get(
                "harvested",
                [],
            )
        )

        status[
            "skipped"
        ] = len(
            result.get(
                "skipped",
                [],
            )
        )

        status[
            "failed"
        ] = len(
            result.get(
                "failed",
                [],
            )
        )


        write_json_atomic(
            status_path,
            status,
        )


        print(
            "\nHarvester worker completed successfully.",
            flush=True,
        )


    except Exception as exc:

        error_message = (

            f"{type(exc).__name__}: "
            f"{exc}"
        )


        status[
            "status"
        ] = "failed"

        status[
            "stage"
        ] = "failed"

        status[
            "completed_at"
        ] = utc_now_iso()

        status[
            "error_message"
        ] = error_message


        write_json_atomic(
            status_path,
            status,
        )


        print(
            "\nHARVESTER WORKER FAILED",
            flush=True,
        )

        print(
            error_message,
            flush=True,
        )

        print(
            traceback.format_exc(),
            flush=True,
        )


        raise


# ============================================================
# CLI
# ============================================================

def main():

    parser = (
        argparse.ArgumentParser(
            description=(
                "Model Lake Hugging Face "
                "harvester worker"
            )
        )
    )


    parser.add_argument(
        "config_path",
        help=(
            "Path to harvester job configuration JSON"
        ),
    )


    arguments = (
        parser.parse_args()
    )


    run_worker(
        arguments.config_path
    )


# ============================================================
# ENTRYPOINT
# ============================================================

if __name__ == "__main__":

    main()