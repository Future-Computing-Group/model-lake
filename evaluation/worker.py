import signal
import sys
import time
import traceback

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


# ============================================================
# IMPORTS
# ============================================================

from evaluation.database import (
    initialize_evaluation_database,
)

from evaluation.evaluator import (
    evaluate_once,
)

from evaluation.prompts import (
    PROMPTS,
)


# ============================================================
# SETTINGS
# ============================================================

EVALUATION_INTERVAL_SECONDS = 45


# ============================================================
# SHUTDOWN FLAG
# ============================================================

running = True


# ============================================================
# SIGNAL HANDLER
# ============================================================

def handle_shutdown(
    signum,
    frame,
):
    """
    Gracefully stop the evaluation worker.
    """

    global running


    print(
        "\nShutdown signal received.",
        flush=True,
    )


    running = False


# ============================================================
# WORKER
# ============================================================

def run_worker():
    """
    Run continuous Model Lake evaluation.
    """

    initialize_evaluation_database()


    signal.signal(
        signal.SIGINT,
        handle_shutdown,
    )


    signal.signal(
        signal.SIGTERM,
        handle_shutdown,
    )


    print(
        "=" * 70,
        flush=True,
    )


    print(
        "MODEL LAKE CONTINUOUS EVALUATION WORKER",
        flush=True,
    )


    print(
        "=" * 70,
        flush=True,
    )


    print(
        f"Evaluation interval: "
        f"{EVALUATION_INTERVAL_SECONDS} seconds",
        flush=True,
    )


    print(
        f"Prompts available: "
        f"{len(PROMPTS)}",
        flush=True,
    )


    print(
        "Press Ctrl+C to stop.",
        flush=True,
    )


    print(
        "=" * 70,
        flush=True,
    )


    prompt_index = 0


    while running:

        cycle_started = (
            time.time()
        )


        try:

            evaluate_once(
                prompt_index=(
                    prompt_index
                )
            )


        except Exception as exc:

            print(
                "\n"
                + "=" * 70,
                flush=True,
            )


            print(
                "EVALUATION CYCLE FAILED",
                flush=True,
            )


            print(
                "=" * 70,
                flush=True,
            )


            print(
                f"{type(exc).__name__}: "
                f"{exc}",
                flush=True,
            )


            print(
                traceback.format_exc(),
                flush=True,
            )


        # ====================================================
        # NEXT PROMPT
        # ====================================================

        prompt_index = (
            prompt_index
            + 1
        ) % max(
            len(
                PROMPTS
            ),
            1,
        )


        # ====================================================
        # WAIT
        # ====================================================

        elapsed = (
            time.time()
            - cycle_started
        )


        wait_time = max(
            0,
            EVALUATION_INTERVAL_SECONDS
            - elapsed,
        )


        if not running:
            break


        print(
            "\n"
            f"Next evaluation in "
            f"{wait_time:.1f} seconds...",
            flush=True,
        )


        # Sleep in short intervals so Ctrl+C responds
        # immediately instead of waiting for a full 45 sec.

        slept = 0.0


        while (
            running
            and slept < wait_time
        ):

            sleep_duration = min(
                1.0,
                wait_time - slept,
            )


            time.sleep(
                sleep_duration
            )


            slept += (
                sleep_duration
            )


    print(
        "\n"
        + "=" * 70,
        flush=True,
    )


    print(
        "MODEL LAKE EVALUATION WORKER STOPPED",
        flush=True,
    )


    print(
        "=" * 70,
        flush=True,
    )


# ============================================================
# ENTRYPOINT
# ============================================================

if __name__ == "__main__":

    run_worker()