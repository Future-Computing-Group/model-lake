"""
Background worker for continuous Model Lake evaluation.

This module repeatedly invokes one complete evaluation cycle at a
fixed interval.

Unlike the dashboard, the evaluation worker is intended to run as
a long-lived background process. It continuously:

1. selects the next prompt,
2. evaluates all Kubernetes-ready Model Lake deployments,
3. stores the results,
4. waits for the configured interval,
5. and repeats with the next prompt.

The current interval is 45 seconds.

The worker handles SIGINT and SIGTERM so it can shut down cleanly
when stopped manually or terminated by the operating environment.

Usage:

    python -m evaluation.worker              # run until Ctrl+C
    python -m evaluation.worker --cycles 60  # stop after 60 cycles

With `--cycles`, the worker stops on its own after the given number
of cycles. This is used by the experiments, so that every round
evaluates the deployed models on the same questions without manual
timing.
"""

import argparse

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
#
# This worker may be launched as an independent Python process.
# Adding the project root ensures the project's packages remain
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
# WORKER SETTINGS
# ============================================================
#
# This is the target interval between the start of consecutive
# evaluation cycles.
#
# Processing time is subtracted before sleeping so a slow cycle
# does not automatically add another full 45 seconds afterward.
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
    Request a graceful shutdown of the evaluation worker.

    Both Ctrl+C (SIGINT) and external termination requests
    (SIGTERM) use this handler.
    """

    global running


    print(
        "\nShutdown signal received.",
        flush=True,
    )


    running = False


# ============================================================
# CONTINUOUS EVALUATION WORKER
# ============================================================

def run_worker(
    max_cycles=None,
):
    """
    Run continuous Model Lake model evaluation.

    The worker rotates through the prompt bank and calls
    `evaluate_once` every evaluation interval.

    An exception in one cycle is logged but does not terminate the
    worker. This allows continuous monitoring to resume during the
    next scheduled cycle.

    Parameters
    ----------
    max_cycles:
        Number of cycles after which the worker stops by itself.
        None runs until the worker is stopped with Ctrl+C.
    """

    initialize_evaluation_database()


    # --------------------------------------------------------
    # Register graceful shutdown behavior.
    # --------------------------------------------------------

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
        (
            f"Cycles to run: {max_cycles}"
            if max_cycles
            else "Press Ctrl+C to stop."
        ),
        flush=True,
    )


    print(
        "=" * 70,
        flush=True,
    )


    prompt_index = 0

    completed_cycles = 0


    while running:

        cycle_started = (
            time.time()
        )


        try:

            # ------------------------------------------------
            # Evaluate all currently ready deployments using
            # the current prompt.
            # ------------------------------------------------

            evaluate_once(
                prompt_index=(
                    prompt_index
                )
            )


        except Exception as exc:

            # ------------------------------------------------
            # A cycle-level error should not terminate
            # continuous monitoring.
            # ------------------------------------------------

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
        # SELECT NEXT PROMPT
        # ====================================================
        #
        # Circular indexing causes the worker to return to the
        # first prompt after reaching the end of the prompt bank.
        # ====================================================

        completed_cycles += 1


        print(
            f"\nCompleted cycle {completed_cycles}"
            + (
                f" of {max_cycles}"
                if max_cycles
                else ""
            ),
            flush=True,
        )


        # Stop by itself once the requested number of cycles has
        # been completed (used by the experiments).

        if (
            max_cycles
            and completed_cycles >= max_cycles
        ):

            break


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
        # CALCULATE REMAINING WAIT TIME
        # ========================================================
        #
        # The evaluation duration counts toward the 45-second
        # interval. For example, if a cycle requires 10 seconds,
        # the worker waits approximately 35 additional seconds.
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


        # ----------------------------------------------------
        # Sleep in short increments rather than one long call.
        # This allows Ctrl+C or SIGTERM to stop the worker
        # without waiting for the entire interval to expire.
        # ----------------------------------------------------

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

    parser = argparse.ArgumentParser(
        description="Continuous Model Lake evaluation worker."
    )


    parser.add_argument(
        "--cycles",
        type=int,
        default=None,
        help=(
            "Stop after this many evaluation cycles. "
            "Without it, the worker runs until Ctrl+C."
        ),
    )


    arguments = parser.parse_args()


    run_worker(
        max_cycles=arguments.cycles,
    )