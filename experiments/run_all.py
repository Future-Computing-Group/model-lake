"""
Run the complete runtime-signal experiment with one command.

Run from the project root, with MLflow, the Ollama tunnel and
Minikube running (Terminals 1-3 of the README):

    python -m experiments.run_all

The script runs these steps one after another and stops at the first
step that fails:

    1. archive the results of earlier experiment runs
    2. python -m experiments.prepare_models
    3. python -m experiments.deploy A
    4. python -m evaluation.worker --cycles 60
    5. python -m experiments.deploy B
    6. python -m evaluation.worker --cycles 60
    7. python -m experiments.deploy stop
    8. python -m experiments.teacher_answers
    9. python -m experiments.analyse

Each round runs one evaluation cycle per question of the bank, so
every model answers every question once. The whole run takes a few
hours and needs no input.

Options
-------
--from-step N   Continue from step N after a failure, without
                archiving the results of the steps already done.
--cycles N      Evaluation cycles per round (default: one per
                question of the bank).

Earlier results
---------------
Step 1 moves the files of earlier runs (for example a round that was
stopped after 15 cycles) to `experiments/output/archive/<time>/`.
The analysis only reads the deployments recorded in the new
`deployments.json`, so earlier evaluation rows in the database are
not mixed into the results. The database itself is not changed,
because it also holds the monitoring reported in the thesis.
"""

import argparse
import shutil
import subprocess
import sys
import time

from datetime import (
    datetime,
)

import requests

from experiments import config

from utils import (
    PROJECT_ROOT,
    get_env,
)


# ============================================================
# STEPS
# ============================================================

def build_steps(
    cycles,
):
    """
    Return the experiment steps as (description, command) pairs.
    Step 1 (archiving) is handled separately.
    """

    python = sys.executable

    return [
        (
            "Prepare base and damaged models",
            [python, "-m", "experiments.prepare_models"],
        ),
        (
            "Deploy round A",
            [python, "-m", "experiments.deploy", "A"],
        ),
        (
            f"Evaluate round A ({cycles} cycles)",
            [python, "-m", "evaluation.worker", "--cycles", str(cycles)],
        ),
        (
            "Deploy round B",
            [python, "-m", "experiments.deploy", "B"],
        ),
        (
            f"Evaluate round B ({cycles} cycles)",
            [python, "-m", "evaluation.worker", "--cycles", str(cycles)],
        ),
        (
            "Stop the experiment deployments",
            [python, "-m", "experiments.deploy", "stop"],
        ),
        (
            "Generate teacher answers",
            [python, "-m", "experiments.teacher_answers"],
        ),
        (
            "Analyse the results",
            [python, "-m", "experiments.analyse"],
        ),
    ]


# ============================================================
# HELPERS
# ============================================================

def banner(
    text,
):
    """
    Print a visible step header with the current time.
    """

    print(
        "\n" + "=" * 70
        + f"\n{datetime.now():%H:%M:%S}  {text}\n"
        + "=" * 70,
        flush=True,
    )


def archive_previous_results():
    """
    Move the result files of earlier runs into an archive folder.
    """

    files = [
        path
        for path in config.OUTPUT_DIR.glob("*")
        if path.is_file()
    ]


    if not files:

        print("No earlier results to archive.")

        return


    archive = (
        config.OUTPUT_DIR
        / "archive"
        / f"{datetime.now():%Y%m%d_%H%M%S}"
    )

    archive.mkdir(
        parents=True,
    )


    for path in files:

        shutil.move(
            str(path),
            str(archive / path.name),
        )


    print(
        f"Moved {len(files)} earlier result files to {archive}"
    )


def check_reference_model():
    """
    Make sure that the reference LLM answers before hours of
    evaluation are started.
    """

    url = get_env(
        "OLLAMA_URL",
        default="http://localhost:11434",
    ).rstrip("/")


    try:

        response = requests.get(
            f"{url}/api/tags",
            timeout=10,
        )

        response.raise_for_status()


    except Exception as exc:

        raise RuntimeError(
            f"The reference model at {url} is not reachable ({exc}). "
            f"Start the SSH tunnel (README, Terminal 2) and try again."
        )


    print(f"Reference model reachable at {url}.")


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Run the complete runtime-signal experiment."
    )

    parser.add_argument(
        "--from-step",
        type=int,
        default=1,
        help="Continue from this step (1-9) after a failure.",
    )

    parser.add_argument(
        "--cycles",
        type=int,
        default=config.CYCLES_PER_ROUND,
        help="Evaluation cycles per round.",
    )

    args = parser.parse_args()


    steps = build_steps(
        args.cycles
    )


    started = time.time()


    check_reference_model()


    if args.from_step <= 1:

        banner("Step 1/9: Archive earlier results")

        config.OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        archive_previous_results()


    for number, (description, command) in enumerate(steps, start=2):

        if number < args.from_step:

            continue


        banner(
            f"Step {number}/9: {description}"
        )


        result = subprocess.run(
            command,
            cwd=str(PROJECT_ROOT),
        )


        if result.returncode != 0:

            print(
                f"\nStep {number} failed. After fixing the problem, "
                f"continue with:\n"
                f"    python -m experiments.run_all --from-step {number}",
                flush=True,
            )

            sys.exit(result.returncode)


    hours = (time.time() - started) / 3600


    banner(
        f"Experiment finished in {hours:.1f} hours. "
        f"Results: {config.OUTPUT_DIR}"
    )


if __name__ == "__main__":

    main()
