"""
Deploy one round of the runtime-signal experiment.

Run from the project root, with Minikube running:

    python -m experiments.deploy A        # round A
    python -m experiments.deploy B        # round B
    python -m experiments.deploy stop     # pause all deployments
    python -m experiments.deploy status   # show the recorded jobs

What a round does
-----------------
1. All existing Deployments in the `model-lake` namespace are scaled
   to zero replicas. Their Pods stop, so the evaluation worker only
   evaluates the models of the current round. Nothing is deleted, and
   a Deployment can be started again by deploying it again.

2. The models of the round (see ROUNDS in config.py) are deployed one
   after another with the platform's own deployment worker
   (`python -m deployment.worker <job_id>`), exactly as the dashboard
   does it. Deploying one model at a time avoids the connection
   failures observed when a deployment started on a busy node.

3. The deployment job identifiers are recorded in
   `experiments/output/deployments.json`, which `analyse.py` uses to
   select the evaluation rows of the experiment.

Why not the dashboard
---------------------
The Deployment page only offers artifacts of completed distillation
jobs. The base and damaged models of the experiment are not
distillations, so they are deployed here. Their deployment records
use `distillation_job_id = "experiment:<label>"`, which marks them
clearly as experiment models in the database.
"""

import json
import subprocess
import sys
import time

from datetime import (
    datetime,
    timezone,
)

from deployment import (
    DeploymentConfig,
    create_deployment_job,
    get_deployment_job,
)

from experiments import config

from utils import (
    PROJECT_ROOT,
)


NAMESPACE = "model-lake"


# ============================================================
# HELPERS
# ============================================================

def utc_now_iso():
    """
    Return the current UTC time as an ISO-8601 string.
    """

    return datetime.now(
        timezone.utc
    ).isoformat()


def load_records():
    """
    Load the recorded experiment deployments.
    """

    if config.DEPLOYMENTS_FILE.exists():

        return json.loads(
            config.DEPLOYMENTS_FILE.read_text(
                encoding="utf-8"
            )
        )


    return {
        "deployments": []
    }


def save_records(
    records,
):
    """
    Save the recorded experiment deployments.
    """

    config.OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    config.DEPLOYMENTS_FILE.write_text(
        json.dumps(
            records,
            indent=2,
        ),
        encoding="utf-8",
    )


def check_minikube_context():
    """
    Make sure that kubectl and the Kubernetes Python client talk to
    Minikube.

    `oc login` (used for MLflow on CSC Rahti) switches the current
    kubeconfig context to Rahti. The deployment worker uses the
    current context, so without this check the experiment models
    could be sent to Rahti, or the commands fail with "Unauthorized".
    """

    result = subprocess.run(
        [
            "minikube",
            "kubectl",
            "--",
            "config",
            "current-context",
        ],
        capture_output=True,
        text=True,
    )


    context = result.stdout.strip()


    if context != "minikube":

        raise RuntimeError(
            f"The current Kubernetes context is '{context}', not "
            f"'minikube' (oc login changes it). Switch back with:\n"
            f"    minikube kubectl -- config use-context minikube\n"
            f"and run this command again. The MLflow port-forward "
            f"that is already running keeps working."
        )


def scale_all_to_zero():
    """
    Stop the Pods of every Model Lake deployment.

    `kubectl scale` keeps the Deployment objects, so no record or
    Kubernetes resource is removed.
    """

    print(
        f"Scaling all deployments in '{NAMESPACE}' "
        f"to zero replicas..."
    )


    # `minikube kubectl --` is used, as in deployment/deployer.py,
    # because a separate kubectl binary is not installed.
    #
    # A busy single-node cluster can answer with a transient
    # "etcdserver: request timed out", for example while old Pods are
    # restarting after a reboot. The command is therefore retried a
    # few times before the round is stopped.

    attempts = 4

    wait_seconds = 30


    for attempt in range(1, attempts + 1):

        result = subprocess.run(
            [
                "minikube",
                "kubectl",
                "--",
                "--context=minikube",
                "scale",
                "deployment",
                "--all",
                "-n",
                NAMESPACE,
                "--replicas=0",
                "--timeout=120s",
            ],
            capture_output=True,
            text=True,
        )


        # An empty or missing namespace means there is nothing to
        # stop, which is not an error for this purpose.

        nothing_to_scale = any(
            message in result.stderr
            for message in (
                "No resources",
                "no objects passed to scale",
                "not found",
            )
        )


        if result.returncode == 0 or nothing_to_scale:

            print(
                result.stdout.strip()
                or "No deployments were running."
            )

            return


        print(
            f"Attempt {attempt}/{attempts} failed: "
            f"{result.stderr.strip()}"
        )


        if attempt < attempts:

            print(
                f"Retrying in {wait_seconds} s..."
            )

            time.sleep(
                wait_seconds
            )


    raise RuntimeError(
        "kubectl scale failed repeatedly. Check the cluster with "
        "'minikube status' and "
        "'minikube kubectl -- get pods -n model-lake'."
    )


def distillation_reference(
    label,
):
    """
    Value stored as `distillation_job_id` for one experiment model.

    Distilled students keep their real distillation job, so their
    records stay traceable to the teacher. Base and damaged models
    are marked as experiment models.
    """

    folder_name = config.MODELS[label]


    if folder_name.startswith("distill_"):

        return folder_name


    return f"experiment:{label}"


# ============================================================
# DEPLOY ONE MODEL
# ============================================================

def deploy_label(
    label,
):
    """
    Deploy one experiment model and wait until it is ready.

    Returns the deployment job identifier.
    """

    artifact = (
        config.DISTILLED_MODELS_DIR
        / config.MODELS[label]
    )


    if not (artifact / "config.json").exists():

        raise FileNotFoundError(
            f"Artifact for '{label}' not found: {artifact}. "
            f"Run 'python -m experiments.prepare_models' first."
        )


    job_id = create_deployment_job(
        DeploymentConfig(
            artifact_path=str(
                artifact
            ),
            distillation_job_id=distillation_reference(
                label
            ),
        )
    )


    print(
        f"\nDeploying {label} as job {job_id} "
        f"(this can take several minutes)..."
    )


    # The platform's own deployment worker performs every step:
    # artifact validation, Kubernetes resources, readiness check,
    # port-forward and health check. It blocks until it finishes.

    subprocess.run(
        [
            sys.executable,
            "-m",
            "deployment.worker",
            job_id,
        ],
        cwd=str(
            PROJECT_ROOT
        ),
    )


    job = get_deployment_job(
        job_id
    )


    status = (
        job.get("status")
        if job
        else "missing"
    )


    if status != "completed":

        raise RuntimeError(
            f"Deployment of '{label}' ended with status "
            f"'{status}'. See the job log in logs/deployment/."
        )


    print(
        f"{label} is ready on local port "
        f"{job.get('local_port')}."
    )


    return job_id


# ============================================================
# COMMANDS
# ============================================================

def run_round(
    round_name,
):
    """
    Stop all deployments and deploy the models of one round.
    """

    labels = config.ROUNDS[round_name]


    check_minikube_context()

    scale_all_to_zero()


    records = load_records()


    for label in labels:

        job_id = deploy_label(
            label
        )


        records["deployments"].append(
            {
                "round": round_name,
                "label": label,
                "deployment_job_id": job_id,
                "deployed_at": utc_now_iso(),
            }
        )


        # Save after every model, so a failure later in the round
        # does not lose the jobs that already succeeded.

        save_records(
            records
        )


    print(
        f"\nRound {round_name} is deployed: {', '.join(labels)}"
    )

    print(
        "Next: evaluate the round with\n"
        f"    python -m evaluation.worker "
        f"--cycles {config.CYCLES_PER_ROUND}"
    )


def show_status():
    """
    Print the recorded experiment deployments.
    """

    records = load_records()


    if not records["deployments"]:

        print(
            "No experiment deployments recorded yet."
        )

        return


    for entry in records["deployments"]:

        print(
            f"round {entry['round']}  "
            f"{entry['label']:<22}  "
            f"{entry['deployment_job_id']}  "
            f"{entry['deployed_at']}"
        )


def main():

    if len(sys.argv) != 2 or sys.argv[1] not in (
        *config.ROUNDS,
        "stop",
        "status",
    ):

        print(
            "Usage: python -m experiments.deploy "
            "[A | B | stop | status]"
        )

        sys.exit(1)


    command = sys.argv[1]


    if command == "stop":

        check_minikube_context()

        scale_all_to_zero()

    elif command == "status":

        show_status()

    else:

        run_round(
            command
        )


if __name__ == "__main__":

    main()
