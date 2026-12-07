"""
MLflow-only lineage baseline (supervisor review, item 9).

Purpose
-------
The platform links an evaluation to a deployment, a distillation job and the
harvested teacher through identifiers stored in three places (MLflow, Allas and
SQLite). This script asks whether plain MLflow could record the same lifecycle
on its own.

It replays one real lifecycle of the platform (the TinyLlama -> SmolLM2-360M
distillation used in Chapter 3 and Table 11) into a *separate, local* MLflow
store using only MLflow APIs and conventions that an MLflow user could adopt:

  * the harvested teacher is a run with tags, and an external LoggedModel that
    is registered as a model version;
  * the distillation is a run that carries the teacher's run ID and model
    version as tags, logs its configuration as parameters and its synthetic
    dataset as a run input, and produces the student as an external LoggedModel
    that is registered as a model version;
  * every deployment is a run that refers to the student's model version;
  * every evaluation row is a run that refers to the deployment run, and its
    metrics are also linked to the student's LoggedModel (MLflow 3).

It then tries to answer the traceability questions of Table 11 from MLflow
alone and prints which answers needed only MLflow and which depended on
conventions or custom code.

Nothing is written to the platform's MLflow server on CSC Rahti, to Allas or to
the platform's SQLite database. The SQLite database is only read.

Usage (from the project root):
    python -m experiments.mlflow_only_lineage
    python -m experiments.mlflow_only_lineage --db data/model_lake.db --out experiments/output/mlflow_only
"""

import argparse
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

# The lifecycle documented at the end of Section 3 (Table 11 is rated on it).
DISTILLATION_JOB_ID = "distill_20260831_111314_813ea6"

# Values of the teacher as stored by the platform's harvester in the catalog.
# In plain MLflow nothing fetches these from the Hugging Face Hub: a user
# would have to write this harvesting step (see "custom code" in the report).
TEACHER = {
    "model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "source": "huggingface",
    "commit_hash": "fe8a4ea1ffedaf415f4da2f062534de366a451e6",
}


def rows(con, sql, args=()):
    con.row_factory = sqlite3.Row
    return [dict(r) for r in con.execute(sql, args).fetchall()]


def replay(db_path: Path, client: MlflowClient):
    """Record the lifecycle in MLflow only. Returns the IDs that were created."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    job = rows(con, "SELECT * FROM distillation_jobs WHERE job_id = ?", (DISTILLATION_JOB_ID,))[0]
    deployments = rows(con, "SELECT * FROM deployment_jobs WHERE distillation_job_id = ? ORDER BY created_at",
                       (DISTILLATION_JOB_ID,))
    ids = {"deployments": {}, "evaluations": 0}

    # ---- 1. Harvested teacher ------------------------------------------------
    mlflow.set_experiment("hub-models")
    with mlflow.start_run(run_name=TEACHER["model_id"]) as run:
        mlflow.set_tags({"model_id": TEACHER["model_id"], "source": TEACHER["source"],
                         "commit_hash": TEACHER["commit_hash"]})
        # MLflow 3: a model whose files live outside MLflow (here: on the Hub).
        teacher_model = mlflow.create_external_model(
            name="tinyllama-teacher", source_run_id=run.info.run_id,
            tags={"hf_model_id": TEACHER["model_id"], "hf_revision": TEACHER["commit_hash"]})
        ids["teacher_run"] = run.info.run_id
    teacher_mv = mlflow.register_model(f"models:/{teacher_model.model_id}", "tinyllama-teacher")
    ids["teacher_version"] = teacher_mv.version

    # ---- 2. Distillation job ---------------------------------------------------
    mlflow.set_experiment("distillation")
    summary = json.loads(job["training_summary"] or "{}")
    with mlflow.start_run(run_name=job["job_id"]) as run:
        mlflow.log_params({k: job[k] for k in (
            "num_samples", "epochs", "learning_rate", "max_train_length", "max_prompt_tokens",
            "per_device_train_batch_size", "gradient_accumulation_steps", "max_new_tokens",
            "temperature", "top_p", "seed")})
        mlflow.set_tags({
            "job_id": job["job_id"],
            # The derivation is only a convention: free-text tags that MLflow does not check.
            "teacher_model_id": job["teacher_model"],
            "teacher_run_id": ids["teacher_run"],
            "teacher_model_version": f"tinyllama-teacher/{ids['teacher_version']}",
            "student_base_model": job["student_model"],
            "distillation_type": summary.get("distillation_type", ""),
        })
        # The synthetic dataset is recorded as a run input (name and source only).
        ds = mlflow.data.from_pandas(
            __import__("pandas").DataFrame({"path": [job["synthetic_dataset_path"]]}),
            source=job["synthetic_dataset_path"], name=f"{job['job_id']}-synthetic")
        mlflow.log_input(ds, context="training")
        for k, v in (summary.get("metrics") or {}).items():
            mlflow.log_metric(k, float(v))
        student_model = mlflow.create_external_model(
            name="smollm2-360m-student", source_run_id=run.info.run_id,
            tags={"artifact_path": job["artifact_path"], "teacher_model_id": job["teacher_model"]})
        ids["distill_run"] = run.info.run_id
        ids["student_model_id"] = student_model.model_id
    student_mv = mlflow.register_model(f"models:/{student_model.model_id}", "smollm2-360m-student")
    ids["student_version"] = student_mv.version

    # ---- 3. Deployments ---------------------------------------------------------
    # MLflow has no deployment entity, so each deployment is logged as a run.
    mlflow.set_experiment("deployments")
    for d in deployments:
        info = json.loads(d["deployment_info"] or "{}")
        with mlflow.start_run(run_name=d["job_id"]) as run:
            mlflow.set_tags({
                "deployment_job_id": d["job_id"],
                "model_version": f"smollm2-360m-student/{ids['student_version']}",
                "logged_model_id": ids["student_model_id"],
                "namespace": d["namespace"], "deployment_name": d["deployment_name"],
                "deployment_uid": d["deployment_uid"] or "", "service_name": d["service_name"],
                "pod_names": d["pod_names"] or "", "generate_url": d["generate_url"] or "",
                "status": d["status"],
            })
            ids["deployments"][d["job_id"]] = run.info.run_id

    # ---- 4. Evaluations ---------------------------------------------------------
    mlflow.set_experiment("evaluations")
    for d in deployments:
        evals = rows(con, "SELECT * FROM evaluation_results WHERE deployment_job_id = ? ORDER BY timestamp",
                     (d["job_id"],))
        for e in evals:
            with mlflow.start_run(run_name=e["evaluation_id"]):
                mlflow.set_tags({"evaluation_id": e["evaluation_id"],
                                 "deployment_run_id": ids["deployments"][d["job_id"]],
                                 "prompt_id": e["prompt_id"], "reference_model": e["reference_model"],
                                 "status": e["status"]})
                for m in ("similarity_score", "model_latency_seconds", "telemetry_cpu_percent",
                          "telemetry_memory_mb"):
                    if e.get(m) is not None:
                        # MLflow 3: the metric is linked both to the run and to the student model.
                        mlflow.log_metric(m, float(e[m]), model_id=ids["student_model_id"])
            ids["evaluations"] += 1
    con.close()
    return ids


def producing_run(client: MlflowClient, mv):
    """Run that produced a model version: the version's run_id, or the source run of its LoggedModel."""
    if mv.run_id:
        return mv.run_id
    model_id = mv.model_id or mv.source.split("models:/", 1)[1]
    return client.get_logged_model(model_id).source_run_id


def answer(client: MlflowClient, ids: dict):
    """Answer the traceability questions from MLflow alone."""
    out = {}
    exp = {e.name: e.experiment_id for e in client.search_experiments()}

    # Q4: from which teacher was the student derived? -> model version -> source run -> tag
    mv = client.get_model_version("smollm2-360m-student", ids["student_version"])
    src = client.get_run(producing_run(client, mv))
    out["Q4"] = {"answer": src.data.tags.get("teacher_model_id"),
                 "path": "model version -> producing run -> run tag teacher_model_id",
                 "needs": "a tag convention written by the distillation code"}

    # Q5: data and configuration
    out["Q5"] = {"answer": {"params": src.data.params,
                            "inputs": [i.dataset.source for i in src.inputs.dataset_inputs]},
                 "path": "run params and dataset inputs", "needs": "built in"}

    # Q6: which students were derived from teacher T?
    students = client.search_runs([exp["distillation"]],
                                  f"tags.teacher_model_id = '{TEACHER['model_id']}'")
    out["Q6"] = {"answer": [r.data.tags["job_id"] for r in students],
                 "path": "search_runs on the teacher tag", "needs": "the same tag convention"}

    # Q7: which artifact runs in deployment D, and which job produced it?
    dep = client.search_runs([exp["deployments"]])[0]
    name, ver = dep.data.tags["model_version"].split("/")
    dmv = client.get_model_version(name, ver)
    out["Q7"] = {"answer": {"model_version": dep.data.tags["model_version"],
                            "producing_run": producing_run(client, dmv)},
                 "path": "deployment run tag -> model version -> source run",
                 "needs": "deployment logged as a run by custom deployment code"}

    # Q8: where does D run?
    out["Q8"] = {"answer": {k: dep.data.tags.get(k) for k in ("namespace", "deployment_name",
                                                               "deployment_uid", "generate_url")},
                 "path": "deployment run tags",
                 "needs": "custom deployment code that copies the Kubernetes state into tags"}

    # Q9: runtime behaviour, from the metrics linked to the student LoggedModel
    lm_full = client.get_logged_model(ids["student_model_id"])
    sims = [m.value for m in lm_full.metrics if m.key == "similarity_score"]
    out["Q9"] = {"answer": {"n": len(sims), "mean_similarity": sum(sims) / len(sims) if sims else None},
                 "path": "metrics linked to the LoggedModel (MLflow 3)",
                 "needs": "evaluation code that logs metrics with model_id"}

    # Q10: from one evaluation back to the harvested model
    ev = client.search_runs([exp["evaluations"]], max_results=1)[0]
    d_run = client.get_run(ev.data.tags["deployment_run_id"])
    n, v = d_run.data.tags["model_version"].split("/")
    s_run = client.get_run(producing_run(client, client.get_model_version(n, v)))
    t_run = client.get_run(s_run.data.tags["teacher_run_id"])
    out["Q10"] = {"answer": [ev.data.tags["evaluation_id"], d_run.data.tags["deployment_job_id"],
                             s_run.data.tags["job_id"], t_run.data.tags["model_id"],
                             t_run.data.tags["commit_hash"]],
                  "path": "evaluation tag -> deployment run -> model version -> source run -> teacher run",
                  "needs": "four tag conventions; each hop is a separate API call"}

    # Integrity check: MLflow accepts a tag that points to a run that does not exist.
    with mlflow.start_run(experiment_id=exp["evaluations"], run_name="integrity-check") as r:
        mlflow.set_tag("deployment_run_id", "0" * 32)
    try:
        client.get_run("0" * 32)
        dangling = False
    except Exception:
        dangling = True
    out["integrity"] = {"tag_to_missing_run_accepted": dangling}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--db", default="data/model_lake.db")
    p.add_argument("--out", default="experiments/output/mlflow_only")
    a = p.parse_args(argv)

    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    # A separate local store; the platform's own tracking server is not touched.
    uri = f"sqlite:///{(out / 'mlflow.db').resolve()}"
    os.environ.pop("MLFLOW_TRACKING_URI", None)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient(uri, uri)

    ids = replay(Path(a.db), client)
    answers = answer(client, ids)
    report = {"mlflow_version": mlflow.__version__, "ids": ids, "answers": answers}
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    sys.exit(main())
