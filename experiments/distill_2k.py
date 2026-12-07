"""
A distillation at a scale that can change the student (supervisor review, item 8).

The students reported in the thesis were trained on 10 or 20 teacher answers,
which demonstrates the lifecycle but cannot show that knowledge was
transferred. This script runs one larger distillation with the platform's own
pipeline and measures whether it changed the student.

Run from the project root, with MLflow, the Ollama tunnel and Minikube running
(Terminals 1-3 of the README):

    python -m experiments.distill_2k

The steps run one after another, and a finished step is skipped when the
command is started again:

    1. distill   2,000 prompts of trl-lib/ultrafeedback-prompt, TinyLlama
                 teacher, SmolLM2-135M student, 3 epochs. The job is created
                 in SQLite and run with `python -m distillation.worker`,
                 exactly as the dashboard does, so it gets the normal
                 records, including the pinned revisions of item 6.
    2. heldout   200 prompts of the same set that were NOT used in training.
                 The teacher answers each prompt twice. The student base
                 model and the distilled student answer with the settings of
                 the model server. Measured:
                   - similarity of each answer to the teacher answers
                     (all-MiniLM-L6-v2, as in the platform),
                   - per-token loss (NLL) of the teacher answer under each
                     model, in the training format,
                   - the similarity between the two teacher answers, as the
                     highest value that can be expected.
    3. monitor   Deploys the distilled student and the base model
                 (experiment-base-smollm2-135m) and runs one evaluation cycle
                 per question of the bank (60), as in the earlier rounds.
    4. analyse   Compares the two deployed models question by question,
                 against the reference model and against the teacher.

Results are written to experiments/output_2k/. The earlier experiment in
experiments/output/ is not changed.

Options:
    --from-step N    start at step N (1-4)
    --held-out N     number of held-out prompts (default 200)
"""

import argparse
import gc
import json
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import sqlite3
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from distillation.database import create_distillation_job, get_distillation_job
from distillation.dataset_builder import _build_one_training_example
from distillation.models import DistillationConfig
from distillation.teacher_generator import build_teacher_input, load_teacher_prompts
from experiments import config
from utils import PROJECT_ROOT

# ============================================================
# SETTINGS
# ============================================================

TEACHER_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
STUDENT_MODEL = "HuggingFaceTB/SmolLM2-135M"
NUM_SAMPLES = 2000
EPOCHS = 3
HELD_OUT = 200

# The base model is deployed from the folder that prepare_models.py creates.
BASE_ARTIFACT = "experiment-base-smollm2-135m"

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "output_2k"
STATE_FILE = OUTPUT_DIR / "state.json"

# Generation settings of the model server (deployment/deployer.py), so that the
# offline comparison sees the students exactly as the monitoring does.
SERVER_SETTINGS = dict(do_sample=True, temperature=0.6, top_p=0.9, repetition_penalty=1.1)
# Teacher settings of the distillation job (DistillationConfig defaults).
TEACHER_SETTINGS = dict(do_sample=True, temperature=0.7, top_p=0.9)
MAX_NEW_TOKENS = 128

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


# ============================================================
# STATE
# ============================================================

def load_state():
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {}


def save_state(state):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def banner(text):
    print("\n" + "=" * 70 + f"\n{datetime.now():%H:%M:%S}  {text}\n" + "=" * 70, flush=True)


def free_gpu():
    """Release GPU memory after the caller has deleted its model references."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# STEP 1: DISTILLATION
# ============================================================

def step_distill(state):
    job_id = state.get("distillation_job_id")
    if job_id:
        job = get_distillation_job(job_id)
        if job and job.get("status") == "completed":
            print(f"Distillation {job_id} is already completed.")
            return
        print(f"Earlier job {job_id} did not complete; a new job is created.")

    cfg = DistillationConfig(
        teacher_model=TEACHER_MODEL,
        student_model=STUDENT_MODEL,
        num_samples=NUM_SAMPLES,
        epochs=EPOCHS,
    )
    job_id = create_distillation_job(cfg)
    state["distillation_job_id"] = job_id
    save_state(state)
    print(f"Created distillation job {job_id}; its log is logs/distillation/{job_id}.log")

    # The same worker that the dashboard starts.
    subprocess.run([sys.executable, "-m", "distillation.worker", job_id], cwd=str(PROJECT_ROOT))
    job = get_distillation_job(job_id)
    if not job or job.get("status") != "completed":
        raise RuntimeError(f"Distillation {job_id} ended with status "
                           f"'{job.get('status') if job else 'missing'}'. See its log.")
    print(f"Distillation {job_id} completed.")


# ============================================================
# STEP 2: HELD-OUT COMPARISON
# ============================================================

def clean_response(text):
    """Same cleaning as the model server: cut at the next instruction block."""
    markers = ["\n### Instruction:", "\n### Question:", "\n### Response:",
               "\n### Explanation:", "\n## Question", "\n## Response"]
    cut = min([p for p in (text.find(m) for m in markers) if p != -1], default=len(text))
    return text[:cut].strip()


def load_model(model_id_or_path, revision=None):
    tok = AutoTokenizer.from_pretrained(model_id_or_path, revision=revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id_or_path, revision=revision, torch_dtype=DTYPE).to(DEVICE).eval()
    return tok, model


def generate(tok, model, text, settings, seed):
    torch.manual_seed(seed)
    enc = tok(text, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tok.pad_token_id,
                             eos_token_id=tok.eos_token_id, **settings)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def response_nll(tok, model, instruction, response, job):
    """Mean per-token loss of the teacher answer, in the training format."""
    ex = _build_one_training_example(tok, instruction, response, job["max_prompt_tokens"],
                                     job["max_train_length"])
    if ex is None:
        return None
    batch = {k: torch.tensor([v], device=DEVICE) for k, v in ex.items()}
    with torch.inference_mode():
        return float(model(**batch).loss)


def heldout_prompts(job, revisions, n):
    """
    The pipeline shuffles all prompts with the job seed and uses the first
    `num_samples`. The prompts that follow in the same order were not used.
    """
    prompts = load_teacher_prompts(
        num_samples=job["num_samples"] + n + 100,
        seed=job["seed"],
        dataset_revision=revisions.get("prompt_dataset_revision"),
    )
    used = set(prompts[: job["num_samples"]])
    held = [p for p in prompts[job["num_samples"]:] if p not in used]
    return held[:n]


def step_heldout(state, n):
    from experiments.analyse import clamped_cosine, embed, mean_with_ci

    job = get_distillation_job(state["distillation_job_id"])
    # The platform's database layer may return the summary already parsed.
    summary = job.get("training_summary") or {}
    if isinstance(summary, str):
        summary = json.loads(summary)
    revisions = summary.get("revisions") or {}
    prompts = heldout_prompts(job, revisions, n)
    print(f"{len(prompts)} held-out prompts (revisions: {revisions or 'not recorded'})")

    # ---- teacher: two answers per prompt --------------------------------
    tok, model = load_model(job["teacher_model"], revisions.get("teacher_revision"))
    teacher = []
    for i, p in enumerate(prompts, 1):
        text = build_teacher_input(tok, p)
        teacher.append([generate(tok, model, text, TEACHER_SETTINGS, seed=10_000 + 2 * i + s)
                        for s in (0, 1)])
        if i % 20 == 0:
            print(f"  teacher {i}/{len(prompts)}", flush=True)
    del model, tok
    free_gpu()

    # ---- base model and distilled student ------------------------------
    candidates = {
        "base": (job["student_model"], revisions.get("student_revision")),
        "distilled": (job["artifact_path"], None),
    }
    answers, nll = {}, {}
    for label, (source, revision) in candidates.items():
        tok, model = load_model(source, revision)
        answers[label], nll[label] = [], []
        for i, p in enumerate(prompts, 1):
            text = f"### Instruction:\n{p}\n\n### Response:\n"
            answers[label].append(clean_response(generate(tok, model, text, SERVER_SETTINGS, seed=20_000 + i)))
            nll[label].append(response_nll(tok, model, p, teacher[i - 1][0], job))
            if i % 50 == 0:
                print(f"  {label} {i}/{len(prompts)}", flush=True)
        del model, tok
        free_gpu()

    # ---- similarity to the teacher --------------------------------------
    t0 = embed([t[0] for t in teacher])
    t1 = embed([t[1] for t in teacher])
    rows = []
    emb = {label: embed(answers[label]) for label in answers}
    for i, p in enumerate(prompts):
        row = {"prompt": p,
               "teacher_vs_teacher": clamped_cosine(t0[i], t1[i])}
        for label in answers:
            row[f"{label}_similarity_to_teacher"] = float(np.mean(
                [clamped_cosine(emb[label][i], t0[i]), clamped_cosine(emb[label][i], t1[i])]))
            row[f"{label}_nll"] = nll[label][i]
            row[f"{label}_words"] = len(answers[label][i].split())
        row["teacher_words"] = len(teacher[i][0].split())
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT_DIR / "heldout_per_prompt.csv", index=False)
    (OUTPUT_DIR / "heldout_answers.json").write_text(json.dumps(
        {"prompts": prompts, "teacher": teacher, **answers}, indent=2), encoding="utf-8")

    def describe(values):
        m, lo, hi, k = mean_with_ci(values)
        return {"mean": m, "ci_low": lo, "ci_high": hi, "n": k}

    diff_sim = frame["distilled_similarity_to_teacher"] - frame["base_similarity_to_teacher"]
    valid = frame.dropna(subset=["base_nll", "distilled_nll"])
    diff_nll = valid["distilled_nll"] - valid["base_nll"]
    result = {
        "distillation_job_id": job["job_id"],
        "held_out_prompts": len(prompts),
        "similarity_to_teacher": {
            "base": describe(frame["base_similarity_to_teacher"]),
            "distilled": describe(frame["distilled_similarity_to_teacher"]),
            "teacher_vs_teacher": describe(frame["teacher_vs_teacher"]),
            "difference_distilled_minus_base": describe(diff_sim),
            "prompts_where_distilled_higher": int((diff_sim > 0).sum()),
        },
        "teacher_answer_nll": {
            "base": describe(valid["base_nll"]),
            "distilled": describe(valid["distilled_nll"]),
            "difference_distilled_minus_base": describe(diff_nll),
            "base_perplexity": float(np.exp(valid["base_nll"].mean())),
            "distilled_perplexity": float(np.exp(valid["distilled_nll"].mean())),
            "prompts_where_distilled_lower": int((diff_nll < 0).sum()),
        },
        "mean_words": {k: float(frame[f"{k}_words"].mean()) for k in ("teacher", "base", "distilled")},
    }
    (OUTPUT_DIR / "heldout_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


# ============================================================
# STEP 3: DEPLOYMENT AND MONITORING
# ============================================================

def step_monitor(state):
    from deployment import DeploymentConfig, create_deployment_job, get_deployment_job
    from experiments.deploy import check_minikube_context, scale_all_to_zero
    from experiments.run_all import check_reference_model

    check_reference_model()
    check_minikube_context()
    if not (config.DISTILLED_MODELS_DIR / BASE_ARTIFACT / "config.json").exists():
        subprocess.run([sys.executable, "-m", "experiments.prepare_models"],
                       cwd=str(PROJECT_ROOT), check=True)
    scale_all_to_zero()

    job_id = state["distillation_job_id"]
    targets = {
        "student-135m-2k": (str(config.DISTILLED_MODELS_DIR / job_id), job_id),
        "base-135m": (str(config.DISTILLED_MODELS_DIR / BASE_ARTIFACT), "experiment:base-135m"),
    }
    state["deployments"] = {}
    for label, (artifact, reference) in targets.items():
        dep_id = create_deployment_job(DeploymentConfig(artifact_path=artifact,
                                                        distillation_job_id=reference))
        print(f"\nDeploying {label} as job {dep_id} (this can take several minutes)...")
        subprocess.run([sys.executable, "-m", "deployment.worker", dep_id], cwd=str(PROJECT_ROOT))
        job = get_deployment_job(dep_id)
        if not job or job.get("status") != "completed":
            raise RuntimeError(f"Deployment of {label} failed; see logs/deployment/{dep_id}.log")
        state["deployments"][dep_id] = label
        save_state(state)

    cycles = config.CYCLES_PER_ROUND
    print(f"\nEvaluating both models for {cycles} cycles...")
    result = subprocess.run([sys.executable, "-m", "evaluation.worker", "--cycles", str(cycles)],
                            cwd=str(PROJECT_ROOT))
    scale_all_to_zero()
    if result.returncode != 0:
        raise RuntimeError("The evaluation worker failed.")


# ============================================================
# STEP 4: ANALYSIS OF THE MONITORING
# ============================================================

def step_analyse(state):
    from experiments.analyse import add_teacher_similarity, mean_with_ci, question_means

    deployments = state["deployments"]
    marks = ",".join("?" for _ in deployments)
    with sqlite3.connect(config.DATABASE_PATH) as con:
        rows = pd.read_sql_query(
            f"SELECT evaluation_id, prompt_id, deployment_job_id, model_response, "
            f"similarity_score, model_latency_seconds, status FROM evaluation_results "
            f"WHERE deployment_job_id IN ({marks})", con, params=list(deployments))
    rows["label"] = rows["deployment_job_id"].map(deployments)
    done = rows[(rows["status"] == "completed") & rows["similarity_score"].notna()].copy()

    metrics = ["similarity_score"]
    if config.TEACHER_ANSWERS_FILE.exists():
        teacher = json.loads(config.TEACHER_ANSWERS_FILE.read_text(encoding="utf-8"))
        done = done[done["prompt_id"].isin(teacher["answers"])].copy()
        add_teacher_similarity(done, teacher)
        metrics.append("similarity_to_teacher")
    done.to_csv(OUTPUT_DIR / "monitor_rows.csv", index=False)

    summary = {"rows": len(rows), "completed": len(done), "models": {}, "paired": {}}
    for label in deployments.values():
        part = done[done["label"] == label]
        summary["models"][label] = {
            m: dict(zip(("mean", "ci_low", "ci_high", "n"), mean_with_ci(question_means(part, m))))
            for m in metrics + ["model_latency_seconds"]}
    student = done[done["label"] == "student-135m-2k"]
    base = done[done["label"] == "base-135m"]
    for m in metrics:
        d = (question_means(student, m) - question_means(base, m)).dropna()
        mean, lo, hi, n = mean_with_ci(d.to_numpy())
        summary["paired"][m] = {"student_minus_base": mean, "ci_low": lo, "ci_high": hi,
                                "questions": n, "student_higher": int((d > 0).sum())}
    (OUTPUT_DIR / "monitor_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Item 8: a 2,000-prompt distillation.")
    parser.add_argument("--from-step", type=int, default=1)
    parser.add_argument("--held-out", type=int, default=HELD_OUT)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    state = load_state()
    started = time.time()
    steps = [
        ("Distil 2,000 prompts (teacher answers, then training)", lambda: step_distill(state)),
        ("Compare base and distilled student on held-out prompts", lambda: step_heldout(state, args.held_out)),
        ("Deploy both models and run the monitoring", lambda: step_monitor(state)),
        ("Analyse the monitoring", lambda: step_analyse(state)),
    ]
    for number, (name, run) in enumerate(steps, 1):
        if number < args.from_step:
            continue
        banner(f"Step {number}/4: {name}")
        try:
            run()
        except Exception as exc:
            print(f"\nStep {number} failed: {exc}\nAfter fixing the problem, continue with:\n"
                  f"    python -m experiments.distill_2k --from-step {number}", flush=True)
            sys.exit(1)
    banner(f"Finished in {(time.time() - started) / 3600:.1f} h. Results: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
