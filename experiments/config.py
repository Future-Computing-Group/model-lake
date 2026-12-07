"""
Settings shared by the runtime-signal experiment.

Purpose of the experiment
-------------------------
In the monitoring reported in the thesis, every deployed student had
a mean similarity to the reference model between 0.84 and 0.87. That
result cannot tell whether the students really behave alike or
whether the similarity score is unable to tell models apart.

The experiment therefore evaluates, with the unchanged evaluation
worker, models whose behaviour is known in advance:

- two distilled students (the same artifacts as D2 and D4),
- the two student base models without distillation,
- the 135M student with two levels of deliberately damaged weights,
- a fixed off-topic answer as a floor (computed offline),
- the teacher, as a second reference (generated offline).

A useful monitoring signal must give clearly lower values to the
damaged models and to the off-topic answer.

The models are evaluated in two rounds of three deployments, because
the single Minikube node became overloaded with four deployments in
the earlier monitoring.

Every round runs one evaluation cycle per question of the bank, so
each model answers every question once, with the same reference
answer as the other models of its round.
"""

from evaluation.prompts import (
    PROMPTS,
)

from utils import (
    PROJECT_ROOT,
)


# ============================================================
# PATHS
# ============================================================

DISTILLED_MODELS_DIR = (
    PROJECT_ROOT
    / "distilled_models"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "output"
)

# Written by deploy.py: maps each experiment label to the
# deployment jobs that served it.
DEPLOYMENTS_FILE = (
    OUTPUT_DIR
    / "deployments.json"
)

# Written by teacher_answers.py.
TEACHER_ANSWERS_FILE = (
    OUTPUT_DIR
    / "teacher_answers.json"
)

DATABASE_PATH = (
    PROJECT_ROOT
    / "data"
    / "model_lake.db"
)


# ============================================================
# EXISTING STUDENT ARTIFACTS
# ============================================================
#
# These are the artifacts behind the deployments reported in the
# thesis (Table 10):
#   D2/D3 -> SmolLM2-135M, 20 examples, 1 epoch
#   D4    -> SmolLM2-360M, 10 examples, 1 epoch
# ============================================================

STUDENT_135M_JOB = "distill_20260901_071303_6ec404"

STUDENT_360M_JOB = "distill_20260831_111314_813ea6"


# ============================================================
# BASE MODELS
# ============================================================

BASE_135M_MODEL = "HuggingFaceTB/SmolLM2-135M"

BASE_360M_MODEL = "HuggingFaceTB/SmolLM2-360M"


# ============================================================
# DAMAGED MODELS
# ============================================================
#
# Gaussian noise is added to the MLP weights of every transformer
# layer of the 135M student. The noise standard deviation is a
# fraction of the standard deviation of each weight matrix.
#
# A first run on 2026-12-04 used 0.3 and 1.0. Both levels destroyed
# the model completely: the answers were no longer language, and the
# similarity to the reference fell to about 0.05 and 0.01. Such a
# model is trivially detected, so the levels were lowered to test
# whether the score also detects a model that still writes text but
# answers worse:
#   0.05 -> mild damage
#   0.15 -> stronger damage
# A fixed seed makes the damaged weights reproducible.
# ============================================================

DAMAGE_LEVELS = {
    "degraded-135m-mild": 0.05,
    "degraded-135m-strong": 0.15,
}

DAMAGE_SEED = 1234

# Names of the MLP projection layers in SmolLM2 (Llama architecture).
DAMAGED_LAYER_NAMES = (
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


# ============================================================
# EXPERIMENT MODELS AND ROUNDS
# ============================================================
#
# label -> folder name under distilled_models/
#
# Folder names use lowercase letters, digits and hyphens so that the
# Kubernetes resource names derived from them stay readable.
# ============================================================

MODELS = {
    "student-135m": STUDENT_135M_JOB,
    "degraded-135m-mild": "experiment-degraded-135m-mild",
    "degraded-135m-strong": "experiment-degraded-135m-strong",
    "base-135m": "experiment-base-smollm2-135m",
    "base-360m": "experiment-base-smollm2-360m",
    "student-360m": STUDENT_360M_JOB,
}

ROUNDS = {
    "A": [
        "student-135m",
        "degraded-135m-mild",
        "degraded-135m-strong",
    ],
    "B": [
        "base-135m",
        "base-360m",
        "student-360m",
    ],
}

# Order used in tables and figures.
DISPLAY_ORDER = [
    "student-135m",
    "base-135m",
    "student-360m",
    "base-360m",
    "degraded-135m-mild",
    "degraded-135m-strong",
    "off-topic floor",
]

# Evaluation cycles per round. The worker asks one question per
# cycle, so one cycle per question of the bank (60) means that every
# model of a round answers every question exactly once.
CYCLES_PER_ROUND = len(PROMPTS)


# ============================================================
# OFF-TOPIC FLOOR
# ============================================================
#
# A fixed answer that is unrelated to every question. Its similarity
# to the reference answers shows how low the score can go for a
# fluent but irrelevant answer.
# ============================================================

OFF_TOPIC_ANSWER = (
    "The recipe needs two cups of flour, one egg and a pinch of "
    "salt, and the dough should rest for an hour before baking."
)


# ============================================================
# TEACHER AS A SECOND REFERENCE
# ============================================================

TEACHER_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# Several answers per question, because the teacher samples.
TEACHER_SAMPLES_PER_QUESTION = 5

TEACHER_SEED = 42


# ============================================================
# GENERATION SETTINGS
# ============================================================
#
# These copy the settings used for the deployed students, so that the
# teacher answers and the sample answers printed by prepare_models.py
# are produced in the same way as the answers stored by the
# evaluation worker:
#   - prompt wrapper: evaluation/evaluator.py (call_deployed_model)
#   - sampling:       deployment/deployer.py (model server /generate)
#   - token limit:    evaluation/evaluator.py (LOCAL_MAX_NEW_TOKENS)
# ============================================================

MAX_NEW_TOKENS = 60

TEMPERATURE = 0.6

TOP_P = 0.9

REPETITION_PENALTY = 1.1


def wrap_question(
    question: str,
) -> str:
    """
    Wrap a question exactly as the evaluation worker does.
    """

    return (
        "Answer the following question clearly and "
        "concisely in no more than 2 or 3 sentences.\n\n"
        f"Question: {question}"
    )


def student_prompt(
    text: str,
) -> str:
    """
    Apply the instruction format used by the student model server.
    """

    return (
        "### Instruction:\n"
        f"{text}\n\n"
        "### Response:\n"
    )
