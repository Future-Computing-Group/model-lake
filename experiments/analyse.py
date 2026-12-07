"""
Analyse the runtime-signal experiment.

Run from the project root after both rounds and teacher_answers.py:

    python -m experiments.analyse

Inputs
------
- data/model_lake.db                       evaluation rows
- experiments/output/deployments.json      written by deploy.py
- experiments/output/teacher_answers.json  written by teacher_answers.py
                                           (optional)

Only the evaluation rows of the experiment deployments are used, so
the earlier monitoring in the same database is not mixed in.

What is computed
----------------
For every model:

- similarity to the reference model (Llama 3.2 3B): the value stored
  by the evaluation worker, unchanged;
- similarity to the teacher: each stored answer is compared with the
  teacher answers to the same question, using the same sentence
  embedding model (all-MiniLM-L6-v2) and the same clamped cosine
  similarity as the platform;
- a 95% confidence interval over the questions: each model is first
  averaged per question, and the model mean is the mean of these
  question means, so that every question has the same weight;
- paired differences to the distilled students: for every question
  answered by both models, the difference of their question means,
  with a 95% confidence interval. Because both models answered the
  same questions, differences between questions do not hide
  differences between models;
- median latency and mean memory of the model-server process.

In addition:

- the off-topic floor: similarity of a fixed unrelated answer to the
  reference answers of the experiment;
- the teacher ceiling: mean similarity between different teacher
  answers to the same question, which is the highest similarity to
  the teacher that can be expected given that the teacher samples;
- a consistency check that recomputing the stored similarities with
  the embedding model gives the same values.

Outputs (experiments/output/)
-----------------------------
rows.csv, summary.csv, per_question.csv, paired_differences.csv,
summary.json,
fig-signal.pdf/.png, fig-signal-questions.pdf/.png
"""

import json
import sqlite3

from itertools import (
    combinations,
)

import numpy as np
import pandas as pd

from evaluation.prompts import (
    PROMPTS,
)

from evaluation.similarity import (
    get_similarity_model,
)

from experiments import config


PROMPT_IDS = [
    prompt["id"]
    for prompt in PROMPTS
]

PROMPT_TEXT = {
    prompt["id"]: prompt["text"]
    for prompt in PROMPTS
}

FLOOR_LABEL = "off-topic floor"


# ============================================================
# SIMILARITY (same computation as evaluation/similarity.py)
# ============================================================

def embed(
    texts,
):
    """
    Encode texts into normalized sentence embeddings.
    """

    return get_similarity_model().encode(
        [str(text or "").strip() for text in texts],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )


def clamped_cosine(
    a,
    b,
):
    """
    Cosine similarity of normalized embeddings, clamped to [0, 1]
    as in the platform.
    """

    return float(
        np.clip(
            np.dot(a, b),
            0.0,
            1.0,
        )
    )


# ============================================================
# STATISTICS
# ============================================================

def t_quantile(
    degrees_of_freedom,
):
    """
    0.975 quantile of Student's t distribution.
    """

    try:

        from scipy.stats import t

        return float(
            t.ppf(0.975, degrees_of_freedom)
        )


    except Exception:

        # Normal approximation if SciPy is unavailable.

        return 1.96


def mean_with_ci(
    values,
):
    """
    Mean and 95% confidence interval of a list of values.

    Returns (mean, low, high, n). The interval is None for fewer
    than two values.
    """

    values = np.asarray(
        [v for v in values if v is not None and not np.isnan(v)],
        dtype=float,
    )


    n = len(values)


    if n == 0:

        return None, None, None, 0


    mean = float(values.mean())


    if n < 2:

        return mean, None, None, n


    half_width = (
        t_quantile(n - 1)
        * values.std(ddof=1)
        / np.sqrt(n)
    )


    return mean, mean - half_width, mean + half_width, n


def question_means(
    frame,
    column,
):
    """
    Mean of one column for each question.

    Returns a Series indexed by prompt_id.
    """

    return frame.groupby(
        "prompt_id"
    )[column].mean()


# ============================================================
# LOAD DATA
# ============================================================

def load_deployments():
    """
    Map deployment job identifiers to experiment labels and rounds.
    """

    if not config.DEPLOYMENTS_FILE.exists():

        raise FileNotFoundError(
            f"{config.DEPLOYMENTS_FILE} not found. "
            f"Run experiments.deploy first."
        )


    records = json.loads(
        config.DEPLOYMENTS_FILE.read_text(
            encoding="utf-8"
        )
    )["deployments"]


    return {
        entry["deployment_job_id"]: (
            entry["label"],
            entry["round"],
        )
        for entry in records
    }


def load_rows(
    deployments,
):
    """
    Load the evaluation rows of the experiment deployments.
    """

    placeholders = ",".join(
        "?" for _ in deployments
    )


    with sqlite3.connect(config.DATABASE_PATH) as connection:

        frame = pd.read_sql_query(
            f"""
            SELECT evaluation_id, timestamp, prompt_id,
                   reference_response, deployment_job_id,
                   model_response, similarity_score,
                   model_latency_seconds, telemetry_memory_mb,
                   status, error_message
            FROM evaluation_results
            WHERE deployment_job_id IN ({placeholders})
            """,
            connection,
            params=list(deployments),
        )


    frame["label"] = frame["deployment_job_id"].map(
        lambda job_id: deployments[job_id][0]
    )

    frame["round"] = frame["deployment_job_id"].map(
        lambda job_id: deployments[job_id][1]
    )


    return frame


def load_teacher_answers():
    """
    Load the teacher answers, or None if they were not generated.
    """

    if not config.TEACHER_ANSWERS_FILE.exists():

        print(
            "Teacher answers not found; teacher similarity is "
            "skipped. Run experiments.teacher_answers to add it."
        )

        return None


    return json.loads(
        config.TEACHER_ANSWERS_FILE.read_text(
            encoding="utf-8"
        )
    )


# ============================================================
# ANALYSIS
# ============================================================

def add_teacher_similarity(
    completed,
    teacher,
):
    """
    Add the mean similarity of each answer to the teacher answers.
    """

    teacher_embeddings = {
        prompt_id: embed(samples)
        for prompt_id, samples in teacher["answers"].items()
    }


    answer_embeddings = embed(
        completed["model_response"].tolist()
    )


    completed["similarity_to_teacher"] = [
        float(
            np.mean(
                [
                    clamped_cosine(answer, sample)
                    for sample in teacher_embeddings[prompt_id]
                ]
            )
        )
        for answer, prompt_id in zip(
            answer_embeddings,
            completed["prompt_id"],
        )
    ]


def teacher_reference_points(
    teacher,
    completed,
):
    """
    Teacher ceiling and teacher-to-reference similarity per question.
    """

    ceiling = {}

    teacher_to_reference = {}


    for prompt_id, samples in teacher["answers"].items():

        sample_embeddings = embed(samples)


        ceiling[prompt_id] = float(
            np.mean(
                [
                    clamped_cosine(a, b)
                    for a, b in combinations(sample_embeddings, 2)
                ]
            )
        )


        references = (
            completed.loc[
                completed["prompt_id"] == prompt_id,
                "reference_response",
            ]
            .dropna()
            .unique()
        )


        if len(references):

            reference_embeddings = embed(references)

            teacher_to_reference[prompt_id] = float(
                np.mean(
                    [
                        clamped_cosine(a, b)
                        for a in sample_embeddings
                        for b in reference_embeddings
                    ]
                )
            )


    return ceiling, teacher_to_reference


def off_topic_floor(
    completed,
):
    """
    Similarity of the fixed off-topic answer to the reference answers,
    averaged per question.
    """

    floor_embedding = embed(
        [config.OFF_TOPIC_ANSWER]
    )[0]


    per_question = {}


    for prompt_id in PROMPT_IDS:

        references = (
            completed.loc[
                completed["prompt_id"] == prompt_id,
                "reference_response",
            ]
            .dropna()
            .unique()
        )


        if len(references):

            per_question[prompt_id] = float(
                np.mean(
                    [
                        clamped_cosine(floor_embedding, reference)
                        for reference in embed(references)
                    ]
                )
            )


    return per_question


def consistency_check(
    completed,
    sample_size=30,
):
    """
    Recompute a sample of stored similarities.

    Returns the largest absolute difference, which should be close
    to zero if the analysis uses the same similarity as the platform.
    """

    sample = completed.head(sample_size)


    if sample.empty:

        return None


    references = embed(sample["reference_response"].tolist())

    answers = embed(sample["model_response"].tolist())


    recomputed = [
        clamped_cosine(a, b)
        for a, b in zip(references, answers)
    ]


    return float(
        np.max(
            np.abs(
                np.asarray(recomputed)
                - sample["similarity_score"].to_numpy()
            )
        )
    )


def summarise(
    frame,
    completed,
    has_teacher,
):
    """
    Build one summary row per model.
    """

    rows = []


    for label in config.DISPLAY_ORDER:

        if label == FLOOR_LABEL:

            continue


        model_rows = completed[completed["label"] == label]

        all_rows = frame[frame["label"] == label]


        if all_rows.empty:

            continue


        ref_mean, ref_low, ref_high, questions = mean_with_ci(
            question_means(model_rows, "similarity_score").to_numpy()
        )


        row = {
            "model": label,
            "round": all_rows["round"].iloc[0],
            "completed_rows": len(model_rows),
            "failed_rows": int((all_rows["status"] != "completed").sum()),
            "questions_answered": questions,
            "similarity_to_reference_mean": ref_mean,
            "similarity_to_reference_ci_low": ref_low,
            "similarity_to_reference_ci_high": ref_high,
            "similarity_to_reference_all_rows_mean": (
                float(model_rows["similarity_score"].mean())
                if len(model_rows)
                else None
            ),
            "median_latency_seconds": (
                float(model_rows["model_latency_seconds"].median())
                if len(model_rows)
                else None
            ),
            "mean_memory_mib": (
                float(model_rows["telemetry_memory_mb"].mean())
                if len(model_rows)
                else None
            ),
        }


        if has_teacher:

            t_mean, t_low, t_high, _ = mean_with_ci(
                question_means(
                    model_rows,
                    "similarity_to_teacher",
                ).to_numpy()
            )

            row.update(
                {
                    "similarity_to_teacher_mean": t_mean,
                    "similarity_to_teacher_ci_low": t_low,
                    "similarity_to_teacher_ci_high": t_high,
                }
            )


        rows.append(row)


    return pd.DataFrame(rows)


def paired_differences(
    completed,
    has_teacher,
):
    """
    Compare every model with the distilled student of the same size.

    For each question answered by both models, the question mean of
    the student is subtracted from that of the other model. A negative
    mean difference whose interval lies below zero means that the
    model scored clearly lower than the student.
    """

    comparisons = {
        "student-135m": [
            "base-135m",
            "degraded-135m-mild",
            "degraded-135m-strong",
            "student-360m",
        ],
        "student-360m": [
            "base-360m",
        ],
    }


    metrics = ["similarity_score"]


    if has_teacher:

        metrics.append("similarity_to_teacher")


    rows = []


    for student, others in comparisons.items():

        student_rows = completed[completed["label"] == student]


        if student_rows.empty:

            continue


        for other in others:

            other_rows = completed[completed["label"] == other]


            if other_rows.empty:

                continue


            for metric in metrics:

                difference = (
                    question_means(other_rows, metric)
                    - question_means(student_rows, metric)
                ).dropna()


                mean, low, high, n = mean_with_ci(
                    difference.to_numpy()
                )


                rows.append(
                    {
                        "model": other,
                        "compared_with": student,
                        "metric": (
                            "similarity_to_reference"
                            if metric == "similarity_score"
                            else "similarity_to_teacher"
                        ),
                        "mean_difference": mean,
                        "ci_low": low,
                        "ci_high": high,
                        "questions": n,
                    }
                )


    return pd.DataFrame(rows)


# ============================================================
# FIGURES
# ============================================================

def configure_matplotlib():
    """
    Use a serif font close to the thesis text, so the figures do not
    look different from the document (a comment on Figures 8 and 9).
    """

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Latin Modern Roman",
                "CMU Serif",
                "Computer Modern Roman",
                "DejaVu Serif",
            ],
            "mathtext.fontset": "cm",
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )

    return plt


def plot_signal(
    plt,
    completed,
    floor_mean,
    ceiling_mean,
    has_teacher,
):
    """
    Distribution of the similarity per model: (a) to the reference
    model, (b) to the teacher.
    """

    labels = [
        label
        for label in config.DISPLAY_ORDER
        if label != FLOOR_LABEL
        and label in set(completed["label"])
    ]


    panels = [
        ("similarity_score", "(a) Similarity to the reference model"),
    ]


    if has_teacher:

        panels.append(
            ("similarity_to_teacher", "(b) Similarity to the teacher")
        )


    figure, axes = plt.subplots(
        1,
        len(panels),
        figsize=(6.3, 3.0),
        sharey=True,
        squeeze=False,
    )


    for axis, (column, title) in zip(axes[0], panels):

        data = [
            completed.loc[completed["label"] == label, column].to_numpy()
            for label in labels
        ]


        axis.boxplot(
            data,
            showfliers=True,
            widths=0.55,
            medianprops={"color": "#333333"},
            flierprops={"markersize": 2},
        )


        axis.set_xticks(range(1, len(labels) + 1))

        axis.set_xticklabels(labels, rotation=35, ha="right")

        axis.set_title(title, loc="left")

        axis.set_ylim(0, 1)


        if column == "similarity_score" and floor_mean is not None:

            axis.axhline(
                floor_mean,
                linestyle="--",
                linewidth=0.8,
                color="#888888",
            )

            axis.text(
                len(labels) + 0.4,
                floor_mean,
                "off-topic floor",
                fontsize=7,
                va="bottom",
                ha="right",
                color="#666666",
            )


        if column == "similarity_to_teacher" and ceiling_mean is not None:

            axis.axhline(
                ceiling_mean,
                linestyle=":",
                linewidth=0.8,
                color="#888888",
            )

            axis.text(
                len(labels) + 0.4,
                ceiling_mean,
                "teacher vs. itself",
                fontsize=7,
                va="bottom",
                ha="right",
                color="#666666",
            )


    axes[0][0].set_ylabel("Semantic similarity")

    figure.tight_layout()


    for suffix in ("pdf", "png"):

        figure.savefig(
            config.OUTPUT_DIR / f"fig-signal.{suffix}",
            dpi=300,
            bbox_inches="tight",
        )


    plt.close(figure)


def plot_questions(
    plt,
    per_question,
):
    """
    Mean similarity to the reference model per question and model.
    """

    figure, axis = plt.subplots(
        figsize=(6.3, 3.0)
    )


    x = np.arange(len(PROMPT_IDS))


    for label in config.DISPLAY_ORDER:

        if label not in per_question.columns:

            continue


        axis.plot(
            x,
            per_question[label].reindex(PROMPT_IDS).to_numpy(),
            marker="o",
            markersize=3,
            linewidth=0.9,
            linestyle="--" if label == FLOOR_LABEL else "-",
            label=label,
        )


    # With sixty questions, every fifth question is labelled.

    axis.set_xticks(x[::5])

    axis.set_xticklabels(
        [f"Q{i + 1}" for i in range(0, len(PROMPT_IDS), 5)]
    )

    axis.set_ylabel("Similarity to the reference model")

    axis.set_ylim(0, 1)

    axis.legend(
        ncol=2,
        frameon=False,
        loc="lower left",
    )

    figure.tight_layout()


    for suffix in ("pdf", "png"):

        figure.savefig(
            config.OUTPUT_DIR / f"fig-signal-questions.{suffix}",
            dpi=300,
            bbox_inches="tight",
        )


    plt.close(figure)


# ============================================================
# MAIN
# ============================================================

def main():

    config.OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    deployments = load_deployments()

    frame = load_rows(deployments)


    completed = frame[
        (frame["status"] == "completed")
        & frame["similarity_score"].notna()
    ].copy()


    if completed.empty:

        raise RuntimeError(
            "No completed evaluation rows were found for the "
            "experiment deployments."
        )


    teacher = load_teacher_answers()

    has_teacher = teacher is not None


    ceiling = {}

    teacher_to_reference = {}


    if has_teacher:

        add_teacher_similarity(completed, teacher)

        ceiling, teacher_to_reference = teacher_reference_points(
            teacher,
            completed,
        )


    floor = off_topic_floor(completed)


    # --------------------------------------------------------
    # Tables
    # --------------------------------------------------------

    summary = summarise(frame, completed, has_teacher)

    summary.to_csv(
        config.OUTPUT_DIR / "summary.csv",
        index=False,
    )


    differences = paired_differences(completed, has_teacher)

    differences.to_csv(
        config.OUTPUT_DIR / "paired_differences.csv",
        index=False,
    )


    per_question = completed.pivot_table(
        index="prompt_id",
        columns="label",
        values="similarity_score",
        aggfunc="mean",
    )

    per_question[FLOOR_LABEL] = pd.Series(floor)

    per_question.insert(
        0,
        "question",
        [PROMPT_TEXT.get(i, i) for i in per_question.index],
    )

    per_question.to_csv(
        config.OUTPUT_DIR / "per_question.csv"
    )


    completed.drop(
        columns=["reference_response"],
    ).to_csv(
        config.OUTPUT_DIR / "rows.csv",
        index=False,
    )


    floor_mean = (
        float(np.mean(list(floor.values())))
        if floor
        else None
    )

    ceiling_mean = (
        float(np.mean(list(ceiling.values())))
        if ceiling
        else None
    )


    report = {
        "experiment_rows": int(len(frame)),
        "completed_rows": int(len(completed)),
        "failed_rows": int((frame["status"] != "completed").sum()),
        "first_row": frame["timestamp"].min(),
        "last_row": frame["timestamp"].max(),
        "off_topic_floor_mean": floor_mean,
        "off_topic_floor_per_question": floor,
        "teacher_ceiling_mean": ceiling_mean,
        "teacher_ceiling_per_question": ceiling,
        "teacher_to_reference_mean": (
            float(np.mean(list(teacher_to_reference.values())))
            if teacher_to_reference
            else None
        ),
        "teacher_to_reference_per_question": teacher_to_reference,
        "teacher_revision": (
            teacher.get("teacher_revision")
            if has_teacher
            else None
        ),
        "max_difference_recomputed_vs_stored_similarity": (
            consistency_check(completed)
        ),
        "models": summary.to_dict(orient="records"),
        "paired_differences": differences.to_dict(orient="records"),
    }


    (config.OUTPUT_DIR / "summary.json").write_text(
        json.dumps(
            report,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


    # --------------------------------------------------------
    # Figures
    # --------------------------------------------------------

    plt = configure_matplotlib()

    plot_signal(
        plt,
        completed,
        floor_mean,
        ceiling_mean,
        has_teacher,
    )

    plot_questions(
        plt,
        per_question.drop(columns=["question"]),
    )


    # --------------------------------------------------------
    # Console summary
    # --------------------------------------------------------

    pd.set_option("display.width", 160)

    print(
        summary[
            [
                column
                for column in (
                    "model",
                    "completed_rows",
                    "failed_rows",
                    "questions_answered",
                    "similarity_to_reference_mean",
                    "similarity_to_reference_ci_low",
                    "similarity_to_reference_ci_high",
                    "similarity_to_teacher_mean",
                    "median_latency_seconds",
                )
                if column in summary.columns
            ]
        ].round(3).to_string(index=False)
    )

    if not differences.empty:

        print("\nPaired differences to the students (per question):")

        print(differences.round(3).to_string(index=False))


    print(f"\nOff-topic floor: {floor_mean}")

    print(f"Teacher ceiling: {ceiling_mean}")

    print(
        f"Consistency check (should be ~0): "
        f"{report['max_difference_recomputed_vs_stored_similarity']}"
    )

    print(f"\nAll outputs are in {config.OUTPUT_DIR}")


if __name__ == "__main__":

    main()
