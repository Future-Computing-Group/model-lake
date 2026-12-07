# Records behind Chapter 4

Exported with `python -m experiments.export_records` from the platform's SQLite
database and, for `catalog_runs.csv`, from its MLflow catalog.

| File | Content |
|------|---------|
| distillation_jobs.csv | One row per distillation job: teacher, student base model, configuration, training summary |
| deployment_jobs.csv | One row per deployment: the distillation job it serves and its Kubernetes identifiers |
| evaluation_results.csv | One row per evaluation: prompt, reference and model answers, similarity, latency and telemetry |
| catalog_runs.csv | Tags and parameters of the harvested models in the catalog |
| mlflow_only/report.json | Answers of the MLflow-only baseline (Section 4.5 of the thesis) |
| ../experiments/output/ | Rows, summaries and figures of the controlled experiment (Section 4.4) |

Local process IDs were removed. Paths refer to the development machine. The model
weights are not included; harvested models can be retrieved from the Hugging Face
Hub with the identifiers and revisions in these records.
