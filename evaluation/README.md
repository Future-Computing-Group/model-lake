# Evaluation Module

## 1. Purpose

The Evaluation module continuously measures the behaviour and runtime characteristics of deployed Model Lake models.

Each deployed model is compared against a configured reference LLM using the same evaluation prompt.

The module records:

- reference-model response,
- deployed-model response,
- semantic similarity,
- reference latency,
- deployed-model latency,
- CPU utilization,
- memory usage,
- request count,
- error count,
- uptime,
- and evaluation failures.

Evaluation history is stored in SQLite and used by the performance dashboard.

---

## 2. Important Terminology

The current evaluation mechanism produces a:

```text
semantic similarity score
```

It should not be called model accuracy.

The score measures how similar a deployed model's response is to the selected reference model response.

It does not independently determine whether either response is factually correct.

---

## 3. High-Level Workflow

```text
Evaluation Prompt
        │
        ├─────────────► Reference LLM
        │                    │
        │                    ▼
        │              Reference Response
        │
        └─────────────► Deployed Model
                             │
                             ▼
                       Model Response
                             │
             ┌───────────────┴───────────────┐
             │                               │
             ▼                               ▼
      Semantic Similarity                Telemetry
             │                               │
             └───────────────┬───────────────┘
                             ▼
                           SQLite
                             │
                             ▼
                   Performance Dashboard
```

---

## 4. Files

```text
evaluation/
├── __init__.py
├── prompts.py
├── similarity.py
├── database.py
├── evaluator.py
└── worker.py
```

### `prompts.py`

Defines the rotating evaluation prompt bank.

### `similarity.py`

Calculates semantic similarity between two responses.

### `database.py`

Stores historical evaluation results.

### `evaluator.py`

Runs one complete evaluation cycle.

### `worker.py`

Runs evaluation continuously at a fixed interval.

---

## 5. Prompt Bank

The current prompt bank contains ten short technical questions covering areas such as:

- machine learning,
- artificial intelligence,
- cloud computing,
- model optimization,
- software,
- and databases.

Examples include:

```text
What is machine learning?
What is overfitting?
What is cloud computing?
What is transfer learning?
Why is model compression useful?
```

Each prompt contains:

```text
id
category
text
```

---

## 6. Circular Prompt Selection

The worker rotates through the prompts using circular indexing.

Example with ten prompts:

```text
0  → Prompt 1
1  → Prompt 2
...
9  → Prompt 10
10 → Prompt 1
```

This allows the evaluation worker to continue indefinitely.

---

## 7. Reference Model

The reference model is accessed through Ollama.

Configuration is read from:

```env
OLLAMA_URL=http://localhost:11435
OLLAMA_MODEL=llama3.2:3b
```

The current default reference model is:

```text
llama3.2:3b
```

---

## 8. Reference Prompt Formatting

The evaluator wraps the selected question with an instruction requesting a concise answer.

Conceptually:

```text
Answer the following question clearly and concisely
in no more than 2 or 3 sentences.

Question: <evaluation prompt>
```

This helps make reference answers and smaller deployed-model answers more comparable.

---

## 9. Reference Generation Settings

The reference generation uses deterministic settings:

```text
temperature = 0
seed = 42
```

Maximum generation length is currently:

```text
60 new tokens
```

Reference inference latency is measured using a high-resolution timer.

---

## 10. Discovering Deployed Models

The evaluator asks the deployment runtime for available deployed models.

It then selects candidates where:

```text
pod_ready = true
service_name exists
local_port exists
```

The local HTTP endpoint is not required to already be reachable.

This is intentional because the port-forward can be repaired automatically.

---

## 11. Kubernetes Readiness vs Local Connectivity

A deployment can be healthy inside Kubernetes even if its local port-forward process has stopped.

Therefore:

```text
Pod Ready
   │
   ▼
Port-Forward Healthy?
   │
 ┌─┴─┐
 │   │
Yes  No
 │   │
 │   ▼
 │ Restart Port-Forward
 │   │
 └─┬─┘
   ▼
Inference
```

This distinction prevents an otherwise healthy model from being excluded simply because the local tunnel stopped.

---

## 12. Port-Forward Recovery

Before inference, the evaluator calls the deployment runtime's port-forward recovery function.

The runtime either:

- confirms that the existing port-forward is healthy,
- or automatically creates a replacement.

This makes continuous evaluation more resilient to local forwarding failures.

---

## 13. Deployed Model Inference

Deployed models are accessed through:

```text
http://127.0.0.1:<local_port>/generate
```

The same evaluation question and concise-answer instruction used for the reference model are passed to the deployed model.

The evaluator records inference latency separately for every deployment.

---

## 14. Semantic Similarity

The reference response and deployed-model response are encoded using:

```text
sentence-transformers/all-MiniLM-L6-v2
```

The process is:

```text
Reference Response
       ↓
Sentence Embedding
       │
       │ cosine similarity
       │
Candidate Embedding
       ↑
Deployed Response
```

---

## 15. Similarity Model Loading

The sentence-transformer model is loaded lazily.

That means it is not loaded when the evaluation package is first imported.

It is loaded only when semantic similarity is calculated for the first time.

After loading, the same model instance is reused.

A thread lock prevents multiple threads from simultaneously initializing duplicate model instances.

---

## 16. Similarity Range

Cosine similarity can mathematically be negative.

For easier dashboard interpretation, the result is clamped to:

```text
0.0 ≤ similarity ≤ 1.0
```

A higher value means the candidate response is more semantically similar to the reference response.

---

## 17. Important Limitation of Semantic Similarity

A high score does not guarantee factual correctness.

For example:

```text
Reference: incorrect answer
Candidate: similar incorrect answer
```

could still produce high semantic similarity.

Therefore, the metric should be described as:

```text
comparative semantic similarity
```

rather than:

```text
accuracy
```

---

## 18. Runtime Telemetry

After inference, the evaluator retrieves runtime telemetry from the deployed model.

Stored telemetry includes:

```text
uptime_seconds
total_requests
total_errors
last_inference_duration_seconds
process_cpu_percent
last_generation_cpu_percent
process_memory_rss_mib
```

The CPU and memory figures describe the model-server process, not the whole container. `process_cpu_percent` is sampled over 0.1 s when the telemetry endpoint is called, usually between generations, and `last_generation_cpu_percent` is the average CPU utilization during the most recent generation, computed from the CPU time of the process. Both are given in percent of one core and can exceed 100%. `process_memory_rss_mib` is the resident set size in MiB.

Servers deployed before these fields were renamed report the first and last figures as `container_cpu_percent` and `container_memory_rss_mb`. The evaluation worker and the dashboard read both names.

In the `evaluation_results` table, the process CPU and memory are stored in the existing columns `telemetry_cpu_percent` and `telemetry_memory_mb` (the memory is in MiB despite the column name, which is kept so that earlier rows and analyses remain valid). The generation CPU is stored in `telemetry_generation_cpu_percent`, a column that is added automatically to existing databases; rows written before the change have no value in it.

The information allows the evaluation history to combine response-level and runtime-level observations.

---

## 19. Evaluation Database

Evaluation results are stored in:

```text
data/model_lake.db
```

Table:

```text
evaluation_results
```

Each record contains information such as:

```text
evaluation_id
timestamp
prompt_id
prompt_category
prompt_text
reference_model
reference_response
reference_latency_seconds
deployment_job_id
deployment_name
model_name
model_response
similarity_score
model_latency_seconds
telemetry values
local_port
status
error_message
```

---

## 20. Evaluation IDs

Each evaluation gets a unique identifier:

```text
eval_<UTC timestamp>_<random suffix>
```

Example:

```text
eval_20260908_101530_a1b2c3d4
```

---

## 21. SQLite Concurrency

The database uses:

```text
PRAGMA journal_mode=WAL;
```

This allows the evaluation worker to write results while the Streamlit dashboard reads evaluation history.

---

## 22. Evaluation Cycle

One execution of `evaluate_once()` performs:

```text
1. Select prompt
2. Discover deployments
3. Select Kubernetes-ready models
4. Call reference model once
5. For each deployed model:
       a. ensure port-forward
       b. call model
       c. measure latency
       d. calculate semantic similarity
       e. fetch telemetry
       f. save result
6. Return successful evaluation summaries
```

---

## 23. Reference Reuse

The reference model is called once per evaluation prompt.

If five deployed models are available:

```text
Reference Model → called once
Model A         → compared
Model B         → compared
Model C         → compared
Model D         → compared
Model E         → compared
```

The same reference response is reused for all candidates in that evaluation cycle.

This reduces unnecessary reference-model inference.

---

## 24. Failure Isolation

A failure while evaluating one deployment does not stop evaluation of the others.

Example:

```text
Model A → completed
Model B → failed
Model C → completed
```

The failed evaluation is still written to SQLite.

This preserves operational failure history.

---

## 25. Failed Evaluation Records

When a model evaluation fails, the system stores:

```text
status = failed
error_message = <exception>
```

Response, similarity, and model latency may be empty.

Storing failures rather than silently ignoring them helps reveal unstable deployments.

---

## 26. Continuous Evaluation Worker

The evaluation worker runs independently of Streamlit.

Current target interval:

```text
45 seconds
```

The worker repeatedly calls:

```text
evaluate_once()
```

with the next prompt.

---

## 27. Interval Calculation

The target interval includes the evaluation processing time.

For example:

```text
Target interval = 45 seconds
Evaluation time = 12 seconds
Remaining sleep = 33 seconds
```

The worker therefore does not necessarily wait another full 45 seconds after an evaluation completes.

---

## 28. Graceful Shutdown

The worker handles:

```text
SIGINT
SIGTERM
```

This allows clean shutdown through:

- Ctrl+C,
- or operating-system/process termination.

---

## 29. Responsive Sleeping

The worker does not sleep for the complete wait interval in one operation.

Instead, it sleeps in short increments of at most one second.

This allows shutdown signals to be handled quickly.

---

## 30. Interaction with Deployment

The Evaluation module depends on the Deployment module for:

- deployed-model discovery,
- Kubernetes readiness,
- port-forward recovery,
- local inference access,
- and telemetry retrieval.

Conceptually:

```text
Deployment Runtime
      │
      ├── model status
      ├── local port
      ├── port-forward
      └── telemetry
             │
             ▼
         Evaluation
```

---

## 31. Interaction with Dashboard

The evaluation worker writes results to SQLite.

The dashboard reads this historical information to show:

- semantic-similarity trends,
- inference-latency history,
- CPU utilization,
- memory utilization,
- and detailed evaluation records.

The dashboard does not need to run the evaluation itself.

---

## 32. Complete Architecture

```text
evaluation/worker.py
        │
        │ every ~45 seconds
        ▼
evaluation/evaluator.py
        │
        ├────► prompts.py
        │
        ├────► Reference Ollama Model
        │
        ├────► Deployment Runtime
        │          │
        │          ├── ensure port-forward
        │          ├── inference
        │          └── telemetry
        │
        ├────► similarity.py
        │
        └────► database.py
                    │
                    ▼
             model_lake.db
                    │
                    ▼
          Performance Dashboard
```

---

## 33. Outputs

For every evaluation, the system can persist:

### Quality-related information

```text
reference response
model response
semantic similarity
```

### Performance information

```text
reference latency
model latency
```

### Runtime information

```text
CPU
memory
requests
errors
uptime
```

### Lifecycle information

```text
deployment job
deployment name
model name
timestamp
status
errors
```

---

## 34. Limitations and Future Improvements

The current evaluation framework is intentionally lightweight.

Possible future extensions include:

- factuality evaluation,
- task-specific benchmarks,
- ground-truth datasets,
- human evaluation,
- BLEU/ROUGE/BERTScore where appropriate,
- multiple reference models,
- prompt difficulty categories,
- statistical aggregation,
- hardware-normalized latency measurements,
- quality/resource trade-off scoring,
- and automated deployment decisions based on evaluation history.