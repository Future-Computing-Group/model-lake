"""
Core continuous-evaluation logic for deployed Model Lake models.

This module performs one complete comparative evaluation cycle.

For every cycle:

1. Select one prompt from the evaluation prompt bank.
2. Discover currently deployed Model Lake models.
3. Keep only deployments whose Kubernetes Pods are ready.
4. Send the prompt to the configured reference LLM.
5. For each deployed model:
       - verify or repair its local Kubernetes port-forward,
       - send the same evaluation prompt,
       - measure inference latency,
       - calculate semantic similarity to the reference answer,
       - retrieve runtime telemetry,
       - store the complete result in SQLite.
6. Store failed evaluations as well so failures remain visible in
   the evaluation history.

The reference model is accessed through Ollama, while deployed Model
Lake models expose their own `/generate` endpoint through Kubernetes
port forwarding.

Semantic similarity is used as a comparative quality signal rather
than task-specific accuracy.
"""

import json
import time
import urllib.request

from evaluation.database import (
    save_evaluation_result,
)

from evaluation.prompts import (
    get_prompt,
)

from evaluation.similarity import (
    calculate_semantic_similarity,
)

from deployment.runtime import (
    ensure_port_forward,
    fetch_telemetry,
    get_deployed_models_runtime,
)

from utils import (
    get_env,
)


# ============================================================
# REFERENCE MODEL CONFIGURATION
# ============================================================
#
# The reference LLM is accessed through Ollama. In the current
# prototype this is Llama 3.2 unless overridden through .env.
# ============================================================

REFERENCE_OLLAMA_URL = (
    get_env(
        "OLLAMA_URL",
        "http://localhost:11435",
    )
)


REFERENCE_MODEL = (
    get_env(
        "OLLAMA_MODEL",
        "llama3.2:3b",
    )
)


# ============================================================
# GENERATION SETTINGS
# ============================================================
#
# Both the reference and deployed models are asked for concise
# answers. Limiting output length makes latency and semantic
# comparison more consistent across differently sized models.
# ============================================================

LOCAL_MAX_NEW_TOKENS = 60


# ============================================================
# HTTP POST HELPER
# ============================================================

def post_json(
    url,
    payload,
    timeout=180,
):
    """
    Send an HTTP POST request containing JSON and return JSON.

    This helper is used for both reference-model inference and
    deployed-model inference.

    Parameters
    ----------
    url:
        Target HTTP endpoint.

    payload:
        JSON-serializable request body.

    timeout:
        Maximum number of seconds to wait for the request.

    Returns
    -------
    dict
        Parsed JSON response.
    """

    body = json.dumps(
        payload
    ).encode(
        "utf-8"
    )


    request = urllib.request.Request(

        url,

        data=body,

        headers={
            "Content-Type":
                "application/json"
        },

        method="POST",
    )


    with urllib.request.urlopen(
        request,
        timeout=timeout,
    ) as response:

        raw = (
            response
            .read()
            .decode(
                "utf-8"
            )
        )


    return json.loads(
        raw
    )


# ============================================================
# REFERENCE MODEL INFERENCE
# ============================================================

def call_reference_model(
    prompt,
):
    """
    Generate a reference answer using the configured Ollama LLM.

    The original evaluation question is wrapped with an instruction
    requesting a short response. This makes comparison with smaller
    distilled models more meaningful and reduces unnecessary
    generation time.

    Returns
    -------
    tuple[str, float]
        Generated response and measured inference latency in seconds.
    """

    url = (
        REFERENCE_OLLAMA_URL
        .rstrip("/")
        + "/api/chat"
    )


    evaluation_prompt = (

        "Answer the following question clearly and "
        "concisely in no more than 2 or 3 sentences.\n\n"

        f"Question: {prompt}"
    )


    payload = {

        "model":
            REFERENCE_MODEL,

        "messages": [
            {
                "role":
                    "user",

                "content":
                    evaluation_prompt,
            }
        ],

        "stream":
            False,

        "options": {

            "temperature":
                0,

            "seed":
                42,

            "num_predict":
                LOCAL_MAX_NEW_TOKENS,
        },
    }


    started = (
        time.perf_counter()
    )


    response = (
        post_json(
            url=url,
            payload=payload,
            timeout=180,
        )
    )


    latency = (
        time.perf_counter()
        - started
    )


    message = (
        response.get(
            "message"
        )
        or {}
    )


    text = (
        message.get(
            "content"
        )
        or ""
    )


    return (
        text.strip(),
        latency,
    )


# ============================================================
# DEPLOYED MODEL INFERENCE
# ============================================================

def call_deployed_model(
    local_port,
    prompt,
):
    """
    Send an evaluation request to a deployed Model Lake model.

    The deployment module exposes the model through a local
    Kubernetes port-forward. Each inference server implements the
    `/generate` endpoint.

    Parameters
    ----------
    local_port:
        Local forwarded port associated with the deployment.

    prompt:
        Evaluation question from the prompt bank.

    Returns
    -------
    tuple[str, float]
        Generated model response and measured inference latency.
    """

    url = (
        f"http://127.0.0.1:"
        f"{int(local_port)}/generate"
    )


    evaluation_prompt = (

        "Answer the following question clearly and "
        "concisely in no more than 2 or 3 sentences.\n\n"

        f"Question: {prompt}"
    )


    payload = {

        "text":
            evaluation_prompt,

        "max_new_tokens":
            LOCAL_MAX_NEW_TOKENS,
    }


    started = (
        time.perf_counter()
    )


    response = (
        post_json(
            url=url,
            payload=payload,
            timeout=180,
        )
    )


    latency = (
        time.perf_counter()
        - started
    )


    text = (
        response.get(
            "response"
        )
        or ""
    )


    return (
        text.strip(),
        latency,
    )


# ============================================================
# MODEL DISPLAY NAME
# ============================================================

def get_model_name(
    model,
):
    """
    Derive a readable model identifier from deployment metadata.

    The final directory name of the model artifact is preferred.
    When no artifact path is available, the Kubernetes deployment
    name is used instead.
    """

    artifact_path = (
        model.get(
            "artifact_path"
        )
        or ""
    )


    if artifact_path:

        return (
            artifact_path
            .rstrip("/")
            .split("/")[-1]
        )


    return (
        model.get(
            "deployment_name"
        )
        or "unknown-model"
    )


# ============================================================
# RUN ONE EVALUATION CYCLE
# ============================================================

def evaluate_once(
    prompt_index=0,
):
    """
    Run one complete Model Lake evaluation cycle.

    Workflow
    --------
        Prompt
          │
          ├──> Reference Ollama LLM
          │         ↓
          │    Reference answer
          │
          └──> Each Kubernetes-ready deployed model
                    │
                    ├── Ensure/repair port-forward
                    ├── Run inference
                    ├── Measure latency
                    ├── Compare semantic similarity
                    ├── Retrieve runtime telemetry
                    └── Store evaluation in SQLite

    Parameters
    ----------
    prompt_index:
        Index used to select the current evaluation prompt. Circular
        indexing is handled by `get_prompt`.

    Returns
    -------
    list[dict]
        Summary of successfully completed model evaluations.

    Notes
    -----
    Deployment eligibility is based on Kubernetes Pod readiness.
    Local endpoint reachability is deliberately not used as the
    initial requirement because a failed localhost connection may
    simply mean that the port-forward process has stopped. The
    evaluator can repair that condition automatically.
    """

    # ========================================================
    # SELECT EVALUATION PROMPT
    # ========================================================

    prompt = (
        get_prompt(
            prompt_index
        )
    )


    prompt_id = (
        prompt[
            "id"
        ]
    )


    prompt_category = (
        prompt.get(
            "category"
        )
    )


    prompt_text = (
        prompt[
            "text"
        ]
    )


    print(
        "\n"
        + "=" * 70,
        flush=True,
    )


    print(
        "MODEL LAKE CONTINUOUS EVALUATION",
        flush=True,
    )


    print(
        "=" * 70,
        flush=True,
    )


    print(
        f"Prompt ID: "
        f"{prompt_id}",
        flush=True,
    )


    print(
        f"Prompt: "
        f"{prompt_text}",
        flush=True,
    )


    # ========================================================
    # DISCOVER ACTIVE DEPLOYMENTS
    # ========================================================
    #
    # Deployment runtime information is retrieved from the
    # deployment subsystem rather than directly querying the
    # dashboard.
    # ========================================================

    deployed_models = (
        get_deployed_models_runtime(
            limit=100
        )
    )


    # ========================================================
    # SELECT KUBERNETES-READY MODELS
    # ========================================================
    #
    # A deployment qualifies for evaluation when:
    #
    # - Kubernetes reports its Pod as ready,
    # - a Service is available,
    # - and a local port has been assigned.
    #
    # We intentionally do not require the localhost endpoint to
    # already be reachable because the evaluator can recover a
    # dead port-forward automatically.
    # ========================================================

    candidate_models = [

        model

        for model in deployed_models

        if (
            model.get(
                "pod_ready"
            )

            and model.get(
                "service_name"
            )

            and model.get(
                "local_port"
            )
        )
    ]


    print(
        f"Kubernetes-ready Model Lake models: "
        f"{len(candidate_models)}",
        flush=True,
    )


    if not candidate_models:

        print(
            "No Kubernetes-ready deployed models. "
            "Skipping evaluation cycle.",
            flush=True,
        )

        return []


    # ========================================================
    # GENERATE REFERENCE RESPONSE
    # ========================================================
    #
    # The reference answer is generated once per prompt and reused
    # when evaluating all currently deployed candidate models.
    # ========================================================

    print(
        "\nCalling reference CSC model...",
        flush=True,
    )


    reference_response, reference_latency = (
        call_reference_model(
            prompt_text
        )
    )


    print(
        f"Reference model: "
        f"{REFERENCE_MODEL}",
        flush=True,
    )


    print(
        f"Reference latency: "
        f"{reference_latency:.3f}s",
        flush=True,
    )


    print(
        "Reference response:",
        flush=True,
    )


    print(
        reference_response,
        flush=True,
    )


    # ========================================================
    # EVALUATE EACH DEPLOYED MODEL
    # ========================================================

    results = []


    for model in candidate_models:

        deployment_job_id = (
            model.get(
                "job_id"
            )
        )


        deployment_name = (
            model.get(
                "deployment_name"
            )
        )


        local_port = int(
            model[
                "local_port"
            ]
        )


        model_name = (
            get_model_name(
                model
            )
        )


        print(
            "\n"
            + "-" * 70,
            flush=True,
        )


        print(
            f"Evaluating: "
            f"{model_name}",
            flush=True,
        )


        print(
            f"Deployment: "
            f"{deployment_name}",
            flush=True,
        )


        print(
            f"Configured port: "
            f"{local_port}",
            flush=True,
        )


        try:

            # =================================================
            # ENSURE LOCAL CONNECTIVITY
            # =================================================
            #
            # Port forwarding may terminate independently of the
            # Kubernetes Pod. The runtime helper checks the current
            # connection and starts a replacement port-forward when
            # necessary.
            # =================================================

            connection = (
                ensure_port_forward(
                    model
                )
            )


            if connection[
                "restarted"
            ]:

                print(
                    "Port-forward was automatically "
                    "recovered.",
                    flush=True,
                )


            else:

                print(
                    "Existing port-forward is healthy.",
                    flush=True,
                )


            # =================================================
            # DEPLOYED MODEL INFERENCE
            # =================================================

            model_response, model_latency = (
                call_deployed_model(
                    local_port=(
                        local_port
                    ),
                    prompt=(
                        prompt_text
                    ),
                )
            )


            print(
                f"Model latency: "
                f"{model_latency:.3f}s",
                flush=True,
            )


            print(
                "Model response:",
                flush=True,
            )


            print(
                model_response,
                flush=True,
            )


            # =================================================
            # SEMANTIC RESPONSE COMPARISON
            # =================================================
            #
            # Similarity is calculated between the deployed-model
            # answer and the previously generated reference answer.
            # =================================================

            similarity_score = (
                calculate_semantic_similarity(
                    reference_text=(
                        reference_response
                    ),
                    candidate_text=(
                        model_response
                    ),
                )
            )


            print(
                f"Semantic similarity: "
                f"{similarity_score:.4f}",
                flush=True,
            )


            # =================================================
            # RUNTIME TELEMETRY
            # ========================================================
            #
            # Retrieve operational information exposed by the
            # deployed model's `/telemetry` endpoint.
            # =================================================

            telemetry = (
                fetch_telemetry(
                    local_port,
                    timeout=5,
                )
                or {}
            )


            # =================================================
            # PERSIST SUCCESSFUL EVALUATION
            # =================================================

            evaluation_id = (
                save_evaluation_result(
                    prompt_id=(
                        prompt_id
                    ),
                    prompt_category=(
                        prompt_category
                    ),
                    prompt_text=(
                        prompt_text
                    ),
                    reference_model=(
                        REFERENCE_MODEL
                    ),
                    reference_response=(
                        reference_response
                    ),
                    reference_latency_seconds=(
                        reference_latency
                    ),
                    deployment_job_id=(
                        deployment_job_id
                    ),
                    deployment_name=(
                        deployment_name
                    ),
                    model_name=(
                        model_name
                    ),
                    model_response=(
                        model_response
                    ),
                    similarity_score=(
                        similarity_score
                    ),
                    model_latency_seconds=(
                        model_latency
                    ),
                    telemetry=(
                        telemetry
                    ),
                    local_port=(
                        local_port
                    ),
                    status=(
                        "completed"
                    ),
                    error_message=None,
                )
            )


            results.append(
                {
                    "evaluation_id":
                        evaluation_id,

                    "deployment_job_id":
                        deployment_job_id,

                    "deployment_name":
                        deployment_name,

                    "model_name":
                        model_name,

                    "prompt_id":
                        prompt_id,

                    "similarity_score":
                        similarity_score,

                    "model_latency_seconds":
                        model_latency,
                }
            )


        except Exception as exc:

            # -------------------------------------------------
            # A failure for one deployed model should not stop
            # evaluation of the remaining models.
            # -------------------------------------------------

            error_message = (
                f"{type(exc).__name__}: "
                f"{exc}"
            )


            print(
                f"Evaluation failed: "
                f"{error_message}",
                flush=True,
            )


            # =================================================
            # PERSIST FAILED EVALUATION
            # =================================================
            #
            # Failures are stored as first-class evaluation
            # records so operational instability remains visible
            # in historical monitoring.
            # =================================================

            save_evaluation_result(
                prompt_id=(
                    prompt_id
                ),
                prompt_category=(
                    prompt_category
                ),
                prompt_text=(
                    prompt_text
                ),
                reference_model=(
                    REFERENCE_MODEL
                ),
                reference_response=(
                    reference_response
                ),
                reference_latency_seconds=(
                    reference_latency
                ),
                deployment_job_id=(
                    deployment_job_id
                ),
                deployment_name=(
                    deployment_name
                ),
                model_name=(
                    model_name
                ),
                model_response=None,
                similarity_score=None,
                model_latency_seconds=None,
                telemetry={},
                local_port=(
                    local_port
                ),
                status=(
                    "failed"
                ),
                error_message=(
                    error_message
                ),
            )


    # ========================================================
    # COMPLETE CYCLE
    # ========================================================

    print(
        "\n"
        + "=" * 70,
        flush=True,
    )


    print(
        "EVALUATION CYCLE COMPLETE",
        flush=True,
    )


    print(
        "=" * 70,
        flush=True,
    )


    return results