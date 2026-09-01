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

LOCAL_MAX_NEW_TOKENS = 60


# ============================================================
# HTTP POST
# ============================================================

def post_json(
    url,
    payload,
    timeout=180,
):
    """
    POST JSON and return parsed JSON.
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
# REFERENCE MODEL
# ============================================================

def call_reference_model(
    prompt,
):
    """
    Call the CSC Ollama reference model.

    We explicitly request a concise response so the reference
    answer is comparable to the smaller distilled models.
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
# DEPLOYED MODEL
# ============================================================

def call_deployed_model(
    local_port,
    prompt,
):
    """
    Call a deployed Model Lake model.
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
# MODEL NAME
# ============================================================

def get_model_name(
    model,
):
    """
    Create readable model identifier.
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
# EVALUATE ONCE
# ============================================================

def evaluate_once(
    prompt_index=0,
):
    """
    Run one complete Model Lake evaluation cycle.

    Flow:

        prompt
          |
          +--> CSC reference LLM
          |
          +--> each healthy Kubernetes deployment
                  |
                  +--> repair port-forward if needed
                  |
                  +--> inference
                  |
                  +--> semantic similarity
                  |
                  +--> telemetry
                  |
                  +--> SQLite
    """

    # ========================================================
    # PROMPT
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
    # DISCOVER DEPLOYMENTS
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
    # Do NOT require localhost endpoint_reachable here.
    #
    # A dead port-forward is recoverable.
    #
    # What matters is that Kubernetes itself reports the
    # application Pod Ready.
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
    # REFERENCE RESPONSE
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
    # LOCAL MODELS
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
            # INFERENCE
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
            # SEMANTIC SIMILARITY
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
            # TELEMETRY
            # =================================================

            telemetry = (
                fetch_telemetry(
                    local_port,
                    timeout=5,
                )
                or {}
            )


            # =================================================
            # DATABASE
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


            results.append({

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
            })


        except Exception as exc:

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
            # SAVE FAILURE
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
    # COMPLETE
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