import json
import re

import requests

from utils import (
    PROJECT_ROOT,
    get_env,
)


# ============================================================
# CONFIGURATION
# ============================================================

REGISTRY_PATH = (
    PROJECT_ROOT
    / "data"
    / "registry.json"
)


OLLAMA_URL = (
    get_env(
        "OLLAMA_URL",
        "http://localhost:11435",
    )
)


OLLAMA_MODEL = (
    get_env(
        "OLLAMA_MODEL",
        "llama3.2:3b",
    )
)


# ============================================================
# DEFAULT TASKS
# ============================================================
#
# Used only when registry.json is unavailable or empty.
#
# The normal source remains data/registry.json, which is
# populated by the Hugging Face harvester.
# ============================================================

DEFAULT_TASKS = [

    "text-generation",
    "text2text-generation",
    "text-classification",
    "token-classification",
    "question-answering",
    "summarization",
    "feature-extraction",
    "fill-mask",
    "image-classification",
    "object-detection",
    "image-segmentation",
    "automatic-speech-recognition",
    "audio-classification",
]


# ============================================================
# MODEL RECOMMENDER
# ============================================================

class ModelRecommender:
    """
    Use the Model Lake agentic backbone to identify the
    machine-learning task most appropriate for a dataset.
    """

    def __init__(
        self,
        registry_file=REGISTRY_PATH,
    ):

        self.registry_file = (
            registry_file
        )

        self.registry = (
            self._load_registry()
        )


    # ========================================================
    # LOAD REGISTRY
    # ========================================================

    def _load_registry(
        self,
    ):

        try:

            if not self.registry_file.exists():

                return DEFAULT_TASKS.copy()


            with open(
                self.registry_file,
                "r",
                encoding="utf-8",
            ) as file:

                registry = (
                    json.load(
                        file
                    )
                )


            if not isinstance(
                registry,
                list,
            ):

                return DEFAULT_TASKS.copy()


            registry = [

                str(
                    task
                )

                for task in registry

                if task
            ]


            if not registry:

                return DEFAULT_TASKS.copy()


            return sorted(
                set(
                    registry
                )
            )


        except Exception:

            return DEFAULT_TASKS.copy()


    # ========================================================
    # BUILD PROMPT
    # ========================================================

    def build_prompt(
        self,
        data_fingerprint,
    ):
        """
        Build strict task-classification prompt.
        """

        return f"""
You are the Model Lake task recommendation engine.

Your job is to inspect a structured dataset fingerprint and
identify the ONE machine-learning task that best matches the
data.

Dataset fingerprint:
{json.dumps(data_fingerprint, indent=2, default=str)}

Available Model Lake task categories:
{json.dumps(self.registry, indent=2)}

Rules:

1. Select exactly ONE task from the available task categories.
2. Do not invent a task that is not in the list.
3. Base the decision only on the dataset structure,
   column types, column names, and sample values.
4. Keep the reason short and technically meaningful.
5. Return ONLY valid JSON.
6. Do not include Markdown.
7. Do not include code fences.
8. Do not include conversational text.

Return exactly this structure:

{{
    "task_category": "text-classification",
    "reason": "The dataset contains textual inputs together with a categorical target label."
}}
""".strip()


    # ========================================================
    # EXTRACT JSON
    # ========================================================

    def _extract_json(
        self,
        raw_response,
    ):
        """
        Extract first complete JSON object from model output.
        """

        if not raw_response:

            raise ValueError(
                "The LLM returned an empty response."
            )


        # First try exact JSON.
        try:

            return json.loads(
                raw_response
            )

        except json.JSONDecodeError:

            pass


        # Fall back to extracting JSON braces.
        match = re.search(
            r"\{.*\}",
            raw_response,
            re.DOTALL,
        )


        if not match:

            raise ValueError(
                "The LLM response contained no JSON object."
            )


        return json.loads(
            match.group(
                0
            )
        )


    # ========================================================
    # RECOMMEND
    # ========================================================

    def get_recommendation(
        self,
        data_fingerprint,
    ):
        """
        Ask the current Model Lake Ollama backbone to
        classify the dataset.
        """

        prompt = (
            self.build_prompt(
                data_fingerprint
            )
        )


        try:

            url = (
                OLLAMA_URL.rstrip("/")
                + "/api/generate"
            )


            response = requests.post(

                url,

                json={

                    "model":
                        OLLAMA_MODEL,

                    "prompt":
                        prompt,

                    "stream":
                        False,

                    "options": {

                        "temperature":
                            0,

                        "seed":
                            42,
                    },
                },

                timeout=180,
            )


            response.raise_for_status()


            payload = (
                response.json()
            )


            raw_response = (
                payload.get(
                    "response",
                    ""
                )
                .strip()
            )


            result = (
                self._extract_json(
                    raw_response
                )
            )


            task_category = (
                result.get(
                    "task_category"
                )
            )


            reason = (
                result.get(
                    "reason"
                )
            )


            # =================================================
            # VALIDATE TASK
            # =================================================

            if task_category not in self.registry:

                return {

                    "task_category":
                        "None",

                    "reason":
                        (
                            "The recommendation engine "
                            "returned a task that is not "
                            "currently registered in "
                            "Model Lake."
                        ),

                    "raw_response":
                        raw_response,
                }


            return {

                "task_category":
                    task_category,

                "reason":
                    (
                        reason
                        or "No explanation returned."
                    ),

                "reference_model":
                    OLLAMA_MODEL,

                "available_tasks":
                    self.registry,
            }


        except Exception as exc:

            return {

                "task_category":
                    "None",

                "reason":
                    (
                        f"Recommendation failed: "
                        f"{type(exc).__name__}: "
                        f"{exc}"
                    ),
            }