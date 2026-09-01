import json
import re

import mlflow
import requests

from utils import (
    PROJECT_ROOT,
    get_env,
    setup_mlflow,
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
    Model Lake recommendation engine.

    Stage 1:
        Dataset -> recommended ML pipeline

    Stage 2:
        MLflow Model Lake catalog -> matching models

    Stage 3:
        Rank matching candidate models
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
    # LOAD TASK REGISTRY
    # ========================================================

    def _load_registry(
        self,
    ):
        """
        Load harvested pipeline types from the local
        Model Lake registry.
        """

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
    # BUILD CLASSIFICATION PROMPT
    # ========================================================

    def build_prompt(
        self,
        data_fingerprint,
    ):
        """
        Build a strict dataset-to-task classification prompt.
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
        Extract a JSON object from the LLM response.
        """

        if not raw_response:

            raise ValueError(
                "The LLM returned an empty response."
            )


        # ----------------------------------------------------
        # First attempt: response is already valid JSON
        # ----------------------------------------------------

        try:

            return json.loads(
                raw_response
            )

        except json.JSONDecodeError:

            pass


        # ----------------------------------------------------
        # Fallback: extract JSON object from surrounding text
        # ----------------------------------------------------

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
    # TASK RECOMMENDATION
    # ========================================================

    def get_task_recommendation(
        self,
        data_fingerprint,
    ):
        """
        Determine the single best Model Lake pipeline for
        the supplied dataset.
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
            # VALIDATE PIPELINE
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


    # ========================================================
    # FIND MATCHING MODELS
    # ========================================================

    def find_matching_models(
        self,
        pipeline,
        limit=5,
    ):
        """
        Search the MLflow-backed Model Lake catalog for
        harvested models matching the selected pipeline.

        Models are ranked by:
            1. downloads
            2. likes
        """

        if not pipeline:

            return []


        if pipeline == "None":

            return []


        # ----------------------------------------------------
        # Normalize requested limit
        # ----------------------------------------------------

        try:

            limit = int(
                limit
            )

        except Exception:

            limit = 5


        limit = max(
            1,
            limit,
        )


        # ----------------------------------------------------
        # Initialize MLflow
        # ----------------------------------------------------

        setup_mlflow()


        client = (
            mlflow.tracking.MlflowClient()
        )


        experiments = (
            client.search_experiments()
        )


        candidates = []


        # ====================================================
        # SEARCH ALL MLFLOW EXPERIMENTS
        # ====================================================

        for experiment in experiments:

            try:

                runs = (
                    client.search_runs(

                        experiment_ids=[
                            experiment.experiment_id
                        ],

                        filter_string=(
                            "tags.source = 'huggingface'"
                        ),

                        max_results=5000,
                    )
                )

            except Exception:

                continue


            # =================================================
            # INSPECT RUNS
            # =================================================

            for run in runs:

                tags = (
                    run.data.tags
                    or {}
                )


                run_pipeline = (
                    tags.get(
                        "pipeline"
                    )
                    or ""
                )


                # ------------------------------------------------
                # Pipeline must match exactly
                # ------------------------------------------------

                if run_pipeline != pipeline:

                    continue


                model_id = (
                    tags.get(
                        "model_id"
                    )
                )


                if not model_id:

                    continue


                # =============================================
                # DOWNLOADS
                # =============================================

                downloads = 0.0


                try:

                    downloads = float(

                        run.data.metrics.get(
                            "downloads"
                        )

                        or tags.get(
                            "downloads"
                        )

                        or 0
                    )

                except Exception:

                    downloads = 0.0


                # =============================================
                # LIKES
                # =============================================

                likes = 0.0


                try:

                    likes = float(

                        run.data.metrics.get(
                            "likes"
                        )

                        or 0
                    )

                except Exception:

                    likes = 0.0


                # =============================================
                # ADD CANDIDATE
                # =============================================

                candidates.append(
                    {

                        "model_id":
                            model_id,

                        "pipeline":
                            run_pipeline,

                        "license":
                            (
                                tags.get(
                                    "license"
                                )
                                or "unknown"
                            ),

                        "downloads":
                            downloads,

                        "likes":
                            likes,

                        "metadata_url":
                            tags.get(
                                "metadata_url"
                            ),

                        "lineage_url":
                            tags.get(
                                "lineage_url"
                            ),

                        "mlflow_run_id":
                            run.info.run_id,

                        "experiment_id":
                            run.info.experiment_id,
                    }
                )


        # ====================================================
        # REMOVE DUPLICATES
        # ====================================================

        unique_candidates = {}


        for candidate in candidates:

            model_id = (
                candidate[
                    "model_id"
                ]
            )


            existing = (
                unique_candidates.get(
                    model_id
                )
            )


            if existing is None:

                unique_candidates[
                    model_id
                ] = candidate

                continue


            # ------------------------------------------------
            # Keep the version with the larger download count
            # ------------------------------------------------

            if (
                candidate.get(
                    "downloads",
                    0,
                )
                >
                existing.get(
                    "downloads",
                    0,
                )
            ):

                unique_candidates[
                    model_id
                ] = candidate


        candidates = list(
            unique_candidates.values()
        )


        # ====================================================
        # RANK CANDIDATES
        # ====================================================

        candidates.sort(

            key=lambda item: (

                item.get(
                    "downloads",
                    0,
                ),

                item.get(
                    "likes",
                    0,
                ),
            ),

            reverse=True,
        )


        # ====================================================
        # RETURN EXACT REQUESTED LIMIT
        # ====================================================

        return candidates[
            :limit
        ]


    # ========================================================
    # COMPLETE RECOMMENDATION
    # ========================================================

    def get_recommendation(
        self,
        data_fingerprint,
        model_limit=5,
    ):
        """
        Complete Model Lake recommendation workflow.

        1. Analyze dataset
        2. Identify pipeline
        3. Search Model Lake catalog
        4. Return ranked candidate models
        """

        # ====================================================
        # TASK CLASSIFICATION
        # ====================================================

        task_result = (
            self.get_task_recommendation(
                data_fingerprint
            )
        )


        task_category = (
            task_result.get(
                "task_category"
            )
        )


        # ====================================================
        # FAILED CLASSIFICATION
        # ====================================================

        if (
            not task_category
            or task_category == "None"
        ):

            task_result[
                "recommended_models"
            ] = []

            task_result[
                "candidate_limit"
            ] = int(
                model_limit
            )

            return task_result


        # ====================================================
        # FIND MODELS
        # ====================================================

        try:

            recommended_models = (
                self.find_matching_models(

                    pipeline=(
                        task_category
                    ),

                    limit=(
                        model_limit
                    ),
                )
            )


        except Exception as exc:

            recommended_models = []


            task_result[
                "model_search_error"
            ] = (

                f"{type(exc).__name__}: "
                f"{exc}"
            )


        task_result[
            "recommended_models"
        ] = recommended_models


        task_result[
            "candidate_limit"
        ] = int(
            model_limit
        )


        return task_result