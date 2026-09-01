import json
from dataclasses import asdict

import mlflow

from huggingface_hub import (
    HfApi,
    login,
)

from huggingface_hub.errors import (
    GatedRepoError,
)

from utils import (
    PROJECT_ROOT,
    get_hf_token,
    setup_mlflow,
    save_json_to_allas,
    get_allas_object_url,
    make_safe_model_name,
)


# ============================================================
# HARVESTER CONFIGURATION
# ============================================================

DEFAULT_CATEGORIES = [
    "text-generation",
]

DEFAULT_MODELS_PER_CATEGORY = 10

DEFAULT_SORT_BY = "downloads"

METADATA_PREFIX = "metadata"
LINEAGE_PREFIX = "lineage"


# ============================================================
# SUPPORTED CATEGORIES
# ============================================================

HARVEST_CATEGORIES = {

    "Text Generation":
        "text-generation",

    "Text2Text Generation":
        "text2text-generation",

    "Summarization":
        "summarization",

    "Question Answering":
        "question-answering",

    "Text Classification":
        "text-classification",

    "Token Classification":
        "token-classification",

    "Fill Mask":
        "fill-mask",

    "Feature Extraction":
        "feature-extraction",

    "Image Classification":
        "image-classification",

    "Object Detection":
        "object-detection",

    "Image Segmentation":
        "image-segmentation",

    "Automatic Speech Recognition":
        "automatic-speech-recognition",

    "Audio Classification":
        "audio-classification",
}


# ============================================================
# SORT OPTIONS
# ============================================================

HARVEST_SORT_OPTIONS = {

    "Downloads":
        "downloads",

    "Likes":
        "likes",

    "Recently Updated":
        "lastModified",
}


# ============================================================
# LOCAL DATA
# ============================================================

DATA_DIR = (
    PROJECT_ROOT
    / "data"
)

DATA_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

REGISTRY_FILE = (
    DATA_DIR
    / "registry.json"
)


# ============================================================
# HUGGING FACE CLIENT
# ============================================================

api = HfApi()


# ============================================================
# INITIALIZATION
# ============================================================

def initialize_harvester():
    """
    Initialize Hugging Face authentication and MLflow.
    """

    # --------------------------------------------------------
    # Hugging Face
    # --------------------------------------------------------

    hf_token = (
        get_hf_token()
    )

    if hf_token:

        try:

            login(
                token=hf_token,
                add_to_git_credential=False,
            )

            print(
                "HF_TOKEN successfully loaded.",
                flush=True,
            )

        except Exception as exc:

            print(
                f"Warning: Hugging Face login failed: "
                f"{exc}",
                flush=True,
            )

    else:

        print(
            "Warning: HF_TOKEN not found. "
            "Only public Hugging Face resources "
            "may be accessible.",
            flush=True,
        )


    # --------------------------------------------------------
    # MLflow
    # --------------------------------------------------------

    mlflow_info = (
        setup_mlflow()
    )

    print(
        f"MLflow tracking URI: "
        f"{mlflow_info['tracking_uri']}",
        flush=True,
    )

    print(
        f"MLflow experiment: "
        f"{mlflow_info['experiment_name']}",
        flush=True,
    )


# ============================================================
# LOCAL CAPABILITY REGISTRY
# ============================================================

def update_registry(
    pipeline_tag: str | None,
):
    """
    Store newly discovered Hugging Face pipeline types locally.
    """

    if not pipeline_tag:

        return


    registry = []


    if REGISTRY_FILE.exists():

        try:

            with open(
                REGISTRY_FILE,
                "r",
                encoding="utf-8",
            ) as file:

                registry = (
                    json.load(
                        file
                    )
                )

        except (
            json.JSONDecodeError,
            OSError,
        ):

            registry = []


    if pipeline_tag in registry:

        return


    registry.append(
        pipeline_tag
    )

    registry.sort()


    with open(
        REGISTRY_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            registry,
            file,
            indent=4,
        )


    print(
        f"Registry updated: "
        f"added capability -> {pipeline_tag}",
        flush=True,
    )


# ============================================================
# EXISTING MODEL INDEX
# ============================================================

def get_indexed_model_ids():
    """
    Return Hugging Face model IDs already indexed in MLflow.

    This allows the dashboard harvester to skip models that
    have already been processed.
    """

    try:

        setup_mlflow()


        experiment = (
            mlflow.get_experiment_by_name(
                mlflow.get_experiment(
                    mlflow.active_run().info.experiment_id
                ).name
            )
            if mlflow.active_run()
            else None
        )


    except Exception:

        experiment = None


    try:

        client = (
            mlflow.tracking.MlflowClient()
        )


        experiments = (
            client.search_experiments()
        )


        indexed_models = set()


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


                for run in runs:

                    model_id = (
                        run.data.tags.get(
                            "model_id"
                        )
                    )

                    if model_id:

                        indexed_models.add(
                            model_id
                        )


            except Exception:

                continue


        return indexed_models


    except Exception as exc:

        print(
            f"Warning: could not load existing MLflow "
            f"model IDs: {exc}",
            flush=True,
        )

        return set()


# ============================================================
# MODEL LINEAGE
# ============================================================

def fetch_model_lineage(
    model_id: str,
):
    """
    Fetch complete Hugging Face repository commit history.
    """

    try:

        history = (
            api.list_repo_commits(
                repo_id=model_id
            )
        )


        lineage = []


        for commit in history:

            authors = getattr(
                commit,
                "authors",
                None,
            )


            lineage.append(
                {

                    "sha":
                        getattr(
                            commit,
                            "commit_id",
                            None,
                        ),

                    "date":
                        str(
                            getattr(
                                commit,
                                "created_at",
                                "",
                            )
                        ),

                    "author":
                        (
                            ", ".join(
                                authors
                            )

                            if authors

                            else "Unknown"
                        ),

                    "message":
                        getattr(
                            commit,
                            "title",
                            "",
                        ),
                }
            )


        return lineage


    except GatedRepoError:

        raise


    except Exception as exc:

        print(
            f"Could not fetch lineage "
            f"for {model_id}: {exc}",
            flush=True,
        )

        return []


# ============================================================
# LICENSE EXTRACTION
# ============================================================

def extract_license(
    details,
):
    """
    Safely extract license from model-card metadata.
    """

    card_data = getattr(
        details,
        "card_data",
        None,
    )


    if card_data is None:

        return "unknown"


    try:

        if hasattr(
            card_data,
            "get",
        ):

            return (
                card_data.get(
                    "license",
                    "unknown",
                )
                or "unknown"
            )


        license_value = getattr(
            card_data,
            "license",
            None,
        )


        return (
            license_value
            or "unknown"
        )


    except Exception:

        return "unknown"


# ============================================================
# STORE MODEL METADATA
# ============================================================

def store_model_metadata(
    details,
    safe_name: str,
):
    """
    Store full Hugging Face metadata in Allas.
    """

    object_name = (
        f"{METADATA_PREFIX}/"
        f"{safe_name}_metadata.json"
    )


    success = (
        save_json_to_allas(

            data=asdict(
                details
            ),

            object_name=object_name,
        )
    )


    return (
        object_name,
        success,
    )


# ============================================================
# STORE MODEL LINEAGE
# ============================================================

def store_model_lineage(
    lineage_data,
    safe_name: str,
):
    """
    Store model lineage in Allas.
    """

    object_name = (
        f"{LINEAGE_PREFIX}/"
        f"{safe_name}_lineage.json"
    )


    success = (
        save_json_to_allas(

            data=lineage_data,

            object_name=object_name,
        )
    )


    return (
        object_name,
        success,
    )


# ============================================================
# MLFLOW LOGGING
# ============================================================

def log_model_to_mlflow(
    details,
    safe_name: str,
    metadata_object_name: str,
    lineage_object_name: str,
):
    """
    Store lightweight searchable model information in MLflow.

    Full metadata and lineage remain in Allas.
    """

    metadata_url = (
        get_allas_object_url(
            metadata_object_name
        )
    )


    lineage_url = (
        get_allas_object_url(
            lineage_object_name
        )
    )


    license_value = (
        extract_license(
            details
        )
    )


    with mlflow.start_run(
        run_name=safe_name
    ):

        mlflow.set_tags(
            {

                "model_id":
                    details.modelId,

                "pipeline":
                    (
                        details.pipeline_tag
                        or "unknown"
                    ),

                "license":
                    str(
                        license_value
                    ),

                "downloads":
                    str(
                        details.downloads
                        or 0
                    ),

                "metadata_url":
                    metadata_url,

                "lineage_url":
                    lineage_url,

                "source":
                    "huggingface",

                "model_type":
                    "harvested",
            }
        )


        if details.sha:

            mlflow.log_param(
                "commit_hash",
                details.sha,
            )


        if details.likes is not None:

            mlflow.log_metric(
                "likes",
                float(
                    details.likes
                ),
            )


        if details.downloads is not None:

            mlflow.log_metric(
                "downloads",
                float(
                    details.downloads
                ),
            )


# ============================================================
# PROCESS ONE MODEL
# ============================================================

def process_model(
    model_id: str,
):
    """
    Fetch, store and register one Hugging Face model.
    """

    print(
        f"\nProcessing: "
        f"{model_id}",
        flush=True,
    )


    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    details = (
        api.model_info(
            model_id
        )
    )


    safe_name = (
        make_safe_model_name(
            model_id
        )
    )


    # --------------------------------------------------------
    # Registry
    # --------------------------------------------------------

    update_registry(
        details.pipeline_tag
    )


    # --------------------------------------------------------
    # Metadata -> Allas
    # --------------------------------------------------------

    (
        metadata_object_name,
        metadata_uploaded,

    ) = (
        store_model_metadata(

            details=details,

            safe_name=safe_name,
        )
    )


    # --------------------------------------------------------
    # Lineage -> Allas
    # --------------------------------------------------------

    lineage_data = (
        fetch_model_lineage(
            model_id
        )
    )


    (
        lineage_object_name,
        lineage_uploaded,

    ) = (
        store_model_lineage(

            lineage_data=lineage_data,

            safe_name=safe_name,
        )
    )


    # --------------------------------------------------------
    # MLflow
    # --------------------------------------------------------

    log_model_to_mlflow(

        details=details,

        safe_name=safe_name,

        metadata_object_name=(
            metadata_object_name
        ),

        lineage_object_name=(
            lineage_object_name
        ),
    )


    return {

        "model_id":
            model_id,

        "pipeline":
            details.pipeline_tag,

        "downloads":
            details.downloads,

        "likes":
            details.likes,

        "metadata_uploaded":
            metadata_uploaded,

        "lineage_uploaded":
            lineage_uploaded,
    }


# ============================================================
# HARVEST MODELS
# ============================================================

def harvest_models(
    categories=None,
    models_per_category=DEFAULT_MODELS_PER_CATEGORY,
    sort_by=DEFAULT_SORT_BY,
    skip_existing=True,
    progress_callback=None,
):
    """
    Harvest Hugging Face models.

    Parameters
    ----------
    categories:
        Hugging Face pipeline tags.

    models_per_category:
        Maximum models requested per selected category.

    sort_by:
        downloads, likes, or lastModified.

    skip_existing:
        Skip models already indexed in MLflow.

    progress_callback:
        Optional callback receiving a progress dictionary.
    """

    initialize_harvester()


    categories = (
        categories
        or DEFAULT_CATEGORIES
    )


    models_per_category = max(
        1,
        int(
            models_per_category
        ),
    )


    allowed_sort_values = {
        "downloads",
        "likes",
        "lastModified",
    }


    if sort_by not in allowed_sort_values:

        sort_by = (
            DEFAULT_SORT_BY
        )


    # ========================================================
    # EXISTING MODELS
    # ========================================================

    indexed_model_ids = set()


    if skip_existing:

        print(
            "Loading existing Model Lake index...",
            flush=True,
        )

        indexed_model_ids = (
            get_indexed_model_ids()
        )

        print(
            f"Already indexed Hugging Face models: "
            f"{len(indexed_model_ids)}",
            flush=True,
        )


    # ========================================================
    # HEADER
    # ========================================================

    print(
        "\n"
        + "=" * 70,
        flush=True,
    )

    print(
        "HUGGING FACE MODEL HARVESTER",
        flush=True,
    )

    print(
        "=" * 70,
        flush=True,
    )

    print(
        "Categories:",
        flush=True,
    )

    for category in categories:

        print(
            f"  - {category}",
            flush=True,
        )


    print(
        f"Models per category: "
        f"{models_per_category}",
        flush=True,
    )

    print(
        f"Sort by: "
        f"{sort_by}",
        flush=True,
    )

    print(
        f"Skip existing: "
        f"{skip_existing}",
        flush=True,
    )


    # ========================================================
    # COUNTERS
    # ========================================================

    harvested_models = []

    skipped_models = []

    failed_models = []


    total_requested = (
        len(
            categories
        )
        * models_per_category
    )


    overall_processed = 0


    # ========================================================
    # CATEGORIES
    # ========================================================

    for category_index, category in enumerate(
        categories,
        start=1,
    ):

        print(
            "\n"
            + "-" * 70,
            flush=True,
        )

        print(
            f"Harvesting category: "
            f"{category}",
            flush=True,
        )

        print(
            "-" * 70,
            flush=True,
        )


        if progress_callback:

            progress_callback(
                {

                    "stage":
                        "fetching_category",

                    "category":
                        category,

                    "category_index":
                        category_index,

                    "category_count":
                        len(
                            categories
                        ),

                    "processed":
                        overall_processed,

                    "total":
                        total_requested,

                    "current_model":
                        None,
                }
            )


        # ====================================================
        # FETCH CATEGORY
        # ====================================================

        try:

            models = list(

                api.list_models(

                    limit=(
                        models_per_category
                    ),

                    filter=category,

                    sort=sort_by,
                )
            )


        except Exception as exc:

            print(
                f"Failed to fetch models "
                f"for {category}: "
                f"{exc}",
                flush=True,
            )


            failed_models.append(
                {

                    "category":
                        category,

                    "model_id":
                        None,

                    "error":
                        str(
                            exc
                        ),
                }
            )

            continue


        total_models = (
            len(
                models
            )
        )


        print(
            f"Found {total_models} models.",
            flush=True,
        )


        # ====================================================
        # MODELS
        # ====================================================

        for model_index, model in enumerate(
            models,
            start=1,
        ):

            model_id = (
                model.modelId
            )


            overall_processed += 1


            if progress_callback:

                progress_callback(
                    {

                        "stage":
                            "processing_model",

                        "category":
                            category,

                        "category_index":
                            category_index,

                        "category_count":
                            len(
                                categories
                            ),

                        "model_index":
                            model_index,

                        "models_in_category":
                            total_models,

                        "processed":
                            overall_processed,

                        "total":
                            total_requested,

                        "current_model":
                            model_id,

                        "harvested":
                            len(
                                harvested_models
                            ),

                        "skipped":
                            len(
                                skipped_models
                            ),

                        "failed":
                            len(
                                failed_models
                            ),
                    }
                )


            # =================================================
            # SKIP EXISTING
            # =================================================

            if (
                skip_existing
                and model_id
                in indexed_model_ids
            ):

                print(
                    f"[{model_index}/{total_models}] "
                    f"Skipping existing model: "
                    f"{model_id}",
                    flush=True,
                )


                skipped_models.append(
                    model_id
                )

                continue


            # =================================================
            # PROCESS
            # =================================================

            try:

                result = (
                    process_model(
                        model_id
                    )
                )


                harvested_models.append(
                    result
                )


                indexed_model_ids.add(
                    model_id
                )


                print(
                    f"[{model_index}/{total_models}] "
                    f"Indexed & stored: "
                    f"{model_id}",
                    flush=True,
                )


            except GatedRepoError:

                print(
                    f"[{model_index}/{total_models}] "
                    f"Skipping {model_id}: "
                    f"gated repository.",
                    flush=True,
                )


                skipped_models.append(
                    model_id
                )


            except Exception as exc:

                print(
                    f"[{model_index}/{total_models}] "
                    f"Failed to process "
                    f"{model_id}: "
                    f"{exc}",
                    flush=True,
                )


                failed_models.append(
                    {

                        "category":
                            category,

                        "model_id":
                            model_id,

                        "error":
                            str(
                                exc
                            ),
                    }
                )


    # ========================================================
    # FINAL PROGRESS
    # ========================================================

    if progress_callback:

        progress_callback(
            {

                "stage":
                    "completed",

                "category":
                    None,

                "processed":
                    overall_processed,

                "total":
                    total_requested,

                "current_model":
                    None,

                "harvested":
                    len(
                        harvested_models
                    ),

                "skipped":
                    len(
                        skipped_models
                    ),

                "failed":
                    len(
                        failed_models
                    ),
            }
        )


    # ========================================================
    # SUMMARY
    # ========================================================

    print(
        "\n"
        + "=" * 70,
        flush=True,
    )

    print(
        "HARVEST COMPLETE",
        flush=True,
    )

    print(
        "=" * 70,
        flush=True,
    )

    print(
        f"Successfully harvested: "
        f"{len(harvested_models)}",
        flush=True,
    )

    print(
        f"Skipped: "
        f"{len(skipped_models)}",
        flush=True,
    )

    print(
        f"Failed: "
        f"{len(failed_models)}",
        flush=True,
    )


    return {

        "harvested":
            harvested_models,

        "skipped":
            skipped_models,

        "failed":
            failed_models,
    }