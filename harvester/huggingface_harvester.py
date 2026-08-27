import json
from dataclasses import asdict
from pathlib import Path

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

TARGET_CATEGORIES = [
    "text-generation",
]

DEFAULT_MODELS_PER_CATEGORY = 50

METADATA_PREFIX = "metadata"
LINEAGE_PREFIX = "lineage"


# ============================================================
# LOCAL DATA
# ============================================================

DATA_DIR = PROJECT_ROOT / "data"

DATA_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

REGISTRY_FILE = (
    DATA_DIR / "registry.json"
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

    hf_token = get_hf_token()

    if hf_token:

        try:

            login(
                token=hf_token,
                add_to_git_credential=False,
            )

            print(
                "HF_TOKEN successfully loaded."
            )

        except Exception as e:

            print(
                f"Warning: Hugging Face login failed: {e}"
            )

    else:

        print(
            "Warning: HF_TOKEN not found. "
            "Only public Hugging Face resources "
            "may be accessible."
        )


    # --------------------------------------------------------
    # MLflow
    # --------------------------------------------------------

    mlflow_info = setup_mlflow()

    print(
        f"MLflow tracking URI: "
        f"{mlflow_info['tracking_uri']}"
    )

    print(
        f"MLflow experiment: "
        f"{mlflow_info['experiment_name']}"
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

                registry = json.load(
                    file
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
        f"added capability -> {pipeline_tag}"
    )


# ============================================================
# MODEL LINEAGE
# ============================================================

def fetch_model_lineage(
    model_id: str,
):
    """
    Fetch the complete Hugging Face repository commit history
    for a model.
    """

    try:

        history = api.list_repo_commits(
            repo_id=model_id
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
                    "sha": getattr(
                        commit,
                        "commit_id",
                        None,
                    ),

                    "date": str(
                        getattr(
                            commit,
                            "created_at",
                            "",
                        )
                    ),

                    "author": (
                        ", ".join(authors)
                        if authors
                        else "Unknown"
                    ),

                    "message": getattr(
                        commit,
                        "title",
                        "",
                    ),
                }
            )


        return lineage


    except GatedRepoError:
        raise


    except Exception as e:

        print(
            f"Could not fetch lineage "
            f"for {model_id}: {e}"
        )

        return []


# ============================================================
# LICENSE EXTRACTION
# ============================================================

def extract_license(
    details,
):
    """
    Safely extract license information from Hugging Face
    model card metadata.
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
    Save full Hugging Face model metadata to Allas.
    """

    object_name = (
        f"{METADATA_PREFIX}/"
        f"{safe_name}_metadata.json"
    )


    success = save_json_to_allas(
        data=asdict(details),
        object_name=object_name,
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
    Save model lineage history to Allas.
    """

    object_name = (
        f"{LINEAGE_PREFIX}/"
        f"{safe_name}_lineage.json"
    )


    success = save_json_to_allas(
        data=lineage_data,
        object_name=object_name,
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
    Log lightweight searchable model information to MLflow.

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


    license_value = extract_license(
        details
    )


    with mlflow.start_run(
        run_name=safe_name
    ):

        mlflow.set_tags(
            {
                "model_id": (
                    details.modelId
                ),

                "pipeline": (
                    details.pipeline_tag
                    or "unknown"
                ),

                "license": str(
                    license_value
                ),

                "downloads": str(
                    details.downloads
                    or 0
                ),

                "metadata_url": (
                    metadata_url
                ),

                "lineage_url": (
                    lineage_url
                ),

                "source": (
                    "huggingface"
                ),

                "model_type": (
                    "harvested"
                ),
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
        f"\nProcessing: {model_id}"
    )


    # --------------------------------------------------------
    # Model metadata
    # --------------------------------------------------------

    details = api.model_info(
        model_id
    )


    safe_name = make_safe_model_name(
        model_id
    )


    # --------------------------------------------------------
    # Local capability registry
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

    ) = store_model_metadata(
        details=details,
        safe_name=safe_name,
    )


    # --------------------------------------------------------
    # Lineage -> Allas
    # --------------------------------------------------------

    lineage_data = fetch_model_lineage(
        model_id
    )


    (
        lineage_object_name,
        lineage_uploaded,

    ) = store_model_lineage(
        lineage_data=lineage_data,
        safe_name=safe_name,
    )


    # --------------------------------------------------------
    # Lightweight metadata -> MLflow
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
        "model_id": model_id,

        "pipeline": (
            details.pipeline_tag
        ),

        "downloads": (
            details.downloads
        ),

        "likes": (
            details.likes
        ),

        "metadata_uploaded": (
            metadata_uploaded
        ),

        "lineage_uploaded": (
            lineage_uploaded
        ),
    }


# ============================================================
# HARVEST MODELS
# ============================================================

def harvest_models(
    models_per_category: int = (
        DEFAULT_MODELS_PER_CATEGORY
    ),
):
    """
    Harvest Hugging Face models from the configured
    pipeline categories.
    """

    initialize_harvester()


    print(
        "\n"
        + "=" * 60
    )

    print(
        "HUGGING FACE MODEL HARVESTER"
    )

    print(
        "=" * 60
    )


    print(
        f"Models per category: "
        f"{models_per_category}"
    )


    harvested_models = []


    # ========================================================
    # CATEGORIES
    # ========================================================

    for category in TARGET_CATEGORIES:

        print(
            "\n"
            + "-" * 60
        )

        print(
            f"Harvesting category: "
            f"{category}"
        )

        print(
            "-" * 60
        )


        try:

            models = list(
                api.list_models(
                    limit=models_per_category,
                    filter=category,
                    sort="downloads",
                )
            )


        except Exception as e:

            print(
                f"Failed to fetch models "
                f"for {category}: {e}"
            )

            continue


        total_models = len(
            models
        )


        print(
            f"Found {total_models} models."
        )


        # ====================================================
        # MODELS
        # ====================================================

        for index, model in enumerate(
            models,
            start=1,
        ):

            model_id = (
                model.modelId
            )


            try:

                result = process_model(
                    model_id
                )


                harvested_models.append(
                    result
                )


                print(
                    f"[{index}/{total_models}] "
                    f"Indexed & stored: "
                    f"{model_id}"
                )


            except GatedRepoError:

                print(
                    f"[{index}/{total_models}] "
                    f"Skipping {model_id}: "
                    f"gated repository."
                )


            except Exception as e:

                print(
                    f"[{index}/{total_models}] "
                    f"Failed to process "
                    f"{model_id}: {e}"
                )


    # ========================================================
    # SUMMARY
    # ========================================================

    print(
        "\n"
        + "=" * 60
    )

    print(
        "HARVEST COMPLETE"
    )

    print(
        "=" * 60
    )


    print(
        f"Successfully processed: "
        f"{len(harvested_models)}"
    )


    return harvested_models