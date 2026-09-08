"""
Hugging Face model harvesting and Model Lake ingestion.

This module is responsible for discovering models from Hugging Face
and registering them in the Model Lake.

For every harvested model, the module performs three main actions:

1. Fetch model metadata from Hugging Face.
2. Fetch the Hugging Face repository commit history as model
   lineage/provenance information.
3. Store the resulting information across the Model Lake storage
   layers:

       Allas Object Storage
           - complete Hugging Face metadata
           - complete repository commit history

       MLflow
           - lightweight searchable model information
           - pipeline type
           - license
           - downloads
           - likes
           - current commit hash
           - links to the full Allas artifacts

The design intentionally uses MLflow as the searchable catalog/index
and Allas as the durable store for richer metadata and provenance.

The module can run directly from another Python component or through
`harvester.worker`, which allows harvesting to continue as a
background process while Streamlit remains responsive.
"""

import json

from dataclasses import (
    asdict,
)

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

# Defaults used when harvesting is invoked without explicit
# settings. The dashboard can override these values per job.

DEFAULT_CATEGORIES = [
    "text-generation",
]

DEFAULT_MODELS_PER_CATEGORY = 10

DEFAULT_SORT_BY = "downloads"


# Object prefixes used to separate full metadata and lineage
# artifacts inside Allas Object Storage.

METADATA_PREFIX = "metadata"

LINEAGE_PREFIX = "lineage"


# ============================================================
# SUPPORTED HUGGING FACE CATEGORIES
# ============================================================
#
# Human-readable labels are used by the dashboard, while the
# dictionary values correspond to Hugging Face pipeline tags.
#
# The harvester itself is not restricted to language models;
# the catalog can therefore contain heterogeneous model types.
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
# MODEL DISCOVERY SORT OPTIONS
# ============================================================
#
# These values are passed directly to Hugging Face's list_models
# API when selecting which models should be harvested first.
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
#
# registry.json is a lightweight local capability registry.
# It contains pipeline tags encountered during harvesting.
#
# Other components, such as the AI recommender, can use this
# registry to determine which model task categories currently
# exist in the Model Lake.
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
    Initialize external services required by the harvester.

    Hugging Face
    ------------
    If HF_TOKEN is available, the process authenticates against
    Hugging Face. Public models remain accessible without a token,
    but authentication can be required for gated resources.

    MLflow
    ------
    The shared Model Lake MLflow tracking server and experiment are
    configured through the project-level utility functions.
    """

    # --------------------------------------------------------
    # Hugging Face authentication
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
    # MLflow configuration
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
    Add a newly discovered Hugging Face pipeline type to the local
    Model Lake capability registry.

    The file `data/registry.json` contains only the unique pipeline
    types that have been encountered during harvesting. It is not
    the model catalog itself; MLflow remains the searchable catalog
    of individual models.

    Parameters
    ----------
    pipeline_tag:
        Hugging Face pipeline tag associated with the harvested
        model, for example `text-generation`.
    """

    if not pipeline_tag:

        return


    registry = []


    # --------------------------------------------------------
    # Load the current capability list when available.
    # A malformed or unreadable file is treated as empty rather
    # than stopping the entire harvesting job.
    # --------------------------------------------------------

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


    # Avoid writing duplicate pipeline types.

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

    This function supports the harvester's "Skip existing models"
    option. Rather than listing Allas objects, it queries MLflow,
    because MLflow is the searchable index of harvested models in
    the Model Lake architecture.

    Returns
    -------
    set[str]
        Unique Hugging Face model IDs already registered with
        `source = huggingface`.
    """

    try:

        setup_mlflow()


        # Retained from the original implementation. The main
        # catalog lookup below uses MlflowClient directly.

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


        # ----------------------------------------------------
        # Search the available MLflow experiments for runs that
        # were created by the Hugging Face harvester.
        # ----------------------------------------------------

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

                # One inaccessible experiment should not prevent
                # duplicate detection in the remaining experiments.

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
    Fetch the repository commit history of a Hugging Face model.

    In this prototype, Hugging Face repository commits provide the
    historical lineage information for harvested source models.
    Each stored entry contains the commit identifier, timestamp,
    author(s), and commit message.

    Parameters
    ----------
    model_id:
        Hugging Face repository identifier.

    Returns
    -------
    list[dict]
        Normalized repository history suitable for JSON storage.

    Notes
    -----
    GatedRepoError is deliberately re-raised so the higher-level
    harvesting loop can classify the model as skipped rather than
    failed.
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
    Extract the model license from Hugging Face model-card data.

    Hugging Face model-card metadata can be exposed either through
    a mapping-like object or through object attributes. This helper
    handles both representations and returns `unknown` when the
    license cannot be determined.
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
    Store the complete Hugging Face model metadata in Allas.

    Full model metadata can be considerably richer than the small
    subset required for catalog search. Therefore, it is stored as
    a JSON object in Allas rather than duplicated entirely inside
    MLflow.

    Returns
    -------
    tuple[str, bool]
        Allas object name and upload success state.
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
    Store normalized model lineage/provenance history in Allas.

    Returns
    -------
    tuple[str, bool]
        Allas object name and upload success state.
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
# MLFLOW CATALOG INDEXING
# ============================================================

def log_model_to_mlflow(
    details,
    safe_name: str,
    metadata_object_name: str,
    lineage_object_name: str,
):
    """
    Register lightweight searchable model information in MLflow.

    MLflow acts as the Model Lake catalog/index. Only fields useful
    for search, filtering, ranking, and linking are recorded here.

    The complete Hugging Face metadata and commit history remain in
    Allas. MLflow stores URLs pointing back to those objects.

    Indexed information includes:

    - Hugging Face model ID,
    - pipeline/task type,
    - license,
    - downloads and likes,
    - source type,
    - current commit hash,
    - metadata object URL,
    - lineage object URL.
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

        # ----------------------------------------------------
        # Tags are primarily used for catalog filtering and
        # model identification.
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # The current Hugging Face SHA identifies the source
        # repository revision seen during harvesting.
        # ----------------------------------------------------

        if details.sha:

            mlflow.log_param(
                "commit_hash",
                details.sha,
            )


        # ----------------------------------------------------
        # Numeric popularity fields are also logged as metrics
        # so that catalog components can rank models.
        # ----------------------------------------------------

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
    Harvest and register a single Hugging Face model.

    Processing one model consists of:

    1. Fetching Hugging Face metadata.
    2. Recording its pipeline type in the local capability registry.
    3. Uploading complete metadata to Allas.
    4. Fetching and uploading repository commit history to Allas.
    5. Creating a lightweight searchable MLflow catalog entry.

    Parameters
    ----------
    model_id:
        Hugging Face repository identifier.

    Returns
    -------
    dict
        Small processing summary used by the harvesting job to
        report success.
    """

    print(
        f"\nProcessing: "
        f"{model_id}",
        flush=True,
    )


    # --------------------------------------------------------
    # Fetch full Hugging Face metadata
    # --------------------------------------------------------

    details = (
        api.model_info(
            model_id
        )
    )


    # Convert repository-style names into a representation that
    # can safely be used inside Allas object names and MLflow runs.

    safe_name = (
        make_safe_model_name(
            model_id
        )
    )


    # --------------------------------------------------------
    # Register the model's task capability locally
    # --------------------------------------------------------

    update_registry(
        details.pipeline_tag
    )


    # --------------------------------------------------------
    # Full metadata -> Allas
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
    # Repository history / lineage -> Allas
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
    # Searchable catalog entry -> MLflow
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
    Harvest models from one or more Hugging Face pipeline categories.

    This is the main entry point for the harvesting module.

    Parameters
    ----------
    categories:
        Iterable of Hugging Face pipeline tags. If omitted,
        `DEFAULT_CATEGORIES` is used.

    models_per_category:
        Maximum number of models requested from Hugging Face for
        each selected category.

    sort_by:
        Hugging Face sorting criterion. Supported values are
        `downloads`, `likes`, and `lastModified`.

    skip_existing:
        When True, models already indexed in MLflow are skipped.

    progress_callback:
        Optional callable receiving a dictionary describing current
        progress. The background worker uses this to update the
        Streamlit-visible status file.

    Returns
    -------
    dict
        Three collections:

        `harvested`
            Models successfully processed.

        `skipped`
            Existing or gated models that were not processed.

        `failed`
            Categories/models that raised processing errors.

    Notes
    -----
    A failure on one individual model does not terminate the full
    harvesting job. The harvester records the failure and continues
    with the remaining models.
    """

    initialize_harvester()


    # --------------------------------------------------------
    # Normalize user-provided configuration
    # --------------------------------------------------------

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
    # LOAD EXISTING MODEL INDEX
    # ========================================================
    #
    # Duplicate detection is based on MLflow because it is the
    # searchable Model Lake index. This avoids unnecessary API
    # requests and rewriting metadata that is already available.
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
    # JOB HEADER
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
    # RESULT COLLECTIONS AND PROGRESS COUNTERS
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
    # PROCESS EACH SELECTED PIPELINE CATEGORY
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


        # ----------------------------------------------------
        # Inform external callers that a new category is about
        # to be fetched. The worker writes this information to
        # the dashboard status file.
        # ----------------------------------------------------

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
        # FETCH MODELS FROM HUGGING FACE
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

            # Failure to query one category should not prevent
            # other selected categories from being harvested.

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
        # PROCESS MODELS IN CURRENT CATEGORY
        # ====================================================

        for model_index, model in enumerate(
            models,
            start=1,
        ):

            model_id = (
                model.modelId
            )


            overall_processed += 1


            # ------------------------------------------------
            # Publish live model-level progress.
            # ------------------------------------------------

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
            # SKIP MODELS ALREADY PRESENT IN THE MODEL LAKE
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
            # PROCESS MODEL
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


                # Add newly processed models immediately so the
                # same model cannot be processed twice within the
                # current harvesting job if categories overlap.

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

                # Gated repositories are expected Hugging Face
                # resources that may require additional access.
                # They are recorded as skipped rather than failed.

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

                # Model-level failures are isolated so harvesting
                # can continue with the rest of the category.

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
    # FINAL PROGRESS UPDATE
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
    # JOB SUMMARY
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