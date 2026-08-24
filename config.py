import os
from pathlib import Path

from dotenv import load_dotenv


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

DATA_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# ENVIRONMENT VARIABLES
# ============================================================

load_dotenv(
    BASE_DIR / ".env"
)


# ============================================================
# HUGGING FACE
# ============================================================

HF_TOKEN = os.getenv(
    "HF_TOKEN"
)


TARGET_CATEGORIES = [
    "text-generation",
]


DEFAULT_MODELS_PER_CATEGORY = 50


# ============================================================
# MLFLOW
# ============================================================

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000",
)


MLFLOW_EXPERIMENT_NAME = os.getenv(
    "MLFLOW_EXPERIMENT_NAME",
    "HuggingFace-Provenance-Research",
)


# ============================================================
# ALLAS / S3
# ============================================================

AWS_ACCESS_KEY_ID = os.getenv(
    "AWS_ACCESS_KEY_ID"
)

AWS_SECRET_ACCESS_KEY = os.getenv(
    "AWS_SECRET_ACCESS_KEY"
)

AWS_ENDPOINT_URL = os.getenv(
    "AWS_ENDPOINT_URL"
)

AWS_BUCKET_NAME = os.getenv(
    "AWS_BUCKET_NAME"
)


# ============================================================
# LOCAL REGISTRY
# ============================================================

REGISTRY_FILE = (
    DATA_DIR / "registry.json"
)


# ============================================================
# ALLAS OBJECT PREFIXES
# ============================================================

METADATA_PREFIX = "metadata"

LINEAGE_PREFIX = "lineage"


# ============================================================
# VALIDATION
# ============================================================

def validate_huggingface_config():
    """
    Validate Hugging Face configuration.

    HF_TOKEN is optional because public models can still
    be accessed without authentication.
    """

    if not HF_TOKEN:

        print(
            "Warning: HF_TOKEN is not configured. "
            "Only public Hugging Face resources may be accessible."
        )


def validate_allas_config():
    """
    Validate credentials required for Allas storage.
    """

    required_values = {
        "AWS_ACCESS_KEY_ID": AWS_ACCESS_KEY_ID,
        "AWS_SECRET_ACCESS_KEY": AWS_SECRET_ACCESS_KEY,
        "AWS_ENDPOINT_URL": AWS_ENDPOINT_URL,
        "AWS_BUCKET_NAME": AWS_BUCKET_NAME,
    }

    missing = [
        name
        for name, value in required_values.items()
        if not value
    ]

    if missing:

        raise RuntimeError(
            "Missing Allas configuration: "
            + ", ".join(missing)
        )


def validate_mlflow_config():
    """
    Basic validation for MLflow configuration.
    """

    if not MLFLOW_TRACKING_URI:

        raise RuntimeError(
            "MLFLOW_TRACKING_URI is not configured."
        )