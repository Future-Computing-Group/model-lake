import json
import os
from pathlib import Path

import boto3
import mlflow
import requests

from botocore.config import Config
from dotenv import load_dotenv


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parent


# ============================================================
# LOAD ENVIRONMENT
# ============================================================

load_dotenv(
    PROJECT_ROOT / ".env",
    override=True,
)


# ============================================================
# ENVIRONMENT HELPERS
# ============================================================

def get_env(
    name: str,
    default=None,
    required: bool = False,
):
    """
    Read one value from the root .env file.
    """

    value = os.getenv(
        name,
        default,
    )

    if required and not value:

        raise RuntimeError(
            f"Missing required environment variable: {name}"
        )

    return value

import boto3


# ============================================================
# ALLAS S3 RESOURCE
# ============================================================

def get_s3_resource():
    """
    Create a boto3 S3 resource configured for Allas.
    """

    return boto3.resource(
        "s3",

        endpoint_url=get_env(
            "AWS_ENDPOINT_URL",
            required=True,
        ),

        aws_access_key_id=get_env(
            "AWS_ACCESS_KEY_ID",
            required=True,
        ),

        aws_secret_access_key=get_env(
            "AWS_SECRET_ACCESS_KEY",
            required=True,
        ),
    )

# ============================================================
# HUGGING FACE
# ============================================================

def get_hf_token():

    return get_env(
        "HF_TOKEN"
    )


# ============================================================
# MLFLOW
# ============================================================

def setup_mlflow():

    tracking_uri = get_env(
        "MLFLOW_TRACKING_URI",
        "http://localhost:5000",
    )

    experiment_name = get_env(
        "MLFLOW_EXPERIMENT_NAME",
        "HuggingFace-Provenance-Research",
    )

    mlflow.set_tracking_uri(
        tracking_uri
    )

    mlflow.set_experiment(
        experiment_name
    )

    return {
        "tracking_uri": tracking_uri,
        "experiment_name": experiment_name,
    }


# ============================================================
# ALLAS / S3
# ============================================================

def get_s3_client():

    access_key = get_env(
        "AWS_ACCESS_KEY_ID",
        required=True,
    )

    secret_key = get_env(
        "AWS_SECRET_ACCESS_KEY",
        required=True,
    )

    endpoint = get_env(
        "AWS_ENDPOINT_URL",
        required=True,
    )


    s3_config = Config(

        signature_version="s3",

        s3={
            "addressing_style": "path"
        },

        retries={
            "max_attempts": 3,
            "mode": "standard",
        },
    )


    return boto3.client(

        "s3",

        aws_access_key_id=access_key,

        aws_secret_access_key=secret_key,

        endpoint_url=endpoint,

        config=s3_config,
    )


def get_bucket_name():

    return get_env(
        "AWS_BUCKET_NAME",
        required=True,
    )


# ============================================================
# SAVE JSON TO ALLAS
# ============================================================

def save_json_to_allas(
    data,
    object_name: str,
):

    try:

        json_bytes = json.dumps(

            data,

            indent=4,

            ensure_ascii=False,

            default=str,

        ).encode(
            "utf-8"
        )


        s3 = get_s3_client()


        s3.put_object(

            Bucket=get_bucket_name(),

            Key=object_name,

            Body=json_bytes,

            ContentType="application/json",
        )


        print(
            f"Uploaded to Allas: {object_name}"
        )

        return True


    except Exception as e:

        print(
            f"Allas upload failed "
            f"for {object_name}: {e}"
        )

        return False


# ============================================================
# LOAD JSON FROM ALLAS
# ============================================================

def load_json_from_allas(
    object_name: str,
):

    s3 = get_s3_client()


    response = s3.get_object(

        Bucket=get_bucket_name(),

        Key=object_name,
    )


    raw_data = (
        response["Body"]
        .read()
        .decode("utf-8")
    )


    return json.loads(
        raw_data
    )


# ============================================================
# LIST OBJECTS
# ============================================================

def list_allas_objects(
    prefix: str = "",
):

    s3 = get_s3_client()

    objects = []

    continuation_token = None


    while True:

        params = {

            "Bucket": get_bucket_name(),

            "Prefix": prefix,
        }


        if continuation_token:

            params[
                "ContinuationToken"
            ] = continuation_token


        response = (
            s3.list_objects_v2(
                **params
            )
        )


        for item in response.get(
            "Contents",
            [],
        ):

            key = item.get(
                "Key"
            )

            if key:

                objects.append(
                    key
                )


        if not response.get(
            "IsTruncated"
        ):

            break


        continuation_token = response.get(
            "NextContinuationToken"
        )


    return objects


# ============================================================
# ALLAS OBJECT URL
# ============================================================

def get_allas_object_url(
    object_name: str,
):

    endpoint = get_env(
        "AWS_ENDPOINT_URL",
        required=True,
    ).rstrip("/")


    bucket = get_bucket_name().strip("/")


    object_name = (
        object_name
        .lstrip("/")
    )


    return (
        f"{endpoint}/"
        f"{bucket}/"
        f"{object_name}"
    )


# ============================================================
# MODEL NAME HELPER
# ============================================================

def make_safe_model_name(
    model_id: str,
):

    return (
        model_id
        .replace("/", "_")
        .replace(" ", "_")
    )

# ============================================================
# SERVICE STATUS
# ============================================================

def check_mlflow_status():
    """
    Check whether the configured MLflow server is reachable.
    """

    try:

        tracking_uri = get_env(
            "MLFLOW_TRACKING_URI",
            "http://localhost:5000",
        )

        response = requests.get(
            tracking_uri,
            timeout=2,
        )

        return (
            response.status_code
            < 500
        )

    except Exception:

        return False


def check_allas_status():
    """
    Check whether Allas is reachable and the configured
    bucket can be accessed.
    """

    try:

        s3 = get_s3_resource()

        bucket = s3.Bucket(
            get_bucket_name()
        )

        # Try to retrieve at most one object.
        # This verifies both connectivity and bucket access.
        for _ in bucket.objects.limit(1):
            break

        return True

    except Exception as e:

        print(
            f"Allas status check failed: {e}"
        )

        return False


def check_huggingface_status():
    """
    Check whether Hugging Face Hub is reachable.
    """

    try:

        response = requests.get(
            "https://huggingface.co",
            timeout=2,
        )

        return (
            response.status_code
            < 500
        )

    except Exception:

        return False

def check_agentic_backbone_status():
    """
    Check whether the Ollama-based agentic backbone
    is reachable and responding.

    The cloud Ollama instance is exposed locally
    through SSH port forwarding:

        localhost:11435 -> Pouta VM:11434
    """

    try:

        ollama_url = get_env(
            "OLLAMA_URL",
            "http://localhost:11435",
        )

        response = requests.get(
            f"{ollama_url}/api/tags",
            timeout=3,
        )

        if response.status_code != 200:
            return False

        data = response.json()

        return (
            isinstance(
                data.get("models"),
                list,
            )
        )

    except Exception:

        return False