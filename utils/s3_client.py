import json

import boto3

from botocore.config import Config

import config


# ============================================================
# S3 CLIENT
# ============================================================

def get_s3_client():
    """
    Create and return an S3 client configured for Allas.
    """

    config.validate_allas_config()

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

        aws_access_key_id=(
            config.AWS_ACCESS_KEY_ID
        ),

        aws_secret_access_key=(
            config.AWS_SECRET_ACCESS_KEY
        ),

        endpoint_url=(
            config.AWS_ENDPOINT_URL
        ),

        config=s3_config,
    )


# ============================================================
# UPLOAD BYTES
# ============================================================

def upload_bytes_to_allas(
    data: bytes,
    object_name: str,
    content_type: str = "application/octet-stream",
):
    """
    Upload raw bytes directly to Allas.
    """

    try:

        s3 = get_s3_client()

        s3.put_object(

            Bucket=(
                config.AWS_BUCKET_NAME
            ),

            Key=object_name,

            Body=data,

            ContentType=content_type,
        )


        print(
            f"   -> Uploaded to Allas: "
            f"{object_name}"
        )

        return True


    except Exception as e:

        print(
            f"   -> Allas upload failed "
            f"for {object_name}: {e}"
        )

        return False


# ============================================================
# JSON UPLOAD
# ============================================================

def save_and_upload_json(
    data,
    object_name: str,
):
    """
    Serialize a Python object as JSON and upload it directly
    to Allas.

    No temporary local file is required.
    """

    try:

        json_data = json.dumps(

            data,

            indent=4,

            default=str,

            ensure_ascii=False,

        ).encode("utf-8")


        return upload_bytes_to_allas(

            data=json_data,

            object_name=object_name,

            content_type="application/json",
        )


    except Exception as e:

        print(
            f"Error preparing JSON "
            f"for {object_name}: {e}"
        )

        return False


# ============================================================
# OBJECT URL
# ============================================================

def get_object_url(
    object_name: str,
):
    """
    Construct the absolute Allas object URL.

    Note:
    Depending on bucket permissions, the URL may not be
    publicly accessible without authentication.
    """

    endpoint = (
        config.AWS_ENDPOINT_URL
        .rstrip("/")
    )

    bucket = (
        config.AWS_BUCKET_NAME
        .strip("/")
    )

    object_name = (
        object_name
        .lstrip("/")
    )


    return (
        f"{endpoint}/"
        f"{bucket}/"
        f"{object_name}"
    )