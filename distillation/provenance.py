"""
Exact provenance for Model Lake distillation jobs.

Earlier versions of the distillation pipeline loaded the teacher, the
student base model and the prompt dataset from Hugging Face by their
identifiers only. Training therefore used whatever revision of each
repository was available at execution time, and the stored
`distillation.json` record could not show which exact weights or data
produced a student.

This module closes that gap. Before any model or dataset is loaded,
the pipeline resolves one fixed revision (commit SHA) for each source:

    teacher model   -> the revision recorded in the Model Lake catalog
                       when the teacher was harvested, or the current
                       Hugging Face revision if the catalog has none
    student model   -> the current Hugging Face revision
    prompt dataset  -> the current Hugging Face revision

All later loading steps receive these revisions through the
`revision=` argument, so every stage of one job uses exactly the same
versions.

After training, the module also provides:

- SHA-256 hashes of the synthetic dataset and of the saved artifact,
- the software environment (Python and library versions, CUDA),
- the Git commit of the Model Lake code that ran the job.

These values are written into `distillation.json` and into the
`training_summary` of the job in SQLite.
"""

import hashlib
import platform
import subprocess

from datetime import (
    datetime,
    timezone,
)
from pathlib import (
    Path,
)

from huggingface_hub import (
    HfApi,
)

from utils import (
    PROJECT_ROOT,
    get_hf_token,
)


# ============================================================
# FILES EXCLUDED FROM THE ARTIFACT HASH
# ============================================================
#
# `distillation.json` is written after the hash is computed and
# would otherwise change the hash it contains. The `trainer`
# subdirectory holds temporary Trainer state and is not part of the
# deployable model, so only top-level files are hashed.
# ============================================================

ARTIFACT_HASH_EXCLUDED_FILES = {
    "distillation.json",
}


# ============================================================
# TIMESTAMP
# ============================================================

def utc_now_iso():
    """
    Return the current UTC time as an ISO-8601 string.
    """

    return datetime.now(
        timezone.utc
    ).isoformat()


# ============================================================
# HUGGING FACE API CLIENT
# ============================================================

def _hf_api():
    """
    Create a Hugging Face API client.

    The token from `.env` is used when available, so that gated or
    private repositories resolve in the same way as during harvesting.
    """

    return HfApi(
        token=get_hf_token()
    )


# ============================================================
# CATALOG REVISION OF A HARVESTED MODEL
# ============================================================

def get_catalog_commit_hash(
    model_id: str,
):
    """
    Look up the commit SHA stored in the MLflow catalog for a model.

    The harvester logs the Hugging Face revision of every harvested
    model as the MLflow parameter `commit_hash`. Using this revision
    for the teacher means that the weights used in distillation are
    the same version whose metadata and commit history are stored in
    the Model Lake.

    Parameters
    ----------
    model_id:
        Hugging Face identifier of the model.

    Returns
    -------
    str | None
        The stored commit SHA, or None if the model is not in the
        catalog, has no stored SHA, or MLflow cannot be reached.
    """

    try:

        # Imported here so that the module can still be imported
        # when MLflow is not installed, for example in tests.

        import mlflow

        from utils import (
            setup_mlflow,
        )


        settings = setup_mlflow()


        # Single quotes inside the identifier would break the
        # MLflow filter expression, so they are escaped.

        escaped_id = (
            model_id.replace(
                "'",
                "\\'",
            )
        )


        runs = mlflow.search_runs(

            experiment_names=[
                settings[
                    "experiment_name"
                ]
            ],

            filter_string=(
                f"tags.model_id = '{escaped_id}'"
            ),

            order_by=[
                "attributes.start_time DESC"
            ],

            max_results=1,
        )


        if runs.empty:

            return None


        if "params.commit_hash" not in runs.columns:

            return None


        commit_hash = (
            runs.iloc[0][
                "params.commit_hash"
            ]
        )


        if not commit_hash:

            return None


        return str(
            commit_hash
        )


    except Exception as exc:

        print(
            f"Catalog revision lookup failed "
            f"for {model_id}: {exc}"
        )

        return None


# ============================================================
# CURRENT HUGGING FACE REVISIONS
# ============================================================

def get_hub_model_revision(
    model_id: str,
    revision=None,
):
    """
    Return the commit SHA of a model repository on Hugging Face.

    When `revision` is given, the call also confirms that this
    revision still exists on the Hub.
    """

    info = _hf_api().model_info(
        model_id,
        revision=revision,
    )


    return info.sha


def get_hub_dataset_revision(
    dataset_id: str,
):
    """
    Return the current commit SHA of a dataset repository.
    """

    info = _hf_api().dataset_info(
        dataset_id
    )


    return info.sha


# ============================================================
# RESOLVE ALL REVISIONS OF ONE JOB
# ============================================================

def resolve_job_revisions(
    teacher_model_id: str,
    student_model_id: str,
    dataset_id: str,
):
    """
    Fix the exact revisions used by one distillation job.

    The teacher is pinned to its catalog revision when that revision
    is still available on Hugging Face. Otherwise the current revision
    is used, and the record states which source was used, so that a
    difference between the catalog and the training weights remains
    visible.

    Parameters
    ----------
    teacher_model_id:
        Hugging Face identifier of the teacher model.

    student_model_id:
        Hugging Face identifier of the student base model.

    dataset_id:
        Hugging Face identifier of the prompt dataset.

    Returns
    -------
    dict
        Revisions and their sources, ready to be stored in the
        provenance record.

    Raises
    ------
    Exception
        If Hugging Face cannot be reached. The job then fails before
        any model is loaded, instead of training on unknown versions.
    """

    print(
        "Resolving exact model and dataset revisions..."
    )


    # --------------------------------------------------------
    # Teacher: prefer the revision stored in the catalog.
    # --------------------------------------------------------

    catalog_commit_hash = (
        get_catalog_commit_hash(
            teacher_model_id
        )
    )


    teacher_revision = None

    teacher_revision_source = None


    if catalog_commit_hash:

        try:

            teacher_revision = (
                get_hub_model_revision(
                    teacher_model_id,
                    revision=catalog_commit_hash,
                )
            )


            teacher_revision_source = (
                "catalog"
            )


        except Exception as exc:

            # The catalog revision may have been removed from the
            # repository, for example after a history rewrite.

            print(
                f"Catalog revision {catalog_commit_hash} of "
                f"{teacher_model_id} is not available: {exc}"
            )


    if teacher_revision is None:

        teacher_revision = (
            get_hub_model_revision(
                teacher_model_id
            )
        )


        teacher_revision_source = (
            "huggingface_current"
        )


    # --------------------------------------------------------
    # Student base model and prompt dataset: current revision.
    # --------------------------------------------------------

    student_revision = (
        get_hub_model_revision(
            student_model_id
        )
    )


    dataset_revision = (
        get_hub_dataset_revision(
            dataset_id
        )
    )


    revisions = {

        "teacher_model":
            teacher_model_id,

        "teacher_revision":
            teacher_revision,

        "teacher_revision_source":
            teacher_revision_source,

        "teacher_catalog_commit_hash":
            catalog_commit_hash,

        "teacher_matches_catalog": (
            catalog_commit_hash is not None
            and teacher_revision
            == catalog_commit_hash
        ),

        "student_base_model":
            student_model_id,

        "student_revision":
            student_revision,

        "prompt_dataset":
            dataset_id,

        "prompt_dataset_revision":
            dataset_revision,

        "resolved_at":
            utc_now_iso(),
    }


    for key, value in revisions.items():

        print(
            f"  {key}: {value}"
        )


    return revisions


# ============================================================
# FILE AND ARTIFACT HASHES
# ============================================================

def sha256_file(
    path,
    chunk_size: int = 1024 * 1024,
):
    """
    Return the SHA-256 hash of one file.

    The file is read in chunks so that large weight files do not
    have to fit into memory at once.
    """

    digest = hashlib.sha256()


    with Path(
        path
    ).open(
        "rb"
    ) as handle:

        for chunk in iter(
            lambda: handle.read(
                chunk_size
            ),
            b"",
        ):

            digest.update(
                chunk
            )


    return digest.hexdigest()


def hash_artifact(
    artifact_dir,
):
    """
    Hash the deployable files of a distilled model artifact.

    Every top-level file except `distillation.json` is hashed. The
    combined artifact hash is the SHA-256 of the sorted list of
    `<file name> <file hash>` lines, so it changes whenever any file
    of the model, tokenizer or configuration changes.

    Returns
    -------
    dict
        `{"sha256": <combined hash>, "files": {name: hash}}`
    """

    artifact_dir = Path(
        artifact_dir
    )


    file_hashes = {}


    for path in sorted(
        artifact_dir.iterdir()
    ):

        if not path.is_file():

            continue


        if (
            path.name
            in ARTIFACT_HASH_EXCLUDED_FILES
        ):

            continue


        file_hashes[
            path.name
        ] = sha256_file(
            path
        )


    combined = hashlib.sha256(

        "".join(

            f"{name} {digest}\n"

            for name, digest
            in sorted(
                file_hashes.items()
            )

        ).encode(
            "utf-8"
        )

    ).hexdigest()


    return {

        "sha256":
            combined,

        "files":
            file_hashes,
    }


# ============================================================
# SOFTWARE ENVIRONMENT
# ============================================================

def _package_version(
    name: str,
):
    """
    Return the installed version of a package, or None.
    """

    try:

        from importlib.metadata import (
            version,
        )


        return version(
            name
        )


    except Exception:

        return None


def _git_output(
    *args,
):
    """
    Run one Git command in the project directory and return its
    output, or None when Git or the repository is unavailable.
    """

    try:

        result = subprocess.run(

            [
                "git",
                *args,
            ],

            cwd=str(
                PROJECT_ROOT
            ),

            capture_output=True,

            text=True,

            timeout=10,

            check=True,
        )


        return result.stdout.strip()


    except Exception:

        return None


def collect_environment():
    """
    Describe the software environment and code revision of a job.

    `git_dirty` is True when the working tree contained uncommitted
    changes, in which case `git_commit` does not fully describe the
    code that ran.
    """

    try:

        import torch


        torch_version = (
            torch.__version__
        )


        cuda_version = (
            torch.version.cuda
        )


        cuda_available = (
            torch.cuda.is_available()
        )


    except Exception:

        torch_version = None

        cuda_version = None

        cuda_available = None


    git_commit = _git_output(
        "rev-parse",
        "HEAD",
    )


    git_status = _git_output(
        "status",
        "--porcelain",
    )


    return {

        "python":
            platform.python_version(),

        "platform":
            platform.platform(),

        "torch":
            torch_version,

        "cuda":
            cuda_version,

        "cuda_available":
            cuda_available,

        "transformers":
            _package_version(
                "transformers"
            ),

        "datasets":
            _package_version(
                "datasets"
            ),

        "huggingface_hub":
            _package_version(
                "huggingface_hub"
            ),

        "accelerate":
            _package_version(
                "accelerate"
            ),

        "git_commit":
            git_commit,

        "git_dirty": (
            None
            if git_status is None
            else bool(
                git_status
            )
        ),
    }
