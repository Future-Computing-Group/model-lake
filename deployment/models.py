"""
Configuration structures for Model Lake deployment jobs.

DeploymentConfig contains the information required to deploy one
completed distilled model artifact.

The configuration is first persisted in SQLite and is then consumed
by the background deployment worker.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class DeploymentConfig:
    """
    Configuration for one model deployment.

    Parameters
    ----------
    artifact_path:
        Local path to a completed distilled Hugging Face model
        directory.

    distillation_job_id:
        Identifier of the distillation job that produced the model.

    namespace:
        Kubernetes namespace in which the model will be deployed.

    replicas:
        Desired number of model-server Pods.

    local_port_start, local_port_end:
        Localhost port range used when selecting a port for
        Kubernetes port forwarding.

    job_id:
        Optional deployment job identifier. When omitted, the
        database layer generates one automatically.
    """

    artifact_path: str

    distillation_job_id: str

    namespace: str = "model-lake"

    replicas: int = 1

    local_port_start: int = 8101

    local_port_end: int = 8199

    job_id: Optional[str] = None