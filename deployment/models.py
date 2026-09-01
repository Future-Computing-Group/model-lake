from dataclasses import dataclass
from typing import Optional


@dataclass
class DeploymentConfig:
    artifact_path: str
    distillation_job_id: str

    namespace: str = "model-lake"

    replicas: int = 1

    local_port_start: int = 8101
    local_port_end: int = 8199

    job_id: Optional[str] = None