"""
Model deployment package.

This package contains the components used to deploy distilled Model
Lake artifacts into a local Kubernetes environment running through
Minikube.

The deployment workflow is:

    Completed distillation artifact
            ↓
    Persistent deployment job
            ↓
    Background deployment worker
            ↓
    Kubernetes Deployment + Service
            ↓
    Model inference server
            ↓
    Local port-forward
            ↓
    Health / Generate / Telemetry endpoints

The package exposes the main configuration and database helpers used
by the dashboard and other Model Lake components.
"""

from .database import (
    create_deployment_job,
    get_deployment_job,
    get_deployment_jobs,
)

from .models import (
    DeploymentConfig,
)