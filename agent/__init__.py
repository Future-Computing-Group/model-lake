"""
Model Lake AI Agent package.

This package exposes the conversational agent used to interact with
Model Lake information.

The agent uses a local LLM served through Ollama and can call
registered tools to retrieve:

- Model Lake service status,
- catalog statistics,
- model information,
- harvested metadata,
- repository lineage,
- and live Hugging Face model-card documentation.

The main public entry point is `run_agent()`.
"""

from .model_lake_agent import (
    run_agent,
)