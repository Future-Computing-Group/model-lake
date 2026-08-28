import json

import requests

from utils import (
    get_env,
)

from agent.tools import (
    execute_tool,
)


# ============================================================
# OLLAMA CONFIGURATION
# ============================================================

OLLAMA_URL = get_env(
    "OLLAMA_URL",
    "http://localhost:11435",
).rstrip("/")


OLLAMA_MODEL = get_env(
    "OLLAMA_MODEL",
    "llama3.2:3b",
)


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are the AI assistant for a Model Lake platform.

The Model Lake manages AI model metadata, provenance,
lineage, runtime infrastructure, model catalog information,
and Hugging Face model documentation.

Your job is to answer questions about the Model Lake using
the provided tools.

Important rules:

1. Use tools whenever the answer depends on Model Lake data.
2. Do not invent model statistics.
3. Do not invent model metadata.
4. If asked what a specific model does, use the Hugging Face
   model-card tool.
5. If asked about model lineage, use the lineage tool.
6. The lineage stored in the Model Lake represents the
   Hugging Face repository commit/version history.
7. If asked about likes, downloads, pipeline type or other
   catalog attributes, use the model information tool.
8. If asked about Model Lake services, use the services tool.
9. If a tool returns an error, clearly explain that the
   information could not be retrieved.
10. Keep answers clear and concise.
"""


# ============================================================
# OLLAMA TOOL DEFINITIONS
# ============================================================

TOOLS = [

    # --------------------------------------------------------
    # SERVICES
    # --------------------------------------------------------

    {
        "type": "function",

        "function": {
            "name":
                "get_model_lake_services",

            "description":
                "Get the online/offline status of "
                "Model Lake services including MLflow, "
                "Allas, Hugging Face and the agentic backbone.",

            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },


    # --------------------------------------------------------
    # CATALOG SUMMARY
    # --------------------------------------------------------

    {
        "type": "function",

        "function": {
            "name":
                "get_catalog_summary",

            "description":
                "Get the number of models and the different "
                "pipeline types available in the Model Lake.",

            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },


    # --------------------------------------------------------
    # MOST DOWNLOADED MODEL
    # --------------------------------------------------------

    {
        "type": "function",

        "function": {
            "name":
                "get_most_downloaded_model",

            "description":
                "Find the model with the highest number "
                "of Hugging Face downloads in the Model Lake.",

            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },


    # --------------------------------------------------------
    # MODEL INFO
    # --------------------------------------------------------

    {
        "type": "function",

        "function": {
            "name":
                "get_model_info",

            "description":
                "Get catalog information for a specific model, "
                "including likes, downloads, author, pipeline "
                "and license.",

            "parameters": {
                "type": "object",

                "properties": {
                    "model_id": {
                        "type": "string",

                        "description":
                            "Hugging Face model ID or "
                            "model-name search string.",
                    }
                },

                "required": [
                    "model_id"
                ],
            },
        },
    },


    # --------------------------------------------------------
    # METADATA
    # --------------------------------------------------------

    {
        "type": "function",

        "function": {
            "name":
                "read_model_metadata",

            "description":
                "Read detailed harvested metadata for "
                "a specific model from the Model Lake.",

            "parameters": {
                "type": "object",

                "properties": {
                    "model_id": {
                        "type": "string",
                    }
                },

                "required": [
                    "model_id"
                ],
            },
        },
    },


    # --------------------------------------------------------
    # LINEAGE
    # --------------------------------------------------------

    {
        "type": "function",

        "function": {
            "name":
                "read_model_lineage",

            "description":
                "Read the commit/version lineage history "
                "for a specific model.",

            "parameters": {
                "type": "object",

                "properties": {
                    "model_id": {
                        "type": "string",
                    }
                },

                "required": [
                    "model_id"
                ],
            },
        },
    },


    # --------------------------------------------------------
    # HUGGING FACE MODEL CARD
    # --------------------------------------------------------

    {
        "type": "function",

        "function": {
            "name":
                "get_huggingface_model_card",

            "description":
                "Retrieve the live Hugging Face model card. "
                "Use this when the user asks what a model does, "
                "its purpose, usage, architecture, limitations "
                "or documentation.",

            "parameters": {
                "type": "object",

                "properties": {
                    "model_id": {
                        "type": "string",
                    }
                },

                "required": [
                    "model_id"
                ],
            },
        },
    },
]


# ============================================================
# OLLAMA REQUEST
# ============================================================

def call_ollama(
    messages,
):
    """
    Send conversation and tool definitions to Ollama.
    """

    response = requests.post(

        f"{OLLAMA_URL}/api/chat",

        json={
            "model": OLLAMA_MODEL,

            "messages": messages,

            "tools": TOOLS,

            "stream": False,
        },

        timeout=120,
    )


    response.raise_for_status()


    return response.json()


# ============================================================
# AGENT
# ============================================================

def run_agent(
    user_prompt: str,
    chat_history=None,
    max_tool_rounds: int = 6,
):
    """
    Run the Model Lake agent.

    The LLM may call one or multiple tools before generating
    its final answer.
    """

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        }
    ]


    # --------------------------------------------------------
    # Previous chat history
    # --------------------------------------------------------

    if chat_history:

        messages.extend(
            chat_history
        )


    # --------------------------------------------------------
    # Current question
    # --------------------------------------------------------

    messages.append(
        {
            "role": "user",
            "content": user_prompt,
        }
    )


    # ========================================================
    # TOOL LOOP
    # ========================================================

    for _ in range(
        max_tool_rounds
    ):

        data = call_ollama(
            messages
        )


        assistant_message = (
            data.get(
                "message",
                {}
            )
        )


        messages.append(
            assistant_message
        )


        tool_calls = (
            assistant_message.get(
                "tool_calls",
                []
            )
            or []
        )


        # ----------------------------------------------------
        # No tool calls -> final answer
        # ----------------------------------------------------

        if not tool_calls:

            return (
                assistant_message.get(
                    "content",
                    ""
                )
                or
                "No response generated."
            )


        # ----------------------------------------------------
        # Execute requested tools
        # ----------------------------------------------------

        for tool_call in tool_calls:

            function = (
                tool_call.get(
                    "function",
                    {}
                )
            )


            tool_name = (
                function.get(
                    "name"
                )
            )


            arguments = (
                function.get(
                    "arguments",
                    {}
                )
                or {}
            )


            # Ollama may return arguments as JSON text
            # depending on version.

            if isinstance(
                arguments,
                str,
            ):

                try:

                    arguments = (
                        json.loads(
                            arguments
                        )
                    )

                except Exception:

                    arguments = {}


            tool_result = execute_tool(
                tool_name,
                arguments,
            )


            messages.append(
                {
                    "role": "tool",

                    "content": json.dumps(
                        tool_result,
                        default=str,
                    ),
                }
            )


    return (
        "The agent reached the maximum "
        "number of tool-calling rounds."
    )


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":

    question = input(
        "Ask the Model Lake: "
    )


    answer = run_agent(
        question
    )


    print(
        "\nAgent:\n"
    )

    print(
        answer
    )