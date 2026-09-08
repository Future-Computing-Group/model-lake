"""
Tool-using conversational agent for the Model Lake.

This module implements the orchestration layer of the Model Lake AI
assistant.

The agent uses a configured Ollama model, currently Llama 3.2 by
default, and provides it with a set of function/tool definitions.

When a user asks a question, the workflow is:

    User question
         ↓
    Ollama LLM
         ↓
    Does the model require Model Lake data?
         │
      ┌──┴──┐
      │     │
     No    Yes
      │     │
      │     ▼
      │  Tool call
      │     ↓
      │  tools.py
      │     ↓
      │  Tool result
      │     ↓
      └─────┤
            ▼
       Final answer

The LLM can perform multiple tool-calling rounds before returning a
final response.

The tool layer is responsible for accessing actual Model Lake data.
This prevents the LLM from needing to invent catalog statistics,
metadata, lineage information, or service status.
"""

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
#
# The agent communicates with an Ollama server through `/api/chat`.
# Both the endpoint and model can be overridden through the root
# project .env file.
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
#
# The system prompt defines when the agent should use tools and
# explicitly prevents it from inventing Model Lake information.
#
# It also clarifies the meaning of lineage in this prototype:
# lineage for harvested models represents Hugging Face repository
# commit/version history.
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
#
# These schemas are sent to Ollama so the LLM knows:
#
# - which tools exist,
# - what each tool does,
# - and which arguments are required.
#
# The actual Python implementations live in `agent/tools.py`.
# ============================================================

TOOLS = [

    # --------------------------------------------------------
    # MODEL LAKE SERVICE STATUS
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
    # CATALOG MODEL INFORMATION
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
    # HARVESTED METADATA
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
    # HARVESTED LINEAGE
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
    # LIVE HUGGING FACE MODEL CARD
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
    Send the current conversation and available tools to Ollama.

    Parameters
    ----------
    messages:
        Conversation in Ollama chat-message format.

    Returns
    -------
    dict
        Parsed Ollama response.

    Raises
    ------
    requests.HTTPError
        If the Ollama endpoint returns an unsuccessful HTTP status.
    """

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",

        json={
            "model":
                OLLAMA_MODEL,

            "messages":
                messages,

            "tools":
                TOOLS,

            "stream":
                False,
        },

        timeout=120,
    )


    response.raise_for_status()


    return response.json()


# ============================================================
# RUN AGENT
# ============================================================

def run_agent(
    user_prompt: str,
    chat_history=None,
    max_tool_rounds: int = 6,
):
    """
    Run one Model Lake agent conversation turn.

    The LLM can call one or multiple registered tools before
    generating its final answer.

    Parameters
    ----------
    user_prompt:
        Current user question.

    chat_history:
        Optional previous conversation messages in Ollama-compatible
        message format.

    max_tool_rounds:
        Maximum number of LLM/tool interaction rounds allowed before
        stopping.

    Returns
    -------
    str
        Final text response generated by the agent.

    Notes
    -----
    Each tool result is added back into the conversation as a
    `tool` message. Ollama can then use that information during the
    next reasoning/tool-selection round.
    """

    # ========================================================
    # INITIAL CONVERSATION
    # ========================================================

    messages = [
        {
            "role":
                "system",

            "content":
                SYSTEM_PROMPT,
        }
    ]


    # --------------------------------------------------------
    # Preserve previous user/assistant conversation when the
    # dashboard supplies chat history.
    # --------------------------------------------------------

    if chat_history:

        messages.extend(
            chat_history
        )


    # --------------------------------------------------------
    # Add the current user question.
    # --------------------------------------------------------

    messages.append(
        {
            "role":
                "user",

            "content":
                user_prompt,
        }
    )


    # ========================================================
    # TOOL-CALLING LOOP
    # ========================================================
    #
    # One round consists of:
    #
    #   1. Send messages to Ollama.
    #   2. Inspect requested tool calls.
    #   3. Execute those tools.
    #   4. Add tool results back to the conversation.
    #
    # If no tools are requested, the assistant content is treated
    # as the final response.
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


        # Preserve the assistant message because it may contain
        # tool-call information required by the next interaction.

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
        # No tool calls means the model has finished and produced
        # its final conversational answer.
        # ----------------------------------------------------

        if not tool_calls:

            return (
                assistant_message.get(
                    "content",
                    ""
                )
                or "No response generated."
            )


        # ====================================================
        # EXECUTE REQUESTED TOOLS
        # ====================================================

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


            # ------------------------------------------------
            # Ollama versions may represent function arguments
            # either as a dictionary or as JSON-encoded text.
            # Normalize both forms into a Python dictionary.
            # ------------------------------------------------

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


            # ------------------------------------------------
            # Execute the Python implementation registered in
            # agent/tools.py.
            # ------------------------------------------------

            tool_result = execute_tool(
                tool_name,
                arguments,
            )


            # ------------------------------------------------
            # Feed the result back to the LLM so it can either:
            #
            # - call another tool,
            # - combine several results,
            # - or generate the final answer.
            # ------------------------------------------------

            messages.append(
                {
                    "role":
                        "tool",

                    "content":
                        json.dumps(
                            tool_result,
                            default=str,
                        ),
                }
            )


    # Prevent a malformed or repetitive tool-calling interaction
    # from continuing indefinitely.

    return (
        "The agent reached the maximum "
        "number of tool-calling rounds."
    )


# ============================================================
# STANDALONE TEST
# ============================================================
#
# Allows quick command-line testing without launching Streamlit:
#
#     python -m agent.model_lake_agent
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