# Agent Module

## 1. Purpose

The Agent module provides a conversational interface for interacting with the Model Lake.

It uses a local LLM served through Ollama and allows the model to call a controlled set of tools for retrieving real Model Lake information.

The agent can answer questions about:

- Model Lake service availability,
- catalog statistics,
- individual model information,
- model metadata,
- model lineage,
- and Hugging Face model documentation.

The main design principle is that the LLM should **not invent Model Lake data**.

When an answer depends on actual Model Lake state, the agent uses tools to retrieve the information from the appropriate source.

---

## 2. High-Level Architecture

```text
User
  │
  ▼
Model Lake Agent
Llama 3.2 via Ollama
  │
  ▼
Does the question require Model Lake data?
  │
  ├──────────── No ────────────► Generate answer
  │
  └──────────── Yes
                 │
                 ▼
              Select Tool
                 │
                 ▼
              tools.py
                 │
        ┌────────┼─────────┬─────────────┐
        │        │         │             │
        ▼        ▼         ▼             ▼
     Catalog   Allas   Hugging Face   Service Checks
        │        │         │             │
        └────────┴────┬────┴─────────────┘
                     ▼
                Tool Result
                     │
                     ▼
                 Ollama LLM
                     │
                     ▼
                Final Answer
```

---

## 3. Files

```text
agent/
├── __init__.py
├── model_lake_agent.py
└── tools.py
```

### `__init__.py`

Exports the main public agent function:

```python
run_agent
```

### `model_lake_agent.py`

Implements:

- Ollama configuration,
- system instructions,
- tool definitions,
- tool-calling loop,
- conversation handling,
- and final response generation.

### `tools.py`

Implements the actual Python functions called by the LLM.

These tools interact with:

- the Catalog module,
- Allas Object Storage,
- Hugging Face,
- and Model Lake service-health utilities.

---

## 4. Agentic Backbone

The agent uses Ollama as the LLM-serving layer.

Configuration is loaded from the root `.env` file.

Example:

```env
OLLAMA_URL=http://localhost:11435
OLLAMA_MODEL=llama3.2:3b
```

The current default model is:

```text
llama3.2:3b
```

The Ollama chat API is accessed through:

```text
/api/chat
```

---

## 5. System Prompt

The system prompt defines the behaviour expected from the agent.

Important rules include:

- use tools when an answer depends on Model Lake data,
- do not invent model statistics,
- do not invent metadata,
- use the model-card tool when asked what a model does,
- use the lineage tool for repository history,
- use catalog tools for likes, downloads, licenses, and pipeline information,
- use the services tool for infrastructure status,
- explain tool errors rather than hiding them,
- keep responses concise.

These rules reduce hallucination when answering questions about Model Lake state.

---

## 6. Tool Calling

The agent uses Ollama function calling.

Each available tool is described using a function schema.

Conceptually:

```text
Tool Name
   +
Tool Description
   +
Expected Arguments
```

are sent to Ollama along with the conversation.

The LLM decides whether one or more tools are required.

---

## 7. Available Tools

The current agent exposes the following tools.

### `get_model_lake_services`

Returns the online/offline state of important Model Lake services.

Current checks include:

- MLflow,
- Allas Storage,
- Hugging Face,
- Agentic Backbone.

Example output:

```json
{
    "MLflow": "online",
    "Allas Storage": "online",
    "Hugging Face": "online",
    "Agentic Backbone": "online"
}
```

---

### `get_catalog_summary`

Returns basic information about the current Model Lake catalog.

The result includes:

- total number of models,
- number of pipeline types,
- list of pipeline types.

Example:

```json
{
    "total_models": 250,
    "pipeline_count": 8,
    "pipeline_types": [
        "question-answering",
        "summarization",
        "text-classification"
    ]
}
```

The exact values depend on the current Model Lake contents.

---

### `get_most_downloaded_model`

Returns the catalog model with the highest Hugging Face download count.

The result includes:

- model ID,
- downloads,
- likes,
- pipeline,
- license.

Downloads are popularity metadata and should not be interpreted as model quality.

---

### `get_model_info`

Returns normalized catalog information for a selected model.

Fields include:

```text
model_id
author
pipeline
license
downloads
likes
created_at
last_modified
```

The lookup first attempts an exact case-insensitive model ID match.

If no exact match exists, it performs a partial string search.

This allows queries such as:

```text
TinyLlama
```

without always requiring the complete Hugging Face namespace.

---

### `read_model_metadata`

Retrieves detailed metadata already harvested into the Model Lake.

The data comes from CSC Allas Object Storage through the Catalog module.

This represents the metadata snapshot stored during harvesting.

---

### `read_model_lineage`

Retrieves lineage information stored by the Harvester.

For harvested Hugging Face models, lineage represents:

```text
repository commit/version history
```

The result includes:

- model ID,
- commit count,
- complete lineage records.

---

### `get_huggingface_model_card`

Retrieves the current Hugging Face model card.

This tool is intended for questions such as:

- What does this model do?
- What is its intended use?
- What architecture does it use?
- What limitations are documented?
- How was it trained?

The tool retrieves the model card using the Hugging Face Hub.

---

## 8. Stored Metadata vs Live Model Card

The agent deliberately has separate tools for Model Lake metadata and Hugging Face documentation.

### Model Lake metadata

```text
read_model_metadata()
```

means:

> Retrieve the metadata stored by the Model Lake when the model was harvested.

Source:

```text
Allas Object Storage
```

### Hugging Face model card

```text
get_huggingface_model_card()
```

means:

> Retrieve the current documentation available from Hugging Face.

Source:

```text
Hugging Face Hub
```

Therefore:

```text
Harvested metadata
      ↓
Stored Model Lake snapshot

Live model card
      ↓
Current external Hugging Face documentation
```

---

## 9. Model Card Truncation

Hugging Face model cards can be very large.

The current implementation limits returned model-card text to approximately:

```text
12000 characters
```

When the card is longer, the response is truncated.

This helps keep the tool output manageable for the relatively small agent model.

---

## 10. Tool Dispatcher

The tool registry is stored in:

```python
TOOL_FUNCTIONS
```

It maps names exposed to the LLM to their actual Python implementations.

Conceptually:

```text
"get_model_info"
        ↓
get_model_info()

"read_model_lineage"
        ↓
read_model_lineage()
```

All LLM-requested tools pass through:

```python
execute_tool()
```

This keeps tool execution centralized.

---

## 11. Tool Error Handling

Tools do not normally propagate errors directly to the LLM orchestration layer.

Instead, failures are converted into structured results such as:

```json
{
    "error": "Model 'example' was not found."
}
```

This allows the agent to explain retrieval failures naturally.

Typical failures may include:

- model not found,
- catalog unavailable,
- Allas unavailable,
- Hugging Face unavailable,
- invalid tool arguments,
- unknown tool names.

---

## 12. Agent Execution Flow

A normal request follows:

```text
1. Create system message
2. Add previous chat history
3. Add current user question
4. Send conversation + tools to Ollama
5. Inspect assistant response
6. If no tool is requested:
       return final answer
7. If tools are requested:
       execute them
8. Append tool results
9. Send updated conversation to Ollama
10. Repeat until final answer
```

---

## 13. Multiple Tool Calls

One user question may require information from several sources.

Example:

```text
"What does TinyLlama do, what is its license,
and what lineage do we have for it?"
```

The agent may use:

```text
get_huggingface_model_card
          +
get_model_info
          +
read_model_lineage
```

before generating the final response.

---

## 14. Maximum Tool Rounds

The current default is:

```text
6 tool-calling rounds
```

This prevents a malformed interaction from creating an infinite tool loop.

If the limit is reached, the agent returns:

```text
The agent reached the maximum number of tool-calling rounds.
```

---

## 15. Chat History

`run_agent()` optionally accepts previous conversation history.

This allows the dashboard to preserve context across multiple conversational turns.

Conceptually:

```text
System Prompt
      +
Previous User/Assistant Messages
      +
Current User Question
      ↓
Ollama
```

---

## 16. Interaction with the Catalog

Several tools depend on:

```text
catalog.get_catalog_models()
```

The Catalog module itself combines:

```text
MLflow
   +
Allas
```

Therefore, when the agent asks for model statistics or catalog attributes, the flow is:

```text
Agent
   ↓
tools.py
   ↓
Catalog
   ↓
MLflow + Allas
```

---

## 17. Interaction with Allas

The agent accesses Allas indirectly through the Catalog module for:

- stored model metadata,
- stored lineage.

The agent does not enumerate the Allas bucket directly.

---

## 18. Interaction with Hugging Face

The agent accesses Hugging Face directly only for model cards.

This provides access to live external documentation when the user asks about the purpose or usage of a model.

---

## 19. Service Status Checks

Service checks are implemented through shared functions in:

```text
utils.py
```

The agent only receives normalized states:

```text
online
offline
```

This provides a simple conversational status view without exposing lower-level connection logic.

---

## 20. Standalone Testing

The agent can be tested without launching Streamlit.

Run:

```bash
python -m agent.model_lake_agent
```

The command prompts:

```text
Ask the Model Lake:
```

After entering a question, the agent performs the same tool-calling flow used by the dashboard.

---

## 21. Complete Architecture

```text
Dashboard / User
       │
       ▼
run_agent()
       │
       ▼
Ollama / Llama 3.2
       │
       ▼
Tool selection
       │
       ▼
execute_tool()
       │
       ├────────► Service checks
       │
       ├────────► Catalog
       │              │
       │              ├── MLflow
       │              └── Allas
       │
       └────────► Hugging Face Model Card
                      │
                      ▼
                 Tool Results
                      │
                      ▼
                  Ollama LLM
                      │
                      ▼
                  Final Answer
```

---

## 22. Design Decisions

### Why use tools instead of passing all Model Lake data to the LLM?

The Model Lake can contain hundreds of models and large metadata records.

Loading everything into each prompt would be:

- inefficient,
- difficult to scale,
- and likely to exceed the context capacity of the agent.

Tools allow the LLM to retrieve only the information needed for the current question.

---

### Why separate LLM reasoning from data access?

The LLM decides:

```text
What information do I need?
```

The tools decide:

```text
How do I retrieve that information?
```

This separation makes the agent easier to maintain and reduces hallucination of Model Lake state.

---

## 23. Limitations and Future Work

Current limitations include:

- the available tool set is relatively small,
- the agent mainly supports harvested-model information,
- runtime deployment information is not yet exposed as an agent tool,
- distillation jobs are not yet exposed through the agent,
- evaluation history is not yet queryable through the agent,
- no explicit permission or role-based access model is implemented.

Possible future tools could include:

- deployed-model status,
- evaluation history,
- distillation provenance,
- model recommendation,
- resource usage,
- model comparison,
- and lifecycle actions.

Any future write/action tools should be designed with additional governance and authorization controls.