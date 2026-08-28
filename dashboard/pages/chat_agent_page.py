import streamlit as st

from agent import (
    run_agent,
)


# ============================================================
# CHAT AGENT PAGE
# ============================================================

def render_chat_agent_page():

    st.title(
        "Model Lake AI Agent"
    )

    st.caption(
        "Ask questions about models, metadata, lineage, "
        "services, Hugging Face model cards, and the Model Lake catalog."
    )


    # ========================================================
    # SESSION STATE
    # ========================================================

    if (
        "agent_messages"
        not in st.session_state
    ):

        st.session_state[
            "agent_messages"
        ] = [
            {
                "role": "assistant",
                "content": (
                    "Hello. I can help you explore the Model Lake. "
                    "You can ask me about available models, pipelines, "
                    "downloads, likes, lineage, metadata, or what a "
                    "specific Hugging Face model does."
                ),
            }
        ]


    # ========================================================
    # TOP CONTROLS
    # ========================================================

    col1, col2 = st.columns(
        [4, 1]
    )


    with col1:

        st.info(
            "Connected to the Model Lake agentic backbone."
        )


    with col2:

        if st.button(
            "Clear Chat",
            use_container_width=True,
        ):

            st.session_state[
                "agent_messages"
            ] = [
                {
                    "role": "assistant",
                    "content": (
                        "Chat cleared. "
                        "What would you like to know about the Model Lake?"
                    ),
                }
            ]

            st.rerun()


    st.divider()


    # ========================================================
    # EXAMPLE QUESTIONS
    # ========================================================

    with st.expander(
        "Example questions"
    ):

        st.markdown(
            """
- What services are currently available in the Model Lake?
- How many different pipeline types are available?
- Which model has the most downloads?
- How many likes does a specific model have?
- Explain what a specific model does.
- Show me the lineage of a model.
- What metadata is stored for a model?
- Which models use the text-generation pipeline?
            """
        )


    # ========================================================
    # DISPLAY CHAT HISTORY
    # ========================================================

    for message in (
        st.session_state[
            "agent_messages"
        ]
    ):

        with st.chat_message(
            message["role"]
        ):

            st.markdown(
                message["content"]
            )


    # ========================================================
    # CHAT INPUT
    # ========================================================

    user_prompt = st.chat_input(
        "Ask the Model Lake..."
    )


    if user_prompt:

        # ----------------------------------------------------
        # Save user message
        # ----------------------------------------------------

        st.session_state[
            "agent_messages"
        ].append(
            {
                "role": "user",
                "content": user_prompt,
            }
        )


        # ----------------------------------------------------
        # Display user message immediately
        # ----------------------------------------------------

        with st.chat_message(
            "user"
        ):

            st.markdown(
                user_prompt
            )


        # ----------------------------------------------------
        # Prepare history for the agent
        # ----------------------------------------------------

        chat_history = []

        for message in (
            st.session_state[
                "agent_messages"
            ][:-1]
        ):

            if message["role"] in [
                "user",
                "assistant",
            ]:

                chat_history.append(
                    {
                        "role": (
                            message[
                                "role"
                            ]
                        ),

                        "content": (
                            message[
                                "content"
                            ]
                        ),
                    }
                )


        # ----------------------------------------------------
        # Run agent
        # ----------------------------------------------------

        with st.chat_message(
            "assistant"
        ):

            with st.spinner(
                "Thinking..."
            ):

                try:

                    answer = run_agent(
                        user_prompt=user_prompt,
                        chat_history=chat_history,
                    )

                except Exception as e:

                    answer = (
                        "I could not complete the request because "
                        f"the agent encountered an error: {e}"
                    )


            st.markdown(
                answer
            )


        # ----------------------------------------------------
        # Save assistant response
        # ----------------------------------------------------

        st.session_state[
            "agent_messages"
        ].append(
            {
                "role": "assistant",
                "content": answer,
            }
        )