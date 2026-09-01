from pathlib import Path
import sys

import streamlit as st


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)

if str(PROJECT_ROOT) not in sys.path:

    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )


# ============================================================
# PROJECT IMPORTS
# ============================================================

from dashboard.pages import (
    render_models_page,
    render_lineage_page,
    render_chat_agent_page,
    render_distillation_page,
    render_distilled_models_page,
    render_deployment_page,
    render_deployed_models_page,
    render_performance_page,
    render_harvester_page,
    render_recommender_page,
)

from utils import (
    check_mlflow_status,
    check_allas_status,
    check_huggingface_status,
    check_agentic_backbone_status,
)


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Model Lake",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# GLOBAL STYLING
# ============================================================

st.markdown(
    """
<style>

/* ==========================================================
   APPLICATION
   ========================================================== */

html,
body,
[data-testid="stAppViewContainer"] {
    background: #0b0f14;
    color: #eef4f8;
}


[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(
            circle at 85% -10%,
            rgba(46, 143, 190, 0.08),
            transparent 36%
        ),
        #0b0f14;
}


/* ==========================================================
   HIDE STREAMLIT MULTIPAGE NAVIGATION
   ========================================================== */

[data-testid="stSidebarNav"] {
    display: none;
}


/* ==========================================================
   MAIN CONTENT
   ========================================================== */

.block-container {
    max-width: 1500px;
    padding-top: 2.3rem;
    padding-left: 3rem;
    padding-right: 3rem;
    padding-bottom: 4rem;
}


/* ==========================================================
   SIDEBAR
   ========================================================== */

[data-testid="stSidebar"] {
    background:
        linear-gradient(
            180deg,
            #111821 0%,
            #0d141c 100%
        );

    border-right:
        1px solid
        rgba(148, 163, 184, 0.12);
}


[data-testid="stSidebarContent"] {
    padding-top: 1rem;
}


/* ==========================================================
   SIDEBAR TYPOGRAPHY
   ========================================================== */

[data-testid="stSidebar"] h1 {
    font-size: 1.35rem !important;
    font-weight: 680 !important;
    letter-spacing: -0.025em !important;
    margin-bottom: 0 !important;
}


[data-testid="stSidebar"] h3 {
    font-size: 0.68rem !important;

    font-weight: 650 !important;

    text-transform: uppercase;

    letter-spacing: 0.11em;

    color: #718293 !important;

    margin-top: 1.2rem !important;

    margin-bottom: 0.45rem !important;
}


[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #748697 !important;
    font-size: 0.75rem !important;
}


/* ==========================================================
   PAGE TYPOGRAPHY
   ========================================================== */

h1 {
    font-size: 2.15rem !important;
    font-weight: 680 !important;
    letter-spacing: -0.035em !important;
    color: #f1f6f9 !important;
}


h2 {
    font-size: 1.55rem !important;
    font-weight: 650 !important;
    letter-spacing: -0.025em !important;
}


h3 {
    font-size: 1.17rem !important;
    font-weight: 630 !important;
}


[data-testid="stCaptionContainer"] {
    color: #8797a5 !important;
}


/* ==========================================================
   SIDEBAR BUTTONS
   ========================================================== */

[data-testid="stSidebar"] .stButton > button {

    min-height: 2.5rem;

    border-radius: 8px;

    border:
        1px solid
        rgba(148, 163, 184, 0.14);

    background:
        rgba(255, 255, 255, 0.015);

    color: #b8c5cf;

    font-size: 0.83rem;

    font-weight: 520;

    text-align: left;

    justify-content: flex-start;

    padding-left: 0.85rem;

    transition:
        background 0.15s ease,
        border-color 0.15s ease,
        color 0.15s ease;
}


[data-testid="stSidebar"] .stButton > button:hover {

    background:
        rgba(57, 169, 220, 0.08);

    border-color:
        rgba(57, 169, 220, 0.30);

    color: #ffffff;
}


/* ==========================================================
   ACTIVE SIDEBAR BUTTON
   ========================================================== */

[data-testid="stSidebar"] .stButton > button[kind="primary"] {

    background:
        linear-gradient(
            90deg,
            rgba(57, 169, 220, 0.18),
            rgba(57, 169, 220, 0.07)
        );

    border:
        1px solid
        rgba(57, 169, 220, 0.40);

    box-shadow:
        inset 3px 0 0 #39a9dc;

    color: #eefaff;

    font-weight: 600;
}


/* ==========================================================
   NORMAL BUTTONS
   ========================================================== */

.stButton > button {

    border-radius: 8px;

    border:
        1px solid
        rgba(148, 163, 184, 0.18);

    font-weight: 530;
}


/* ==========================================================
   METRIC CARDS
   ========================================================== */

[data-testid="stMetric"] {

    background:
        linear-gradient(
            180deg,
            rgba(255, 255, 255, 0.026),
            rgba(255, 255, 255, 0.012)
        );

    border:
        1px solid
        rgba(148, 163, 184, 0.13);

    border-radius: 12px;

    padding:
        1rem
        1.1rem;

    min-height: 105px;
}


[data-testid="stMetricLabel"] {

    font-size: 0.72rem !important;

    color: #8999a7 !important;

    font-weight: 600 !important;

    text-transform: uppercase;

    letter-spacing: 0.055em;
}


[data-testid="stMetricValue"] {

    font-size: 1.65rem !important;

    color: #f3f8fb !important;

    font-weight: 620 !important;

    letter-spacing: -0.03em;
}


/* ==========================================================
   INPUTS
   ========================================================== */

[data-baseweb="input"] > div,
[data-baseweb="select"] > div,
[data-baseweb="base-input"] {

    background:
        #151d26 !important;

    border-color:
        rgba(148, 163, 184, 0.14) !important;

    border-radius:
        8px !important;
}


/* ==========================================================
   EXPANDERS
   ========================================================== */

[data-testid="stExpander"] {

    background:
        #111820;

    border:
        1px solid
        rgba(148, 163, 184, 0.13);

    border-radius:
        10px;
}


/* ==========================================================
   TABLES
   ========================================================== */

[data-testid="stDataFrame"] {

    border:
        1px solid
        rgba(148, 163, 184, 0.13);

    border-radius: 10px;

    overflow: hidden;
}


/* ==========================================================
   DIVIDERS
   ========================================================== */

hr {

    border: none !important;

    border-top:
        1px solid
        rgba(148, 163, 184, 0.12)
        !important;

    margin:
        1.35rem
        0 !important;
}


/* ==========================================================
   ALERTS
   ========================================================== */

[data-testid="stAlert"] {

    border-radius: 9px;

    border:
        1px solid
        rgba(148, 163, 184, 0.12);
}


/* ==========================================================
   REMOVE STREAMLIT FOOTER
   ========================================================== */

footer {
    visibility: hidden;
}


[data-testid="stDecoration"] {
    display: none;
}


/* ==========================================================
   SCROLLBAR
   ========================================================== */

::-webkit-scrollbar {
    width: 8px;
}


::-webkit-scrollbar-track {
    background: #0b1016;
}


::-webkit-scrollbar-thumb {

    background: #293744;

    border-radius: 20px;
}

</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# SESSION STATE
# ============================================================

if "dashboard_page" not in st.session_state:

    st.session_state[
        "dashboard_page"
    ] = "Models"


# ============================================================
# NAVIGATION HELPER
# ============================================================

def navigation_button(
    label,
    page_name,
):

    active = (
        st.session_state[
            "dashboard_page"
        ]
        == page_name
    )


    if st.button(
        label,
        key=f"nav_{page_name}",
        type=(
            "primary"
            if active
            else "secondary"
        ),
        use_container_width=True,
    ):

        st.session_state[
            "dashboard_page"
        ] = page_name

        st.rerun()


# ============================================================
# SERVICE STATUS
# ============================================================

def render_service_status(
    name,
    online,
):

    left, right = st.columns(
        [
            3,
            1,
        ]
    )


    with left:

        if online:

            st.caption(
                f"🟢  {name}"
            )

        else:

            st.caption(
                f"🔴  {name}"
            )


    with right:

        st.caption(
            "Online"
            if online
            else "Offline"
        )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    # ========================================================
    # BRAND
    # ========================================================

    st.title(
        "◈  Model Lake"
    )


    st.caption(
        "AI model governance & lifecycle platform"
    )


    st.divider()


    # ========================================================
    # DISCOVERY
    # ========================================================

    st.markdown(
        "### Discovery"
    )


    navigation_button(
        "Model Catalog",
        "Models",
    )


    navigation_button(
        "Harvest Models",
        "Harvester",
    )


    # ========================================================
    # MODEL LIFECYCLE
    # ========================================================

    st.markdown(
        "### Model Lifecycle"
    )


    navigation_button(
        "Distilled Models",
        "DistilledModels",
    )


    navigation_button(
        "Deployed Models",
        "DeployedModels",
    )


    navigation_button(
        "Performance",
        "Performance",
    )


    # ========================================================
    # INTELLIGENCE
    # ========================================================

    st.markdown(
        "### Intelligence"
    )

    navigation_button(
        "AI Recommender",
        "Recommender",
    )

    navigation_button(
        "AI Agent",
        "Agent",
    )


    # ========================================================
    # INFRASTRUCTURE
    # ========================================================

    st.divider()


    st.markdown(
        "### Infrastructure"
    )


    # ========================================================
    # CHECK SERVICES
    # ========================================================

    try:

        mlflow_online = (
            check_mlflow_status()
        )

    except Exception:

        mlflow_online = False


    try:

        allas_online = (
            check_allas_status()
        )

    except Exception:

        allas_online = False


    try:

        huggingface_online = (
            check_huggingface_status()
        )

    except Exception:

        huggingface_online = False


    try:

        agentic_backbone_online = (
            check_agentic_backbone_status()
        )

    except Exception:

        agentic_backbone_online = False


    # ========================================================
    # SERVICE STATES
    # ========================================================

    render_service_status(
        "MLflow",
        mlflow_online,
    )


    render_service_status(
        "Allas Storage",
        allas_online,
    )


    render_service_status(
        "Hugging Face",
        huggingface_online,
    )


    render_service_status(
        "Agent Backbone",
        agentic_backbone_online,
    )


    # ========================================================
    # HEALTH
    # ========================================================

    st.write("")


    core_services_healthy = (

        mlflow_online
        and allas_online
        and agentic_backbone_online
    )


    if core_services_healthy:

        st.success(
            "Systems operational",
            icon="✅",
        )

    else:

        st.warning(
            "Service attention required",
            icon="⚠️",
        )


# ============================================================
# ROUTER
# ============================================================

page = (
    st.session_state[
        "dashboard_page"
    ]
)


# ============================================================
# MODEL CATALOG
# ============================================================

if page == "Models":

    render_models_page()


# ============================================================
# LINEAGE
# ============================================================

elif page == "Lineage":

    render_lineage_page()


# ============================================================
# AI AGENT
# ============================================================

elif page == "Agent":

    render_chat_agent_page()

# ============================================================
# AI AGENT
# ============================================================

elif page == "Recommender":

    render_recommender_page()


# ============================================================
# DISTILLATION
# ============================================================

elif page == "Distillation":

    render_distillation_page()


# ============================================================
# DISTILLED MODELS
# ============================================================

elif page == "DistilledModels":

    render_distilled_models_page()


# ============================================================
# DEPLOYED MODELS
# ============================================================

elif page == "DeployedModels":

    render_deployed_models_page()


# ============================================================
# DEPLOYMENT
# ============================================================

elif page == "Deployment":

    render_deployment_page()


# ============================================================
# PERFORMANCE
# ============================================================

elif page == "Performance":

    render_performance_page()


# ============================================================
# HARVESTER
# ============================================================

elif page == "Harvester":

    render_harvester_page()


# ============================================================
# FALLBACK
# ============================================================

else:

    st.session_state[
        "dashboard_page"
    ] = "Models"

    st.rerun()