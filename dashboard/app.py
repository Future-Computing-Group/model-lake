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
    page_icon="🧠",
    layout="wide",
)


# ============================================================
# SERVICE STATUS HELPER
# ============================================================

def render_service_status(
    name: str,
    online: bool,
):
    """
    Render one service status row in the sidebar.
    """

    if online:
        color = "#22c55e"
        status = "Online"

        animation = """
            animation: pulseStatus 1.8s ease-in-out infinite;
        """

    else:
        color = "#ef4444"
        status = "Offline"
        animation = ""


    st.html(
        f"""
<style>

@keyframes pulseStatus {{
    0% {{
        box-shadow: 0 0 4px {color};
        opacity: 0.75;
    }}

    50% {{
        box-shadow:
            0 0 8px {color},
            0 0 14px {color};
        opacity: 1;
    }}

    100% {{
        box-shadow: 0 0 4px {color};
        opacity: 0.75;
    }}
}}

</style>


<div style="
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 4px;
    margin: 4px 0;
">

    <div style="
        display: flex;
        align-items: center;
        gap: 10px;
    ">

        <div style="
            width: 10px;
            height: 10px;
            border-radius: 50%;
            background-color: {color};
            flex-shrink: 0;
            {animation}
        ">
        </div>

        <span style="
            font-size: 14px;
            font-weight: 500;
        ">
            {name}
        </span>

    </div>

    <span style="
        font-size: 12px;
        color: {color};
        font-weight: 600;
    ">
        {status}
    </span>

</div>
"""
    )


# ============================================================
# SESSION STATE
# ============================================================

if "dashboard_page" not in st.session_state:
    st.session_state[
        "dashboard_page"
    ] = "Models"


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    st.title(
        "Model Lake"
    )

    st.caption(
        "Model governance and lifecycle management"
    )

    st.divider()


    # ========================================================
    # NAVIGATION
    # ========================================================

    st.markdown(
        "### Navigation"
    )


    # --------------------------------------------------------
    # MODEL CATALOG
    # --------------------------------------------------------

    if st.button(
        "Model Catalog",
        use_container_width=True,
    ):

        st.session_state[
            "dashboard_page"
        ] = "Models"

        st.rerun()

    # --------------------------------------------------------
    # DISTILLED MODELS
    # --------------------------------------------------------
    
    if st.button(
        "Distilled Models",
        use_container_width=True,
    ):

        st.session_state[
            "dashboard_page"
        ] = "DistilledModels"

        st.rerun()

    # --------------------------------------------------------
    # DEPLOYED MODELS
    # --------------------------------------------------------
    
    if st.button(
        "Deployed Models",
        use_container_width=True,
    ):

        st.session_state[
            "dashboard_page"
        ] = "DeployedModels"

        st.rerun()

    # --------------------------------------------------------
    # HARVEST MODELS
    # --------------------------------------------------------
    
    if st.button(
        "Harvest Models",
        use_container_width=True,
    ):

        st.session_state[
            "dashboard_page"
        ] = "Harvester"

        st.rerun()


    # --------------------------------------------------------
    # AI AGENT
    # --------------------------------------------------------

    if st.button(
        "AI Agent",
        use_container_width=True,
    ):

        st.session_state[
            "dashboard_page"
        ] = "Agent"

        st.rerun()


    st.divider()


    # ========================================================
    # SYSTEM STATUS
    # ========================================================

    st.markdown(
        "### System Status"
    )


    # --------------------------------------------------------
    # CHECK SERVICES
    # --------------------------------------------------------

    mlflow_online = (
        check_mlflow_status()
    )


    allas_online = (
        check_allas_status()
    )


    huggingface_online = (
        check_huggingface_status()
    )


    agentic_backbone_online = (
        check_agentic_backbone_status()
    )


    # --------------------------------------------------------
    # RENDER SERVICE STATUS
    # --------------------------------------------------------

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
        "Agentic Backbone",
        agentic_backbone_online,
    )


    st.divider()


    # ========================================================
    # OVERALL HEALTH
    # ========================================================

    core_services_healthy = (
        mlflow_online
        and allas_online
        and agentic_backbone_online
    )


    if core_services_healthy:

        st.success(
            "Core services operational"
        )

    else:

        st.error(
            "Service attention required"
        )


    st.caption(
        "Live Model Lake infrastructure status"
    )


# ============================================================
# ROUTER
# ============================================================

page = st.session_state[
    "dashboard_page"
]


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
# Distillation
# ============================================================

elif page == "DeployedModels":

    render_deployed_models_page()

# ============================================================
# Deployment
# ============================================================

elif page == "Distillation":

    render_distillation_page()

# ============================================================
# Distilled Models
# ============================================================

elif page == "DistilledModels":

    render_distilled_models_page()

# ============================================================
# Deployment Page
# ============================================================

elif page == "Deployment":

    render_deployment_page()

# ============================================================
# Performance
# ============================================================

elif page == "Performance":

    render_performance_page()

# ============================================================
# Harvester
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