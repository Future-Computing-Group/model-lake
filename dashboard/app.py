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
   MODEL LAKE - LIGHT PROFESSIONAL THEME
   ========================================================== */

:root {

    --ml-bg:
        #F6F8FB;

    --ml-surface:
        #FFFFFF;

    --ml-surface-soft:
        #F9FBFD;

    --ml-sidebar:
        #EEF2F7;

    --ml-border:
        #D6DFE8;

    --ml-border-soft:
        #E4E9EF;

    --ml-text:
        #172033;

    --ml-text-secondary:
        #40556A;

    --ml-text-muted:
        #526779;

    --ml-text-soft:
        #64788A;

    --ml-navy:
        #123E6A;

    --ml-navy-hover:
        #0C3157;

    --ml-navy-dark:
        #092847;

    --ml-navy-soft:
        #E7EEF6;

    --ml-success:
        #177245;

    --ml-warning:
        #A66300;

    --ml-error:
        #B42318;
}


/* ==========================================================
   APPLICATION
   ========================================================== */

html,
body,
[data-testid="stAppViewContainer"] {

    background:
        var(--ml-bg);

    color:
        var(--ml-text);
}


[data-testid="stAppViewContainer"] {

    background:

        radial-gradient(
            circle at 90% -10%,
            rgba(
                18,
                62,
                106,
                0.045
            ),
            transparent 35%
        ),

        var(--ml-bg);
}


/* ==========================================================
   HIDE DEFAULT STREAMLIT NAVIGATION
   ========================================================== */

[data-testid="stSidebarNav"] {

    display:
        none;
}


/* ==========================================================
   MAIN CONTENT
   ========================================================== */

.block-container {

    max-width:
        1500px;

    padding-top:
        2.15rem;

    padding-left:
        3rem;

    padding-right:
        3rem;

    padding-bottom:
        4rem;
}


/* ==========================================================
   GLOBAL TEXT
   ========================================================== */

html,
body,
p,
span,
label,
div {

    text-rendering:
        optimizeLegibility;
}


[data-testid="stMarkdownContainer"] {

    color:
        var(--ml-text);
}


[data-testid="stMarkdownContainer"] p {

    color:
        #263B4F;
}


/* ==========================================================
   PAGE HEADINGS
   ========================================================== */

h1 {

    font-size:
        2.15rem !important;

    line-height:
        1.15 !important;

    font-weight:
        720 !important;

    letter-spacing:
        -0.035em !important;

    color:
        #102A43 !important;
}


h2 {

    font-size:
        1.55rem !important;

    font-weight:
        690 !important;

    letter-spacing:
        -0.025em !important;

    color:
        #17324D !important;
}


h3 {

    font-size:
        1.17rem !important;

    font-weight:
        660 !important;

    color:
        #1F3850 !important;
}


/* ==========================================================
   CAPTIONS / SMALL MUTED TEXT
   ========================================================== */

[data-testid="stCaptionContainer"] {

    color:
        #465D71 !important;

    font-size:
        0.89rem !important;

    font-weight:
        520 !important;

    line-height:
        1.5 !important;

    opacity:
        1 !important;
}


[data-testid="stCaptionContainer"] p,
[data-testid="stCaptionContainer"] span {

    color:
        #465D71 !important;

    opacity:
        1 !important;
}


/* ==========================================================
   GENERIC SMALL TEXT
   ========================================================== */

small {

    color:
        #4B6276 !important;

    font-weight:
        500 !important;

    opacity:
        1 !important;
}


/* ==========================================================
   SIDEBAR
   ========================================================== */

[data-testid="stSidebar"] {

    background:
        linear-gradient(
            180deg,
            #F1F4F8 0%,
            #E9EEF4 100%
        );

    border-right:
        1px solid
        #D2DBE5;
}


[data-testid="stSidebarContent"] {

    padding-top:
        1rem;
}


/* ==========================================================
   SIDEBAR BRAND
   ========================================================== */

[data-testid="stSidebar"] h1 {

    font-size:
        1.42rem !important;

    font-weight:
        740 !important;

    letter-spacing:
        -0.025em !important;

    color:
        var(--ml-navy) !important;

    margin-bottom:
        0 !important;
}


[data-testid="stSidebar"]
[data-testid="stCaptionContainer"] {

    color:
        #42596D !important;

    font-size:
        0.80rem !important;

    font-weight:
        520 !important;

    opacity:
        1 !important;
}


[data-testid="stSidebar"]
[data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"]
[data-testid="stCaptionContainer"] span {

    color:
        #42596D !important;

    opacity:
        1 !important;
}


/* ==========================================================
   SIDEBAR SECTION LABELS
   ========================================================== */

[data-testid="stSidebar"] h3 {

    font-size:
        0.72rem !important;

    font-weight:
        760 !important;

    letter-spacing:
        0.10em !important;

    text-transform:
        uppercase;

    color:
        #34546F !important;

    margin-top:
        0.85rem !important;

    margin-bottom:
        0.35rem !important;
}


/* ==========================================================
   SIDEBAR SMALL TEXT / STATUS
   ========================================================== */

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {

    color:
        #40576B;
}


[data-testid="stSidebar"] small {

    color:
        #40576B !important;

    font-weight:
        520 !important;

    opacity:
        1 !important;
}


/* ==========================================================
   SIDEBAR NAVIGATION BUTTONS
   ========================================================== */

[data-testid="stSidebar"]
.stButton > button {

    min-height:
        2.35rem;

    border-radius:
        8px;

    border:
        1px solid
        #D0DAE4;

    background:
        rgba(
            255,
            255,
            255,
            0.82
        );

    color:
        #263D53 !important;

    font-size:
        0.86rem;

    font-weight:
        600;

    text-align:
        left;

    justify-content:
        flex-start;

    padding-left:
        0.9rem;

    box-shadow:
        0 1px 2px
        rgba(
            19,
            41,
            63,
            0.03
        );

    transition:
        background 0.15s ease,
        border-color 0.15s ease,
        color 0.15s ease,
        transform 0.15s ease,
        box-shadow 0.15s ease;
}


/* ==========================================================
   FORCE NORMAL SIDEBAR BUTTON TEXT
   ========================================================== */

[data-testid="stSidebar"]
.stButton > button:not([kind="primary"]) * {

    color:
        #263D53 !important;
}


/* ==========================================================
   SIDEBAR HOVER
   ========================================================== */

[data-testid="stSidebar"]
.stButton > button:hover {

    background:
        #E1E9F2;

    border-color:
        #91A6BA;

    color:
        var(--ml-navy) !important;

    transform:
        translateY(-1px);
}


[data-testid="stSidebar"]
.stButton > button:hover * {

    color:
        var(--ml-navy) !important;
}


/* ==========================================================
   ACTIVE SIDEBAR BUTTON
   ========================================================== */

[data-testid="stSidebar"]
.stButton > button[kind="primary"] {

    background:
        linear-gradient(
            135deg,
            #194D7C 0%,
            #123E6A 100%
        ) !important;

    border:
        1px solid
        #123E6A !important;

    color:
        #FFFFFF !important;

    font-weight:
        680 !important;

    box-shadow:
        0 4px 10px
        rgba(
            18,
            62,
            106,
            0.20
        );
}


/* ==========================================================
   FORCE PRIMARY BUTTON TEXT WHITE
   ========================================================== */

[data-testid="stSidebar"]
.stButton > button[kind="primary"] * {

    color:
        #FFFFFF !important;

    fill:
        #FFFFFF !important;
}


/* ==========================================================
   ACTIVE SIDEBAR HOVER
   ========================================================== */

[data-testid="stSidebar"]
.stButton > button[kind="primary"]:hover {

    background:
        #0C3157 !important;

    border-color:
        #0C3157 !important;

    color:
        #FFFFFF !important;
}


[data-testid="stSidebar"]
.stButton > button[kind="primary"]:hover * {

    color:
        #FFFFFF !important;

    fill:
        #FFFFFF !important;
}


/* ==========================================================
   GLOBAL SECONDARY BUTTONS
   ========================================================== */

.stButton > button {

    min-height:
        2.55rem;

    border-radius:
        8px;

    border:
        1px solid
        #C8D3DE;

    background:
        #FFFFFF;

    color:
        #21384E !important;

    font-weight:
        610;

    transition:
        all
        0.15s ease;
}


.stButton > button:not([kind="primary"]) * {

    color:
        #21384E !important;
}


.stButton > button:not([kind="primary"]):hover {

    background:
        #EEF3F7;

    border-color:
        #869CAF;

    color:
        var(--ml-navy) !important;

    transform:
        translateY(-1px);
}


.stButton > button:not([kind="primary"]):hover * {

    color:
        var(--ml-navy) !important;
}


/* ==========================================================
   GLOBAL PRIMARY BUTTONS
   ========================================================== */

.stButton > button[kind="primary"] {

    background:
        linear-gradient(
            135deg,
            #194D7C 0%,
            #123E6A 100%
        ) !important;

    border:
        1px solid
        #123E6A !important;

    color:
        #FFFFFF !important;

    font-weight:
        680 !important;

    box-shadow:
        0 3px 8px
        rgba(
            18,
            62,
            106,
            0.18
        );
}


.stButton > button[kind="primary"] * {

    color:
        #FFFFFF !important;

    fill:
        #FFFFFF !important;
}


.stButton > button[kind="primary"]:hover {

    background:
        #0C3157 !important;

    border-color:
        #0C3157 !important;

    color:
        #FFFFFF !important;

    transform:
        translateY(-1px);
}


.stButton > button[kind="primary"]:hover * {

    color:
        #FFFFFF !important;

    fill:
        #FFFFFF !important;
}


/* ==========================================================
   DISABLED BUTTONS
   ========================================================== */

.stButton > button:disabled {

    background:
        #E7EBEF !important;

    border-color:
        #D2D9E0 !important;

    color:
        #647382 !important;

    opacity:
        1 !important;
}


.stButton > button:disabled * {

    color:
        #647382 !important;
}


/* ==========================================================
   LINK BUTTONS
   ========================================================== */

[data-testid="stLinkButton"] a {

    min-height:
        2.55rem;

    border-radius:
        8px !important;

    border:
        1px solid
        #C8D3DE !important;

    background:
        #FFFFFF !important;

    color:
        var(--ml-navy) !important;

    font-weight:
        620 !important;
}


[data-testid="stLinkButton"] a * {

    color:
        var(--ml-navy) !important;
}


[data-testid="stLinkButton"] a:hover {

    background:
        #E8EEF5 !important;

    border-color:
        #8197AB !important;
}


/* ==========================================================
   METRIC CARDS
   ========================================================== */

[data-testid="stMetric"] {

    background:
        linear-gradient(
            180deg,
            #FFFFFF 0%,
            #FBFCFD 100%
        );

    border:
        1px solid
        var(--ml-border);

    border-radius:
        12px;

    padding:
        1rem
        1.1rem;

    min-height:
        108px;

    box-shadow:
        0 2px 6px
        rgba(
            19,
            41,
            63,
            0.045
        );
}


[data-testid="stMetricLabel"] {

    color:
        #3E566B !important;

    font-size:
        0.77rem !important;

    font-weight:
        720 !important;

    text-transform:
        uppercase;

    letter-spacing:
        0.05em;

    opacity:
        1 !important;
}


[data-testid="stMetricLabel"] p,
[data-testid="stMetricLabel"] span {

    color:
        #3E566B !important;

    opacity:
        1 !important;
}


[data-testid="stMetricValue"] {

    color:
        #0D3155 !important;

    font-size:
        1.72rem !important;

    font-weight:
        720 !important;

    letter-spacing:
        -0.025em;
}


[data-testid="stMetricDelta"] {

    font-weight:
        600 !important;
}


/* ==========================================================
   WIDGET LABELS
   ========================================================== */

[data-testid="stWidgetLabel"] p {

    color:
        #21384D !important;

    font-weight:
        670 !important;

    font-size:
        0.92rem !important;
}


/* ==========================================================
   TEXT INPUTS
   ========================================================== */

[data-baseweb="input"] > div,
[data-baseweb="base-input"] {

    background:
        #FFFFFF !important;

    border-color:
        #C5D0DB !important;

    border-radius:
        8px !important;
}


[data-baseweb="input"] input {

    color:
        #172033 !important;

    font-size:
        0.93rem !important;
}


[data-baseweb="input"] input::placeholder {

    color:
        #596D7F !important;

    opacity:
        1 !important;
}


[data-baseweb="input"]
> div:focus-within {

    border-color:
        #315E87 !important;

    box-shadow:
        0 0 0 2px
        rgba(
            18,
            62,
            106,
            0.10
        ) !important;
}


/* ==========================================================
   TEXT AREA
   ========================================================== */

textarea {

    color:
        #172033 !important;

    background:
        #FFFFFF !important;
}


textarea::placeholder {

    color:
        #596D7F !important;

    opacity:
        1 !important;
}


/* ==========================================================
   SELECTBOX / DROPDOWN
   ========================================================== */

[data-baseweb="select"] > div {

    background:
        #FFFFFF !important;

    border-color:
        #C5D0DB !important;

    border-radius:
        8px !important;

    color:
        #172033 !important;
}


[data-baseweb="select"] span {

    color:
        #172033 !important;
}


[data-baseweb="select"]
> div:focus-within {

    border-color:
        #315E87 !important;
}


/* ==========================================================
   DROPDOWN MENU
   ========================================================== */

[data-baseweb="popover"] {

    color:
        #172033 !important;
}


[data-baseweb="menu"] {

    background:
        #FFFFFF !important;
}


[data-baseweb="menu"] li {

    color:
        #172033 !important;
}


[data-baseweb="menu"] li:hover {

    background:
        #E9EFF6 !important;
}


/* ==========================================================
   NUMBER INPUT
   ========================================================== */

[data-testid="stNumberInput"] input {

    color:
        #172033 !important;
}


/* ==========================================================
   FILE UPLOADER
   ========================================================== */

[data-testid="stFileUploaderDropzone"] {

    background:
        #FFFFFF;

    border:
        1px dashed
        #9FB0C0;

    border-radius:
        10px;
}


[data-testid="stFileUploaderDropzone"]:hover {

    background:
        #F3F7FA;

    border-color:
        #315E87;
}


[data-testid="stFileUploaderDropzone"] * {

    color:
        #31475B;
}


/* ==========================================================
   CHECKBOX / RADIO
   ========================================================== */

[data-testid="stCheckbox"] label,
[data-testid="stRadio"] label {

    color:
        #243A4F !important;
}


[data-testid="stCheckbox"] p,
[data-testid="stRadio"] p {

    color:
        #243A4F !important;
}


/* ==========================================================
   EXPANDERS
   ========================================================== */

[data-testid="stExpander"] {

    background:
        #FFFFFF;

    border:
        1px solid
        #D5DEE7;

    border-radius:
        10px;

    box-shadow:
        0 1px 4px
        rgba(
            19,
            41,
            63,
            0.035
        );
}


[data-testid="stExpander"] summary {

    color:
        #1F374D !important;

    font-weight:
        640 !important;
}


[data-testid="stExpander"] summary * {

    color:
        #1F374D !important;
}


/* ==========================================================
   DATAFRAMES
   ========================================================== */

[data-testid="stDataFrame"] {

    border:
        1px solid
        #D5DEE7;

    border-radius:
        10px;

    overflow:
        hidden;

    background:
        #FFFFFF;

    box-shadow:
        0 1px 4px
        rgba(
            19,
            41,
            63,
            0.035
        );
}


/* ==========================================================
   STATIC TABLES
   ========================================================== */

[data-testid="stTable"] {

    color:
        #172033;
}


[data-testid="stTable"] th {

    color:
        #243A4F !important;

    font-weight:
        700 !important;
}


[data-testid="stTable"] td {

    color:
        #263A4E !important;
}


/* ==========================================================
   CODE BLOCKS
   ========================================================== */

[data-testid="stCodeBlock"] {

    border:
        1px solid
        #D5DEE7;

    border-radius:
        8px;

    background:
        #F4F7FA !important;
}


code {

    color:
        #153F66 !important;

    font-weight:
        520;
}


/* ==========================================================
   ALERTS
   ========================================================== */

[data-testid="stAlert"] {

    border-radius:
        9px;

    border:
        1px solid
        #D4DDE6;

    color:
        #23394E;
}


[data-testid="stAlert"] p {

    color:
        #23394E !important;

    font-weight:
        520;
}


/* ==========================================================
   DIVIDERS
   ========================================================== */

hr {

    border:
        none !important;

    border-top:
        1px solid
        #D8E0E8 !important;

    margin:
        1.35rem
        0 !important;
}


/* ==========================================================
   TABS
   ========================================================== */

button[data-baseweb="tab"] {

    color:
        #40576B !important;

    font-weight:
        640 !important;
}


button[data-baseweb="tab"] * {

    color:
        #40576B !important;
}


button[data-baseweb="tab"][aria-selected="true"] {

    color:
        var(--ml-navy) !important;
}


button[data-baseweb="tab"][aria-selected="true"] * {

    color:
        var(--ml-navy) !important;
}


/* ==========================================================
   PROGRESS BAR
   ========================================================== */

[data-testid="stProgress"] > div > div > div {

    background-color:
        var(--ml-navy) !important;
}


/* ==========================================================
   SPINNER
   ========================================================== */

[data-testid="stSpinner"] {

    color:
        var(--ml-navy) !important;
}


/* ==========================================================
   TOOLTIP
   ========================================================== */

[data-baseweb="tooltip"] {

    color:
        #FFFFFF !important;

    background:
        #173A5D !important;
}


/* ==========================================================
   LINKS
   ========================================================== */

a {

    color:
        #174F7F;
}


a:hover {

    color:
        #0C3157;
}


/* ==========================================================
   SCROLLBAR
   ========================================================== */

::-webkit-scrollbar {

    width:
        9px;

    height:
        9px;
}


::-webkit-scrollbar-track {

    background:
        #EAEFF4;
}


::-webkit-scrollbar-thumb {

    background:
        #ABB8C5;

    border-radius:
        20px;

    border:
        2px solid
        #EAEFF4;
}


::-webkit-scrollbar-thumb:hover {

    background:
        #8798A9;
}


/* ==========================================================
   REMOVE STREAMLIT DECORATION
   ========================================================== */

footer {

    visibility:
        hidden;
}


[data-testid="stDecoration"] {

    display:
        none;
}

/* ==========================================================
   MULTISELECT
   ========================================================== */

/* Main multiselect container */
[data-testid="stMultiSelect"] [data-baseweb="select"] > div {

    background:
        #FFFFFF !important;

    border-color:
        #C5D0DB !important;

    border-radius:
        8px !important;

    color:
        #172033 !important;
}


/* ==========================================================
   MULTISELECT SELECTED TAG / CHIP
   ========================================================== */

[data-testid="stMultiSelect"]
[data-baseweb="tag"] {

    background:
        #123E6A !important;

    border:
        1px solid
        #123E6A !important;

    border-radius:
        6px !important;

    color:
        #FFFFFF !important;

    font-weight:
        600 !important;
}


/* Force all text inside selected chip to white */
[data-testid="stMultiSelect"]
[data-baseweb="tag"] * {

    color:
        #FFFFFF !important;

    fill:
        #FFFFFF !important;

    opacity:
        1 !important;
}


/* Selected tag text */
[data-testid="stMultiSelect"]
[data-baseweb="tag"] span {

    color:
        #FFFFFF !important;

    font-size:
        0.87rem !important;

    font-weight:
        600 !important;

    opacity:
        1 !important;
}


/* Remove / close icon inside chip */
[data-testid="stMultiSelect"]
[data-baseweb="tag"] svg {

    color:
        #FFFFFF !important;

    fill:
        #FFFFFF !important;

    opacity:
        0.90 !important;
}


/* Slightly lighter hover */
[data-testid="stMultiSelect"]
[data-baseweb="tag"]:hover {

    background:
        #0C3157 !important;

    border-color:
        #0C3157 !important;
}


/* ==========================================================
   MULTISELECT INPUT TEXT
   ========================================================== */

[data-testid="stMultiSelect"] input {

    color:
        #172033 !important;

    font-size:
        0.91rem !important;
}


/* Placeholder */
[data-testid="stMultiSelect"] input::placeholder {

    color:
        #596D7F !important;

    opacity:
        1 !important;
}


/* ==========================================================
   MULTISELECT ICONS
   ========================================================== */

[data-testid="stMultiSelect"] svg {

    color:
        #3E556A;

    fill:
        #3E556A;
}


/* But icons inside selected chips must stay white */
[data-testid="stMultiSelect"]
[data-baseweb="tag"] svg {

    color:
        #FFFFFF !important;

    fill:
        #FFFFFF !important;
}


/* ==========================================================
   MULTISELECT FOCUS
   ========================================================== */

[data-testid="stMultiSelect"]
[data-baseweb="select"] > div:focus-within {

    border-color:
        #315E87 !important;

    box-shadow:
        0 0 0 2px
        rgba(
            18,
            62,
            106,
            0.10
        ) !important;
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

    left, right = (
        st.columns(
            [
                2.4,
                1,
            ],
            gap="small",
        )
    )


    with left:

        st.caption(
            (
                f"🟢 {name}"
                if online
                else f"🔴 {name}"
            )
        )


    with right:

        st.caption(
            (
                "Online"
                if online
                else "Offline"
            )
        )
# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    # ========================================================
    # BRAND
    # ========================================================

    st.title(
        "◈ Model Lake"
    )

    st.caption(
        "AI model governance & lifecycle platform"
    )

    st.divider()


    # ========================================================
    # INFRASTRUCTURE STATUS
    # ========================================================

    st.markdown(
        "### Infrastructure"
    )


    # --------------------------------------------------------
    # CHECK SERVICES
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # COMPACT STATUS ROWS
    # --------------------------------------------------------

    render_service_status(
        "MLflow",
        mlflow_online,
    )

    render_service_status(
        "Allas",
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


    # --------------------------------------------------------
    # OVERALL HEALTH
    # --------------------------------------------------------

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
# AI RECOMMENDER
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