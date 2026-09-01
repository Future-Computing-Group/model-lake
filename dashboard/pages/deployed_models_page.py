import html
import math

import streamlit as st
import streamlit.components.v1 as components

from deployment.runtime import (
    get_deployed_models_runtime,
)


# ============================================================
# SETTINGS
# ============================================================

REFRESH_INTERVAL = "5s"

LAKE_HEIGHT = 590


# ============================================================
# FORMAT HELPERS
# ============================================================

def short_model_name(
    deployment,
):
    """
    Produce a compact human-readable model name.
    """

    artifact_path = (
        deployment.get(
            "artifact_path"
        )
        or ""
    )

    if artifact_path:

        return (
            artifact_path
            .rstrip("/")
            .split("/")[-1]
        )

    return (
        deployment.get(
            "deployment_name"
        )
        or "Unknown Model"
    )


def short_name(
    value,
    max_length=32,
):
    """
    Shorten long Kubernetes/model identifiers.
    """

    value = str(
        value
        or ""
    )

    if len(
        value
    ) <= max_length:

        return value

    return (
        value[
            :max_length - 3
        ]
        + "..."
    )


def format_uptime(
    seconds,
):
    """
    Convert seconds into a short readable value.
    """

    try:

        seconds = int(
            float(
                seconds
            )
        )

    except Exception:

        return "N/A"

    if seconds < 60:

        return (
            f"{seconds}s"
        )

    minutes = (
        seconds
        // 60
    )

    if minutes < 60:

        return (
            f"{minutes}m "
            f"{seconds % 60}s"
        )

    hours = (
        minutes
        // 60
    )

    return (
        f"{hours}h "
        f"{minutes % 60}m"
    )


def format_memory(
    value,
):
    """
    Format container memory telemetry.
    """

    if value is None:

        return "N/A"

    try:

        return (
            f"{float(value):.1f} MB"
        )

    except Exception:

        return "N/A"


# ============================================================
# NODE POSITIONS
# ============================================================

def get_node_position(
    index,
    total,
):
    """
    Generate deterministic positions inside the lake.

    Positions intentionally leave generous space around
    the edges for labels and tooltips.
    """

    positions = [

        (18, 29),
        (48, 25),
        (78, 31),

        (29, 62),
        (62, 60),

        (17, 80),
        (48, 79),
        (80, 77),
    ]

    if index < len(
        positions
    ):

        return positions[
            index
        ]

    # --------------------------------------------------------
    # EXTRA MODELS
    # --------------------------------------------------------

    extra_index = (
        index
        - len(
            positions
        )
    )

    extra_total = max(
        total
        - len(
            positions
        ),
        1,
    )

    angle = (
        2
        * math.pi
        * extra_index
        / extra_total
    )

    x = (
        50
        + 31
        * math.cos(
            angle
        )
    )

    y = (
        54
        + 26
        * math.sin(
            angle
        )
    )

    return (
        x,
        y,
    )


# ============================================================
# STATUS CLASS
# ============================================================

def status_class(
    status,
):
    """
    Map runtime status to visual class.
    """

    status = (
        status
        or ""
    ).lower()

    if status == "running":

        return "running"

    if status in [
        "starting",
        "pending",
    ]:

        return "starting"

    if status in [
        "failed",
        "error",
        "missing",
        "unavailable",
    ]:

        return "offline"

    return "unknown"


# ============================================================
# TOOLTIP POSITION
# ============================================================

def tooltip_position_class(
    y,
):
    """
    Models in the upper part of the lake display their
    tooltip underneath the node.

    This prevents the tooltip from escaping the top of
    the visualization.
    """

    if y <= 40:

        return "tooltip-below"

    return "tooltip-above"


# ============================================================
# BUILD LAKE HTML
# ============================================================

def build_lake_html(
    models,
):
    """
    Build the visual Model Lake.
    """

    nodes = []

    for index, model in enumerate(
        models
    ):

        x, y = (
            get_node_position(

                index=index,

                total=len(
                    models
                ),
            )
        )

        model_name = (
            short_model_name(
                model
            )
        )

        status = (
            model.get(
                "runtime_status"
            )
            or "Unknown"
        )

        telemetry = (
            model.get(
                "telemetry"
            )
            or {}
        )

        pod_names = (
            model.get(
                "pod_names"
            )
            or []
        )

        pod_name = (
            pod_names[0]

            if pod_names

            else "N/A"
        )

        local_port = (
            model.get(
                "local_port"
            )
            or "N/A"
        )

        requests = (
            telemetry.get(
                "total_requests",
                "N/A"
            )
        )

        uptime = (
            format_uptime(
                telemetry.get(
                    "uptime_seconds"
                )
            )
        )

        memory = (
            format_memory(
                telemetry.get(
                    "container_memory_rss_mb"
                )
            )
        )

        css_status = (
            status_class(
                status
            )
        )

        tooltip_class = (
            tooltip_position_class(
                y
            )
        )

        safe_model_name = (
            html.escape(
                model_name
            )
        )

        safe_status = (
            html.escape(
                status
            )
        )

        safe_pod_name = (
            html.escape(
                short_name(
                    pod_name,
                    48,
                )
            )
        )

        safe_service = (
            html.escape(
                short_name(

                    model.get(
                        "service_name"
                    ),

                    48,
                )
            )
        )

        safe_namespace = (
            html.escape(

                model.get(
                    "namespace"
                )
                or "N/A"
            )
        )

        node = f"""
        <div
            class="
                model-node
                {css_status}
                {tooltip_class}
            "
            style="
                left: {x}%;
                top: {y}%;
            "
            tabindex="0"
        >

            <div class="model-orb">

                <div class="status-dot"></div>

                <div class="model-icon">
                    ◇
                </div>

            </div>


            <div class="node-label">

                {html.escape(
                    short_name(
                        model_name,
                        23,
                    )
                )}

            </div>


            <div class="node-status">
                {safe_status}
            </div>


            <div class="model-tooltip">

                <div class="tooltip-header">

                    <div class="tooltip-title">
                        {safe_model_name}
                    </div>

                    <div class="tooltip-state">

                        <span
                            class="tooltip-status-dot"
                        ></span>

                        {safe_status}

                    </div>

                </div>


                <div class="tooltip-divider"></div>


                <div class="tooltip-grid">

                    <span>Namespace</span>
                    <strong>
                        {safe_namespace}
                    </strong>

                    <span>Local Port</span>
                    <strong>
                        {local_port}
                    </strong>

                    <span>Requests</span>
                    <strong>
                        {requests}
                    </strong>

                    <span>Uptime</span>
                    <strong>
                        {uptime}
                    </strong>

                    <span>Memory</span>
                    <strong>
                        {memory}
                    </strong>

                    <span>Restarts</span>
                    <strong>
                        {model.get(
                            "restart_count",
                            0
                        )}
                    </strong>

                </div>


                <div class="tooltip-divider"></div>


                <div class="tooltip-resource">

                    <span>
                        Pod
                    </span>

                    <code>
                        {safe_pod_name}
                    </code>

                </div>


                <div class="tooltip-resource">

                    <span>
                        Service
                    </span>

                    <code>
                        {safe_service}
                    </code>

                </div>

            </div>

        </div>
        """

        nodes.append(
            node
        )

    nodes_html = (
        "\n".join(
            nodes
        )
    )

    # ========================================================
    # HTML
    # ========================================================

    return f"""
    <style>

        * {{
            box-sizing: border-box;
        }}


        html,
        body {{

            margin: 0;

            padding: 0;

            background: transparent;

            overflow: visible;

            font-family:
                -apple-system,
                BlinkMacSystemFont,
                "Segoe UI",
                Roboto,
                sans-serif;
        }}


        /* ===================================================
           OUTER VISUALIZATION
           =================================================== */

        .lake-wrapper {{

            position: relative;

            width: 100%;

            padding:
                45px
                16px
                35px
                16px;

            overflow: visible;
        }}


        /* ===================================================
           MODEL LAKE
           =================================================== */

        .lake {{

            position: relative;

            width: 100%;

            height: 470px;

            overflow: visible;

            border-radius: 28px;

            background:
                linear-gradient(
                    180deg,
                    #c9efff 0%,
                    #b9e7fb 45%,
                    #a9def6 100%
                );

            border:
                1px solid
                rgba(
                    86,
                    174,
                    215,
                    0.65
                );

            box-shadow:
                inset
                0 1px 0
                rgba(
                    255,
                    255,
                    255,
                    0.75
                );
        }}


        /* ===================================================
           VERY SUBTLE WATER LINES
           =================================================== */

        .lake::before {{

            content: "";

            position: absolute;

            top: 72px;

            left: 5%;

            right: 5%;

            height: 1px;

            background:
                rgba(
                    255,
                    255,
                    255,
                    0.38
                );

            box-shadow:

                0 105px 0
                rgba(
                    255,
                    255,
                    255,
                    0.20
                ),

                0 210px 0
                rgba(
                    255,
                    255,
                    255,
                    0.14
                );

            pointer-events: none;
        }}


        .lake::after {{

            content: "";

            position: absolute;

            inset: 10px;

            border:

                1px solid
                rgba(
                    255,
                    255,
                    255,
                    0.28
                );

            border-radius: 20px;

            pointer-events: none;
        }}


        /* ===================================================
           LAKE TITLE
           =================================================== */

        .lake-title {{

            position: absolute;

            top: 18px;

            left: 24px;

            z-index: 1;

            display: flex;

            align-items: center;

            gap: 8px;

            font-size: 12px;

            font-weight: 650;

            letter-spacing: 0.08em;

            text-transform: uppercase;

            color:
                #31799b;
        }}


        .lake-title-dot {{

            width: 8px;

            height: 8px;

            border-radius: 50%;

            background:
                #49a9d5;
        }}


        /* ===================================================
           MODEL NODE
           =================================================== */

        .model-node {{

            position: absolute;

            transform:
                translate(
                    -50%,
                    -50%
                );

            z-index: 5;

            text-align: center;

            outline: none;

            overflow: visible;

            cursor: default;
        }}


        .model-node:hover,
        .model-node:focus {{

            z-index: 999;
        }}


        /* ===================================================
           MODEL ORB
           =================================================== */

        .model-orb {{

            position: relative;

            width: 60px;

            height: 60px;

            margin:
                0
                auto;

            display: flex;

            align-items: center;

            justify-content: center;

            border-radius: 50%;

            background:
                rgba(
                    255,
                    255,
                    255,
                    0.96
                );

            border:
                1px solid
                rgba(
                    55,
                    133,
                    170,
                    0.28
                );

            box-shadow:
                0 7px 17px
                rgba(
                    33,
                    100,
                    130,
                    0.15
                );

            transition:
                transform
                0.18s ease,
                box-shadow
                0.18s ease;
        }}


        .model-icon {{

            font-size: 31px;

            line-height: 1;

            color:
                #477e99;
        }}


        /* ===================================================
           STATUS DOT
           =================================================== */

        .status-dot {{

            position: absolute;

            top: 2px;

            right: 3px;

            width: 11px;

            height: 11px;

            border-radius: 50%;

            border:
                2px solid
                white;
        }}


        .running
        .status-dot {{

            background:
                #2fa568;
        }}


        .starting
        .status-dot {{

            background:
                #e5a62d;
        }}


        .offline
        .status-dot {{

            background:
                #dc5555;
        }}


        .unknown
        .status-dot {{

            background:
                #87939c;
        }}


        /* ===================================================
           MODEL LABEL
           =================================================== */

        .node-label {{

            margin-top: 8px;

            min-width: 135px;

            max-width: 160px;

            font-size: 12px;

            font-weight: 650;

            color:
                #24566e;

            white-space: nowrap;

            overflow: hidden;

            text-overflow: ellipsis;
        }}


        .node-status {{

            margin-top: 2px;

            font-size: 11px;

            font-weight: 500;

            color:
                #56839a;
        }}


        /* ===================================================
           TOOLTIP
           =================================================== */

        .model-tooltip {{

            position: absolute;

            left: 50%;

            width: 310px;

            padding: 16px;

            text-align: left;

            background:
                #16232c;

            color:
                #f7fafc;

            border:
                1px solid
                rgba(
                    255,
                    255,
                    255,
                    0.08
                );

            border-radius: 12px;

            box-shadow:
                0 14px 36px
                rgba(
                    0,
                    0,
                    0,
                    0.30
                );

            opacity: 0;

            visibility: hidden;

            pointer-events: none;

            transition:
                opacity
                0.15s ease,
                transform
                0.15s ease;

            z-index: 10000;
        }}


        /* ===================================================
           TOOLTIP ABOVE NODE
           =================================================== */

        .tooltip-above
        .model-tooltip {{

            bottom: 92px;

            transform:
                translateX(-50%)
                translateY(5px);
        }}


        .tooltip-above
        .model-tooltip::after {{

            content: "";

            position: absolute;

            left: 50%;

            bottom: -7px;

            width: 14px;

            height: 14px;

            background:
                #16232c;

            transform:
                translateX(-50%)
                rotate(45deg);
        }}


        /* ===================================================
           TOOLTIP BELOW NODE
           =================================================== */

        .tooltip-below
        .model-tooltip {{

            top: 96px;

            transform:
                translateX(-50%)
                translateY(-5px);
        }}


        .tooltip-below
        .model-tooltip::before {{

            content: "";

            position: absolute;

            left: 50%;

            top: -7px;

            width: 14px;

            height: 14px;

            background:
                #16232c;

            transform:
                translateX(-50%)
                rotate(45deg);
        }}


        /* ===================================================
           SHOW TOOLTIP
           =================================================== */

        .model-node:hover
        .model-tooltip,

        .model-node:focus
        .model-tooltip {{

            opacity: 1;

            visibility: visible;

            transform:
                translateX(-50%)
                translateY(0);
        }}


        .model-node:hover
        .model-orb,

        .model-node:focus
        .model-orb {{

            transform:
                translateY(-3px)
                scale(1.06);

            box-shadow:
                0 10px 24px
                rgba(
                    33,
                    100,
                    130,
                    0.25
                );
        }}


        /* ===================================================
           TOOLTIP CONTENT
           =================================================== */

        .tooltip-header {{

            display: flex;

            align-items: flex-start;

            justify-content: space-between;

            gap: 12px;
        }}


        .tooltip-title {{

            flex: 1;

            min-width: 0;

            font-size: 13px;

            line-height: 1.35;

            font-weight: 650;

            overflow-wrap: anywhere;

            color:
                #ffffff;
        }}


        .tooltip-state {{

            flex-shrink: 0;

            display: flex;

            align-items: center;

            gap: 5px;

            padding:
                3px
                7px;

            border-radius: 10px;

            font-size: 10px;

            color:
                rgba(
                    255,
                    255,
                    255,
                    0.80
                );

            background:
                rgba(
                    255,
                    255,
                    255,
                    0.06
                );
        }}


        .tooltip-status-dot {{

            width: 7px;

            height: 7px;

            border-radius: 50%;

            background:
                #3fbd7d;
        }}


        .starting
        .tooltip-status-dot {{

            background:
                #e5aa39;
        }}


        .offline
        .tooltip-status-dot {{

            background:
                #df6565;
        }}


        .unknown
        .tooltip-status-dot {{

            background:
                #95a1aa;
        }}


        .tooltip-divider {{

            height: 1px;

            margin:
                12px
                0;

            background:
                rgba(
                    255,
                    255,
                    255,
                    0.08
                );
        }}


        .tooltip-grid {{

            display: grid;

            grid-template-columns:
                88px
                minmax(
                    0,
                    1fr
                );

            gap:
                7px
                12px;

            font-size: 11px;
        }}


        .tooltip-grid
        span {{

            color:
                rgba(
                    255,
                    255,
                    255,
                    0.52
                );
        }}


        .tooltip-grid
        strong {{

            min-width: 0;

            font-weight: 500;

            color:
                rgba(
                    255,
                    255,
                    255,
                    0.92
                );

            overflow-wrap: anywhere;
        }}


        .tooltip-resource {{

            margin-top: 9px;
        }}


        .tooltip-resource
        span {{

            display: block;

            margin-bottom: 4px;

            font-size: 10px;

            text-transform: uppercase;

            letter-spacing: 0.05em;

            color:
                rgba(
                    255,
                    255,
                    255,
                    0.42
                );
        }}


        .tooltip-resource
        code {{

            display: block;

            font-family:
                "SFMono-Regular",
                Consolas,
                monospace;

            font-size: 10px;

            line-height: 1.35;

            color:
                #d8eaf3;

            white-space: normal;

            overflow-wrap: anywhere;
        }}


        /* ===================================================
           RESPONSIVE
           =================================================== */

        @media (
            max-width: 700px
        ) {{

            .model-tooltip {{

                width: 250px;
            }}


            .node-label {{

                max-width: 120px;

                min-width: 100px;
            }}

        }}


        /* ===================================================
           REDUCED MOTION
           =================================================== */

        @media (
            prefers-reduced-motion:
            reduce
        ) {{

            .model-orb,
            .model-tooltip {{

                transition: none;
            }}

        }}

    </style>


    <div class="lake-wrapper">

        <div class="lake">

            <div class="lake-title">

                <span
                    class="lake-title-dot"
                ></span>

                Model Lake Runtime

            </div>


            {nodes_html}

        </div>

    </div>
    """


# ============================================================
# VISUALIZATION
# ============================================================

def render_lake(
    models,
):

    components.html(

        build_lake_html(
            models
        ),

        height=LAKE_HEIGHT,

        scrolling=False,
    )


# ============================================================
# MODEL DETAILS
# ============================================================

def render_model_details(
    model,
):

    telemetry = (
        model.get(
            "telemetry"
        )
        or {}
    )

    model_name = (
        short_model_name(
            model
        )
    )


    with st.expander(

        (
            f"{model_name}  ·  "
            f"{model.get('runtime_status', 'Unknown')}"
        ),

        expanded=False,
    ):

        # ====================================================
        # BASIC METRICS
        # ====================================================

        col1, col2, col3, col4 = (
            st.columns(4)
        )

        col1.metric(

            "Status",

            model.get(
                "runtime_status",
                "Unknown"
            ),
        )

        col2.metric(

            "Requests",

            telemetry.get(
                "total_requests",
                "N/A"
            ),
        )

        col3.metric(

            "Memory",

            format_memory(
                telemetry.get(
                    "container_memory_rss_mb"
                )
            ),
        )

        col4.metric(

            "Uptime",

            format_uptime(
                telemetry.get(
                    "uptime_seconds"
                )
            ),
        )


        st.divider()


        # ====================================================
        # KUBERNETES
        # ====================================================

        left, right = (
            st.columns(2)
        )


        with left:

            st.markdown(
                "**Deployment**"
            )

            st.code(

                model.get(
                    "deployment_name"
                )
                or "N/A",

                language=None,
            )


            st.markdown(
                "**Service**"
            )

            st.code(

                model.get(
                    "service_name"
                )
                or "N/A",

                language=None,
            )


            st.markdown(
                "**Namespace**"
            )

            st.code(

                model.get(
                    "namespace"
                )
                or "N/A",

                language=None,
            )


        with right:

            st.markdown(
                "**Current Pod(s)**"
            )

            pod_names = (
                model.get(
                    "pod_names"
                )
                or []
            )

            st.code(

                (
                    "\n".join(
                        pod_names
                    )

                    if pod_names

                    else "No current Pod"
                ),

                language=None,
            )


            st.markdown(
                "**Service Cluster IP**"
            )

            st.code(

                model.get(
                    "service_cluster_ip"
                )
                or "N/A",

                language=None,
            )


            st.markdown(
                "**Local Port**"
            )

            st.code(

                str(
                    model.get(
                        "local_port"
                    )
                    or "N/A"
                ),

                language=None,
            )


        # ====================================================
        # TELEMETRY
        # ====================================================

        st.markdown(
            "#### Runtime Telemetry"
        )

        telemetry_col1, telemetry_col2, telemetry_col3 = (
            st.columns(3)
        )


        inference_time = (
            telemetry.get(
                "last_inference_duration_seconds"
            )
        )

        cpu_percent = (
            telemetry.get(
                "container_cpu_percent"
            )
        )


        telemetry_col1.metric(

            "Inference Time",

            (
                f"{float(inference_time):.3f}s"

                if inference_time is not None

                else "N/A"
            ),
        )


        telemetry_col2.metric(

            "Container CPU",

            (
                f"{float(cpu_percent):.1f}%"

                if cpu_percent is not None

                else "N/A"
            ),
        )


        telemetry_col3.metric(

            "Errors",

            telemetry.get(
                "total_errors",
                "N/A"
            ),
        )


        # ====================================================
        # ENDPOINTS
        # ====================================================

        local_port = (
            model.get(
                "local_port"
            )
        )


        if local_port:

            health_url = (
                f"http://127.0.0.1:"
                f"{local_port}/health"
            )

            telemetry_url = (
                f"http://127.0.0.1:"
                f"{local_port}/telemetry"
            )

            endpoint_col1, endpoint_col2 = (
                st.columns(2)
            )


            with endpoint_col1:

                st.link_button(

                    "Open Health",

                    health_url,

                    use_container_width=True,
                )


            with endpoint_col2:

                st.link_button(

                    "Open Telemetry",

                    telemetry_url,

                    use_container_width=True,
                )


# ============================================================
# LIVE PAGE CONTENT
# ============================================================

@st.fragment(
    run_every=REFRESH_INTERVAL
)
def render_live_deployed_models():

    try:

        models = (
            get_deployed_models_runtime(
                limit=100
            )
        )

    except Exception as exc:

        st.error(
            "Could not load deployed models."
        )

        st.exception(
            exc
        )

        return


    if not models:

        st.info(
            "No deployed models are currently "
            "registered in the Model Lake."
        )

        return


    # ========================================================
    # GLOBAL METRICS
    # ========================================================

    running = sum(

        1

        for model in models

        if model.get(
            "runtime_status"
        )
        == "Running"
    )


    total_requests = 0

    total_memory = 0.0


    for model in models:

        telemetry = (
            model.get(
                "telemetry"
            )
            or {}
        )


        try:

            total_requests += int(

                telemetry.get(
                    "total_requests"
                )
                or 0
            )

        except Exception:

            pass


        try:

            total_memory += float(

                telemetry.get(
                    "container_memory_rss_mb"
                )
                or 0
            )

        except Exception:

            pass


    metric1, metric2, metric3, metric4 = (
        st.columns(4)
    )


    metric1.metric(
        "Deployed Models",
        len(
            models
        ),
    )


    metric2.metric(
        "Running",
        running,
    )


    metric3.metric(
        "Total Requests",
        total_requests,
    )


    metric4.metric(
        "Container Memory",
        f"{total_memory:.1f} MB",
    )


    # ========================================================
    # RUNTIME TOPOLOGY
    # ========================================================

    st.markdown(
        "### Runtime Topology"
    )


    st.caption(
        "Hover over a model to inspect its live "
        "deployment and runtime information."
    )


    render_lake(
        models
    )


    # ========================================================
    # DETAILS
    # ========================================================

    st.divider()


    st.subheader(
        "Deployed Model Details"
    )


    st.caption(
        "Runtime state is refreshed automatically "
        "every five seconds."
    )


    for model in models:

        render_model_details(
            model
        )


# ============================================================
# PAGE
# ============================================================

def render_deployed_models_page():

    st.title(
        "Deployed Models"
    )


    st.caption(
        "Live view of models currently deployed "
        "through the Model Lake."
    )


    st.info(
        "The visualization combines persistent deployment "
        "metadata with live Kubernetes state and model "
        "telemetry."
    )


    st.divider()


    render_live_deployed_models()