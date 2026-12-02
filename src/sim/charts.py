"""Interactive charts, independent of report storage and page layout."""

import numpy as np
import plotly.graph_objects as go

from sim.policies import POLICIES

# Color identifies a policy family; symbols distinguish methods within a family.
COLORS = [
    "#303831",
    "#526c80",
    "#697645",
    "#697645",
    "#526c80",
    "#0b6b62",
    "#0b6b62",
    "#0b6b62",
    "#304f70",
    "#304f70",
    "#ba5635",
]
SYMBOLS = [
    "x",
    "circle",
    "square",
    "diamond",
    "diamond",
    "circle",
    "square",
    "diamond",
    "triangle-up",
    "triangle-down",
    "star",
]
SHORT_NAMES = {
    "none": "No holding",
    "schedule": "Timetable",
    "headway": "Target gap",
    "daganzo": "Partial gap",
    "xuan": "Timetable + gap",
    "bartholdi": "Next-bus ETA",
    "daganzo-pilachowski": "Two-sided gaps",
    "berrebi": "Fleet spacing",
    "hybrid-1": "ETA + gaps",
    "hybrid-2": "Fleet + gaps",
    "rl": "Learned holds",
}


def chart(fig, title: str):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#f7f6f2",
        plot_bgcolor="#f7f6f2",
        font={
            "family": "Helvetica Neue, Arial, sans-serif",
            "size": 12,
            "color": "#303831",
        },
        margin={"l": 55, "r": 25, "t": 60, "b": 80},
        title={"text": title, "font": {"size": 18}},
        height=500,
        legend={"orientation": "h", "y": -0.24, "font": {"size": 11}},
    )
    fig.update_xaxes(gridcolor="#e1e3dd", zerolinecolor="#a4aaa2", automargin=True)
    fig.update_yaxes(gridcolor="#e1e3dd", zerolinecolor="#a4aaa2", automargin=True)
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False},
    )


def build_charts(report: dict, examples: dict, training: dict | None):
    c = report["calibration"]
    summary = report["summary"]
    labels = [SHORT_NAMES[r["policy"]] for r in summary]
    names = {**POLICIES, **report.get("policy_labels", {})}
    for i, row in enumerate(summary):
        if (
            row["policy"] == "rl"
            and (report.get("rl_training") or {}).get("selected_episode") == 0
        ):
            labels[i] = (
                "Untrained network"
                if report.get("learner") == "neural"
                else "Spacing prior"
            )
    tradeoff = go.Figure()
    for i, row in enumerate(summary):
        x, y = row["mean_hold_s_per_bus"], row["cv_h"]
        tradeoff.add_trace(
            go.Scatter(
                x=[x["mean"]],
                y=[y["mean"]],
                mode="markers",
                name=labels[i],
                marker={
                    "size": 11,
                    "color": COLORS[list(POLICIES).index(row["policy"])],
                    "symbol": SYMBOLS[list(POLICIES).index(row["policy"])],
                },
                error_x={"type": "data", "array": [x["ci95"] or 0]},
                error_y={"type": "data", "array": [y["ci95"] or 0]},
            )
        )
    tradeoff.add_hline(
        y=report["observed"]["cv_h"],
        line_dash="dot",
        line_color="#747c73",
        annotation_text="Observed CV",
    )
    tradeoff.update_xaxes(title="Mean total holding per bus (seconds)")
    tradeoff.update_yaxes(title="Headway CV", rangemode="tozero")
    hist = go.Figure()
    hist.add_trace(
        go.Histogram(
            x=[r["ratio"] for r in c["observed"]],
            name="Observed GTFS-RT",
            histnorm="probability",
            opacity=0.5,
            xbins={"start": 0, "end": 3, "size": 0.1},
        )
    )
    hist.data[0].marker.color = "#6d756c"
    for policy in ("none", "rl", "daganzo-pilachowski"):
        if policy in examples:
            r = examples[policy]
            ratios = (
                np.diff(r.departures[2:-1, r.iu_index]) / r.target[3:-1, r.iu_index]
            )
            hist.add_trace(
                go.Histogram(
                    x=ratios,
                    name=SHORT_NAMES[policy],
                    marker_color=COLORS[list(POLICIES).index(policy)],
                    histnorm="probability",
                    opacity=0.45,
                    xbins={"start": 0, "end": 3, "size": 0.1},
                )
            )
    hist.update_layout(barmode="overlay")
    hist.update_xaxes(title="Headway / scheduled headway")
    hist.update_yaxes(title="Fraction of intervals")
    hist.add_vline(x=0.25, line_dash="dot", annotation_text="bunched")
    trajectory = go.Figure()
    visible_count = len(examples["none"].departures)
    for i, (policy, r) in enumerate(examples.items()):
        for m in range(len(r.departures)):
            trajectory.add_trace(
                go.Scatter(
                    x=r.departures[m] / 3600,
                    y=list(range(len(c["stop_ids"]))),
                    mode="lines",
                    line={"width": 1.2, "color": "#416c66"},
                    name=f"Bus {m + 1}",
                    showlegend=False,
                    visible=i == 0,
                    hovertemplate="Local hour %{x:.2f}<br>Stop index %{y}<extra>"
                    + names[policy]
                    + "</extra>",
                )
            )
    buttons = []
    for i, policy in enumerate(examples):
        buttons.append(
            {
                "label": names[policy],
                "method": "update",
                "args": [
                    {
                        "visible": [
                            j // visible_count == i for j in range(len(trajectory.data))
                        ]
                    }
                ],
            }
        )
    trajectory.update_layout(updatemenus=[{"buttons": buttons, "x": 0, "y": 1.2}])
    trajectory.update_xaxes(title="Local service hour (America/Chicago)")
    trajectory.update_yaxes(
        title="Stops in travel order",
        tickvals=list(range(len(c["stop_ids"]))),
        ticktext=c["stop_ids"],
    )
    training_html = ""
    if training:
        if training.get("validation"):
            fig = go.Figure(
                go.Scatter(
                    x=[x["episode"] for x in training["validation"]],
                    y=[x["cost_index_s"] for x in training["validation"]],
                    mode="lines+markers",
                    line_color="#333333",
                )
            )
            fig.add_vline(
                x=training["selected_episode"],
                line_dash="dash",
                annotation_text="selected",
            )
            fig.update_yaxes(title="Waiting + onboard holding cost index (s)")
            title = "Validation cost"
        else:
            fig = go.Figure(
                go.Scatter(y=training["rewards"], mode="lines", line_color="#ba5635")
            )
            fig.update_yaxes(title="Episode reward")
            title = "Training history"
        fig.update_xaxes(title="Training episode")
        training_html = "<section>" + chart(fig, title) + "</section>"
    return {
        "tradeoff_chart": chart(tradeoff, "Regularity and holding"),
        "histogram_chart": chart(hist, "Headway distribution"),
        "trajectory_chart": chart(trajectory, ""),
        "training_chart": training_html,
    }
