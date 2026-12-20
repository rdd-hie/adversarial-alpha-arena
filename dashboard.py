import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def export_interactive_report(history: list[dict], output_path: str = "output/arena_report.html"):
    """Generates an interactive Plotly report of Equity, Net Exposure, and Agent Trust Evolution."""
    rows = []
    for h in history:
        row = {
            "tick": h["tick"],
            "price": h["price"],
            "capital": h["capital"],
            "position": h["position"],
            **h["weights"]
        }
        rows.append(row)

    df = pd.DataFrame(rows)

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=(
            "Adversarial Fund Equity Curve ($)",
            "Darwinian Agent Trust Weights (Bayesian Evolution)",
            "Kelly-Sized Net Market Exposure (-1 Short to +1 Long)"
        )
    )

    # Panel 1: Equity
    fig.add_trace(
        go.Scatter(x=df["tick"], y=df["capital"], name="Fund Equity ($)", line=dict(color="#00ff88", width=3)),
        row=1, col=1
    )

    # Panel 2: Agent Weights
    colors = {"APEX_DEGEN": "#00ff88", "DOOMSDAY_BEAR": "#ff4466", "MACRO_WHALE": "#00d4ff"}
    for agent_name, color in colors.items():
        if agent_name in df.columns:
            fig.add_trace(
                go.Scatter(x=df["tick"], y=df[agent_name], name=f"{agent_name} Trust", line=dict(color=color, width=2)),
                row=2, col=1
            )

    # Panel 3: Net Position
    fig.add_trace(
        go.Bar(x=df["tick"], y=df["position"], name="Net Exposure", marker_color="#ffaa00"),
        row=3, col=1
    )

    fig.update_layout(
        template="plotly_dark",
        height=850,
        title_text="Adversarial Alpha Arena — Live Multi-Agent Quantitative Simulation Report",
        hovermode="x unified"
    )
    fig.write_html(output_path)
