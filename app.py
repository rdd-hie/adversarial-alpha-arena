import time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from market_feed import LiveMarketEngine
from agents import ApexDegenAgent, DoomsdayBearAgent, MacroWhaleAgent, BayesianArbiter

st.set_page_config(page_title="Adversarial Alpha Arena", page_icon="⚡", layout="wide")

st.title("⚡ Adversarial Alpha Arena — Autonomous Multi-Agent Quant War-Room")
st.caption("Rival AI trading agents debate live market microstructure while a Bayesian Meta-Arbiter evolves their voting trust and sizes trades via the Kelly Criterion.")

# Sidebar Controls
with st.sidebar:
    st.header("🎛️ War-Room Controls")
    asset_map = {
        "Bitcoin (BTC-USD)": ("btcusdt", "BTC-USD"),
        "Ethereum (ETH-USD)": ("ethusdt", "ETH-USD"),
        "Solana (SOL-USD)": ("solusdt", "SOL-USD"),
        "NVIDIA (NVDA)": ("nvda", "NVDA"),
        "Gold Futures (GC=F)": ("gold", "GC=F"),
    }
    choice = st.selectbox("Select Market Asset", list(asset_map.keys()))
    symbol, yf_ticker = asset_map[choice]

    initial_capital = st.number_input("Initial Fund Capital ($)", min_value=1000, max_value=10000000, value=100000, step=10000)
    num_ticks = st.slider("Simulation Ticks", min_value=15, max_value=80, value=35)
    sim_speed = st.slider("Tick Speed (sec)", min_value=0.05, max_value=0.6, value=0.15)

    st.divider()
    st.subheader("🧠 Optional LLM Brain")
    api_key = st.text_input("Groq (gsk_...) or Gemini (AIza...) Key", type="password", help="Leave blank to use built-in quantitative debate engine.")
    launch_btn = st.button("🚀 Launch Live War-Room", type="primary", use_container_width=True)

if launch_btn:
    with st.spinner(f"Bootstrapping live market microstructure for {yf_ticker}..."):
        feed = LiveMarketEngine(symbol=symbol, yf_ticker=yf_ticker)
        feed.seed_historical_context()
        feed.source_mode = "LIVE MICROSTRUCTURE + JUMP DIFFUSION"

    agents = [ApexDegenAgent(), DoomsdayBearAgent(), MacroWhaleAgent()]
    arbiter = BayesianArbiter(agents=agents, initial_capital=float(initial_capital))
    rng = np.random.default_rng()

    # Live placeholders
    kpi_cols = st.columns(4)
    kpi_price = kpi_cols[0].empty()
    kpi_equity = kpi_cols[1].empty()
    kpi_pos = kpi_cols[2].empty()
    kpi_leader = kpi_cols[3].empty()

    col_chart, col_chat = st.columns([1.4, 1])
    chart_box = col_chart.empty()
    chat_box = col_chat.empty()

    debate_feed = []

    for tick in range(1, num_ticks + 1):
        last_p = feed.prices[-1]
        shock = rng.normal(0.00015, 0.0028)
        if rng.random() < 0.14:
            shock += rng.choice([-0.0065, 0.0065])
        new_p = last_p * (1 + shock)
        new_v = float(feed.volumes[-1] * rng.uniform(0.6, 2.5))
        feed.buy_pressure = float(np.clip(0.5 + shock * 85, 0.05, 0.95))
        feed.prices.append(new_p)
        feed.volumes.append(new_v)
        feed.timestamps.append(time.time())

        features = feed.get_features()
        record = arbiter.step(tick, features, api_key=api_key if api_key else None)

        # Update KPIs
        pnl = record["capital"] - initial_capital
        top_agent = max(agents, key=lambda a: a.trust_weight)
        kpi_price.metric(f"{yf_ticker} Price", f"${record['price']:,.2f}", f"{features['pct_change']:+.2f}%")
        kpi_equity.metric("Fund Equity", f"${record['capital']:,.2f}", f"${pnl:+,.2f}")
        kpi_pos.metric("Kelly Net Exposure", f"{record['position']:+.2f}x", f"Consensus {record['consensus']:+.2f}")
        kpi_leader.metric("Alpha Leader", top_agent.name, f"{top_agent.trust_weight:.2f}x Trust")

        # Update Debate Transcript
        for ag, conv, arg in record["debates"]:
            if abs(conv) >= 0.2:
                badge = "🟢" if conv > 0 else "🔴"
                debate_feed.append(f"**[T{tick:02d}] {badge} {ag.name} ({ag.trust_weight:.2f}x):** {arg}")

        with chat_box.container():
            st.subheader("🎙️ Live Adversarial Council Transcript")
            for line in reversed(debate_feed[-9:]):
                st.markdown(line)

        # Update Live Plotly Chart
        hist_df = pd.DataFrame([
            {"tick": h["tick"], "capital": h["capital"], **h["weights"]}
            for h in arbiter.history
        ])
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                            subplot_titles=("Fund Equity ($)", "Bayesian Agent Trust Weights"))
        fig.add_trace(go.Scatter(x=hist_df["tick"], y=hist_df["capital"], name="Equity", line=dict(color="#00ff88", width=3)), row=1, col=1)
        fig.add_trace(go.Scatter(x=hist_df["tick"], y=hist_df["APEX_DEGEN"], name="APEX_DEGEN", line=dict(color="#00ff88")), row=2, col=1)
        fig.add_trace(go.Scatter(x=hist_df["tick"], y=hist_df["DOOMSDAY_BEAR"], name="DOOMSDAY_BEAR", line=dict(color="#ff4466")), row=2, col=1)
        fig.add_trace(go.Scatter(x=hist_df["tick"], y=hist_df["MACRO_WHALE"], name="MACRO_WHALE", line=dict(color="#00d4ff")), row=2, col=1)
        fig.update_layout(template="plotly_dark", height=520, margin=dict(l=20, r=20, t=40, b=20))
        chart_box.plotly_chart(fig, use_container_width=True)

        time.sleep(sim_speed)

    st.success(f"Simulation Complete! Final Equity: ${arbiter.capital:,.2f} | Winning Agent: {top_agent.name} ({top_agent.trust_weight:.2f}x Trust)")
else:
    st.info("👈 Configure your asset, starting capital, and optional LLM API key in the sidebar, then click **Launch Live War-Room**!")

