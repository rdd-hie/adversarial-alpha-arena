# Adversarial Alpha Arena

An asynchronous, multi-agent quantitative trading engine where rival autonomous trading agents debate live market microstructure in real time while a **Bayesian Meta-Arbiter** dynamically evolves their voting weights and sizes positions using the **Kelly Criterion**.

## Architecture
- **`market_feed.py` (Async WebSocket + Jump-Diffusion Engine):** Streams live tick-level trades via `websockets` (with an automatic Geometric Brownian Motion + Jump-Diffusion fallback) and computes rolling EMA spreads, Bollinger Z-Scores, RSI, and orderflow bid skew.
- **`agents.py` (Game-Theoretic Multi-Agent Debate & Bayesian Evolution):**
  - `APEX_DEGEN`: Momentum breakout and orderflow acceleration agent.
  - `DOOMSDAY_BEAR`: Mean-reversion and tail-risk contrarian short agent.
  - `MACRO_WHALE`: Institutional volume anomaly and liquidity imbalance tracker.
  - `BayesianArbiter`: Tracks live prediction accuracy per agent, updates Darwinian trust weights after every price tick, and allocates capital via fractional Kelly sizing.
- **`arena.py` (Real-Time Terminal War-Room):** Renders a multi-panel live terminal UI using `Rich`.
- **`dashboard.py` (Interactive Analytics):** Exports a multi-panel `Plotly` HTML report (`output/arena_report.html`) tracking fund equity, agent trust evolution, and net market exposure.

## Quickstart
```bash
git clone https://github.com
cd adversarial-alpha-arena
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python arena.py
open output/arena_report.html
```
