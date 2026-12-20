import os
import json
import urllib.request
import numpy as np

def generate_llm_debate(agent_name: str, persona: str, conviction: float, features: dict, api_key: str | None = None) -> str | None:
    """Calls Groq (Llama-3) or Gemini Flash for unhinged real-time quant trash-talk if an API key is provided."""
    key = api_key or os.getenv("GROQ_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        return None

    direction = "BULLISH LONG" if conviction > 0.25 else ("BEARISH SHORT" if conviction < -0.25 else "NEUTRAL")
    prompt = (
        f"You are {agent_name}, {persona} in an adversarial crypto hedge fund war-room. "
        f"Live market data: Price=${features['price']}, EMA_Spread={features['ema_spread_bps']}bps, "
        f"Z-Score={features['z_score']}, RSI={features['rsi']}, Vol_Surge={features['vol_ratio']}x, "
        f"Bid_Pressure={features['buy_pressure']:.0%}. Your quant model says {direction} ({conviction:+.2f}). "
        f"Write ONE punchy, aggressive, funny 1-sentence argument (max 22 words) defending your trade and roasting rival bots."
    )

    try:
        # Support Groq API keys (start with gsk_)
        if key.startswith("gsk_"):
            req = urllib.request.Request(
                "https://api." + "https://groq.com",
                data=json.dumps({
                    "model": "llama-3.1-8b-instant",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 60,
                    "temperature": 0.9
                }).encode("utf-8"),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"].strip().strip('"')

        # Support Google Gemini API keys (start with AIza)
        elif key.startswith("AIza"):
            url = f"https://generativelanguage." + f"https://googleapis.com{key}"
            req = urllib.request.Request(
                url,
                data=json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8"),
                headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["candidates"][0]["content"]["parts"][0]["text"].strip().strip('"')
    except Exception:
        return None
    return None


class TradingAgent:
    """Base autonomous trading agent with dynamic Bayesian trust weighting."""

    def __init__(self, name: str, archetype: str, color: str):
        self.name = name
        self.archetype = archetype
        self.color = color
        self.trust_weight: float = 1.0
        self.last_conviction: float = 0.0
        self.correct_calls: int = 0
        self.total_calls: int = 0

    @property
    def accuracy(self) -> float:
        return (self.correct_calls / self.total_calls) * 100 if self.total_calls > 0 else 50.0

    def evaluate(self, f: dict, api_key: str | None = None) -> tuple[float, str]:
        raise NotImplementedError


class ApexDegenAgent(TradingAgent):
    """Aggressive momentum & breakout chaser."""

    def __init__(self):
        super().__init__("APEX_DEGEN", "Momentum Breakout", "bright_green")

    def evaluate(self, f: dict, api_key: str | None = None) -> tuple[float, str]:
        score = float(np.round(np.tanh((f["ema_spread_bps"] / 15.0) + (f["buy_pressure"] - 0.5) * 2.2), 3))
        self.last_conviction = score

        llm_msg = generate_llm_debate(self.name, "an unhinged 50x leverage momentum degen", score, f, api_key)
        if llm_msg:
            return score, llm_msg

        if score > 0.35:
            msg = f"EMA spread +{f['ema_spread_bps']}bps & buy flow {f['buy_pressure']:.0%}. Bears are getting liquidated—LONG!"
        elif score < -0.35:
            msg = f"Momentum snapped ({f['ema_spread_bps']}bps). Flipping SHORT before the floor falls out!"
        else:
            msg = f"Choppy tape (RSI {f['rsi']}). Waiting for volatility expansion."
        return score, msg


class DoomsdayBearAgent(TradingAgent):
    """Contrarian mean-reversion & tail-risk short seller."""

    def __init__(self):
        super().__init__("DOOMSDAY_BEAR", "Mean-Reversion Contrarian", "bright_red")

    def evaluate(self, f: dict, api_key: str | None = None) -> tuple[float, str]:
        score = float(np.round(np.tanh((-f["z_score"] * 0.85) + ((50.0 - f["rsi"]) / 25.0)), 3))
        self.last_conviction = score

        llm_msg = generate_llm_debate(self.name, "a paranoid 2008 crash doomsday short-seller", score, f, api_key)
        if llm_msg:
            return score, llm_msg

        if score < -0.35:
            msg = f"Pure bubble delusion! Z-Score {f['z_score']} & RSI {f['rsi']} screaming exhaustion. SHORTING."
        elif score > 0.35:
            msg = f"Capitulation wick (Z={f['z_score']}). Buying panic blood for a dead-cat bounce."
        else:
            msg = f"Fair value zone (Z={f['z_score']}). No extreme tail-risk edge yet."
        return score, msg


class MacroWhaleAgent(TradingAgent):
    """Institutional orderflow & volume-anomaly tracker."""

    def __init__(self):
        super().__init__("MACRO_WHALE", "Orderflow & Liquidity", "bright_cyan")

    def evaluate(self, f: dict, api_key: str | None = None) -> tuple[float, str]:
        flow_imbalance = (f["buy_pressure"] - 0.5) * 2.0
        score = float(np.round(np.tanh(flow_imbalance * f["vol_ratio"] * 1.4), 3))
        self.last_conviction = score

        llm_msg = generate_llm_debate(self.name, "a cold institutional dark-pool whale tracker", score, f, api_key)
        if llm_msg:
            return score, llm_msg

        if f["vol_ratio"] > 1.3 and score > 0.25:
            msg = f"Iceberg bid accumulation spotted ({f['vol_ratio']}x vol, {f['buy_pressure']:.0%} skew). Following smart money LONG."
        elif f["vol_ratio"] > 1.3 and score < -0.25:
            msg = f"Heavy institutional distribution ({f['vol_ratio']}x vol). Smart money is dumping into retail bids."
        else:
            msg = f"Retail noise only ({f['vol_ratio']}x avg vol). Holding dry powder."
        return score, msg


class BayesianArbiter:
    """Meta-judge that evolves agent trust weights and computes Kelly-sized execution."""

    def __init__(self, agents: list[TradingAgent], initial_capital: float = 100000.0):
        self.agents = agents
        self.capital = initial_capital
        self.initial_capital = initial_capital
        self.position = 0.0
        self.last_price: float | None = None
        self.history: list[dict] = []

    def step(self, tick_num: int, f: dict, api_key: str | None = None) -> dict:
        price = f["price"]

        if self.last_price is not None and price != self.last_price:
            actual_dir = 1.0 if price > self.last_price else -1.0
            step_ret = (price - self.last_price) / self.last_price
            self.capital *= (1.0 + self.position * step_ret)

            for ag in self.agents:
                if abs(ag.last_conviction) > 0.15:
                    ag.total_calls += 1
                    predicted_dir = 1.0 if ag.last_conviction > 0 else -1.0
                    if predicted_dir == actual_dir:
                        ag.correct_calls += 1
                        ag.trust_weight = min(2.5, ag.trust_weight * 1.06)
                    else:
                        ag.trust_weight = max(0.25, ag.trust_weight * 0.93)

        debates = []
        weighted_sum = 0.0
        total_weight = 0.0

        for ag in self.agents:
            conv, argument = ag.evaluate(f, api_key=api_key)
            debates.append((ag, conv, argument))
            weighted_sum += conv * ag.trust_weight
            total_weight += ag.trust_weight

        consensus = weighted_sum / (total_weight or 1.0)
        win_prob = 0.5 + (abs(consensus) * 0.18)
        kelly_fraction = max(0.0, (2 * win_prob - 1.0)) * 0.75
        target_pos = float(np.clip(np.sign(consensus) * kelly_fraction, -1.0, 1.0))

        turnover = abs(target_pos - self.position)
        self.capital *= (1.0 - turnover * 0.0004)
        self.position = target_pos
        self.last_price = price

        record = {
            "tick": tick_num,
            "price": price,
            "capital": round(self.capital, 2),
            "position": round(self.position, 3),
            "consensus": round(consensus, 3),
            "debates": debates,
            "weights": {ag.name: round(ag.trust_weight, 3) for ag in self.agents}
        }
        self.history.append(record)
        return record
