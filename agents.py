import numpy as np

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

    def evaluate(self, f: dict) -> tuple[float, str]:
        raise NotImplementedError


class ApexDegenAgent(TradingAgent):
    """Aggressive momentum & breakout chaser."""

    def __init__(self):
        super().__init__("APEX_DEGEN", "Momentum Breakout", "bright_green")

    def evaluate(self, f: dict) -> tuple[float, str]:
        score = np.tanh((f["ema_spread_bps"] / 15.0) + (f["buy_pressure"] - 0.5) * 2.2)
        if score > 0.35:
            msg = f"EMA spread +{f['ema_spread_bps']}bps & buy flow {f['buy_pressure']:.0%}. Send it LONG!"
        elif score < -0.35:
            msg = f"Momentum snapped ({f['ema_spread_bps']}bps). Flipping SHORT before cascade!"
        else:
            msg = f"Choppy tape (RSI {f['rsi']}). Waiting for volatility expansion."
        self.last_conviction = float(np.round(score, 3))
        return self.last_conviction, msg


class DoomsdayBearAgent(TradingAgent):
    """Contrarian mean-reversion & tail-risk short seller."""

    def __init__(self):
        super().__init__("DOOMSDAY_BEAR", "Mean-Reversion Contrarian", "bright_red")

    def evaluate(self, f: dict) -> tuple[float, str]:
        # Fades extreme Z-scores and overbought RSI
        score = np.tanh((-f["z_score"] * 0.85) + ((50.0 - f["rsi"]) / 25.0))
        if score < -0.35:
            msg = f"Bubble alert! Z-Score {f['z_score']} & RSI {f['rsi']} screaming exhaustion. SHORTING."
        elif score > 0.35:
            msg = f"Capitulation wick (Z={f['z_score']}). Buying blood for snap-back bounce."
        else:
            msg = f"Fair value zone (Z={f['z_score']}). No extreme tail-risk edge."
        self.last_conviction = float(np.round(score, 3))
        return self.last_conviction, msg


class MacroWhaleAgent(TradingAgent):
    """Institutional orderflow & volume-anomaly tracker."""

    def __init__(self):
        super().__init__("MACRO_WHALE", "Orderflow & Liquidity", "bright_cyan")

    def evaluate(self, f: dict) -> tuple[float, str]:
        flow_imbalance = (f["buy_pressure"] - 0.5) * 2.0
        conviction = np.tanh(flow_imbalance * f["vol_ratio"] * 1.4)
        if f["vol_ratio"] > 1.3 and conviction > 0.25:
            msg = f"Whale accumulation spotted ({f['vol_ratio']}x vol, {f['buy_pressure']:.0%} bid skew). LONG."
        elif f["vol_ratio"] > 1.3 and conviction < -0.25:
            msg = f"Heavy institutional distribution ({f['vol_ratio']}x vol). Dumping into bids."
        else:
            msg = f"Retail noise only ({f['vol_ratio']}x avg vol). Holding dry powder."
        self.last_conviction = float(np.round(conviction, 3))
        return self.last_conviction, msg


class BayesianArbiter:
    """Meta-judge that evolves agent trust weights and computes Kelly-sized execution."""

    def __init__(self, agents: list[TradingAgent], initial_capital: float = 100000.0):
        self.agents = agents
        self.capital = initial_capital
        self.initial_capital = initial_capital
        self.position = 0.0  # Net exposure in [-1.0, 1.0]
        self.last_price: float | None = None
        self.history: list[dict] = []

    def step(self, tick_num: int, f: dict) -> dict:
        price = f["price"]

        # 1. Score previous tick predictions and evolve agent trust weights (Darwinian update)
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

        # 2. Gather fresh adversarial debate
        debates = []
        weighted_sum = 0.0
        total_weight = 0.0

        for ag in self.agents:
            conv, argument = ag.evaluate(f)
            debates.append((ag, conv, argument))
            weighted_sum += conv * ag.trust_weight
            total_weight += ag.trust_weight

        consensus = weighted_sum / (total_weight or 1.0)

        # 3. Fractional Kelly Criterion position sizing
        win_prob = 0.5 + (abs(consensus) * 0.18)
        kelly_fraction = max(0.0, (2 * win_prob - 1.0)) * 0.75
        target_pos = float(np.clip(np.sign(consensus) * kelly_fraction, -1.0, 1.0))

        # Transaction cost on rebalance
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
