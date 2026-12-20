import asyncio
import json
import time
import numpy as np
import pandas as pd
import websockets
import yfinance as yf

class LiveMarketEngine:
    """Streams real-time ticks and computes rolling quantitative microstructure features."""

    def __init__(self, symbol: str = "btcusdt", yf_ticker: str = "BTC-USD"):
        self.symbol = symbol.lower()
        self.yf_ticker = yf_ticker
        self.prices: list[float] = []
        self.volumes: list[float] = []
        self.timestamps: list[float] = []
        self.buy_pressure: float = 0.5
        self.source_mode: str = "INITIALIZING"

    def seed_historical_context(self):
        """Bootstraps rolling windows with recent market closes so indicators work on tick 1."""
        df = yf.download(self.yf_ticker, period="5d", interval="15m", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        closes = df["Close"].dropna().tail(50).tolist()
        vols = df["Volume"].dropna().tail(50).tolist()
        now = time.time()
        self.prices = [float(p) for p in closes]
        self.volumes = [float(v) if v > 0 else 100.0 for v in vols]
        self.timestamps = [now - (len(closes) - i) * 60 for i in range(len(closes))]

    def get_features(self) -> dict:
        """Computes live technical & microstructure state vector."""
        arr = np.array(self.prices[-50:], dtype=float)
        vol_arr = np.array(self.volumes[-50:], dtype=float)

        current_price = float(arr[-1])
        prev_price = float(arr[-2]) if len(arr) > 1 else current_price
        pct_change = ((current_price - prev_price) / prev_price) * 100

        # Fast vs Slow EMA spread
        s = pd.Series(arr)
        ema_fast = float(s.ewm(span=8, adjust=False).mean().iloc[-1])
        ema_slow = float(s.ewm(span=21, adjust=False).mean().iloc[-1])
        ema_spread_bps = ((ema_fast - ema_slow) / ema_slow) * 10000

        # Rolling Z-Score (Bollinger deviation)
        mean_20 = float(np.mean(arr[-20:]))
        std_20 = float(np.std(arr[-20:])) or 1e-6
        z_score = (current_price - mean_20) / std_20

        # RSI (14-tick)
        deltas = np.diff(arr[-15:])
        gains = np.mean(deltas[deltas > 0]) if np.any(deltas > 0) else 0.0
        losses = -np.mean(deltas[deltas < 0]) if np.any(deltas < 0) else 1e-6
        rs = gains / losses
        rsi = 100.0 - (100.0 / (1.0 + rs))

        # Volume surge ratio
        vol_ratio = float(vol_arr[-1] / (np.mean(vol_arr[-20:]) or 1.0))

        return {
            "price": round(current_price, 2),
            "pct_change": round(pct_change, 4),
            "ema_spread_bps": round(ema_spread_bps, 2),
            "z_score": round(z_score, 3),
            "rsi": round(rsi, 2),
            "vol_ratio": round(vol_ratio, 2),
            "buy_pressure": round(self.buy_pressure, 3),
            "mode": self.source_mode
        }

    async def stream_ticks(self, queue: asyncio.Queue, max_ticks: int = 45):
        """Connects to live Binance trade WebSocket; falls back to GBM micro-tick stream if blocked."""
        ws_url = f"wss://stream.https://binance.com{self.symbol}@trade{self.symbol}@trade"
        ticks_emitted = 0

        try:
            async with websockets.connect(ws_url, open_timeout=5) as ws:
                self.source_mode = "LIVE BINANCE WEBSOCKET"
                last_emit = 0.0
                while ticks_emitted < max_ticks:
                    raw = await asyncio.wait_for(ws.recv(), timeout=5)
                    msg = json.loads(raw)
                    price = float(msg["p"])
                    qty = float(msg["q"])
                    is_buyer_maker = bool(msg["m"])

                    # Smooth orderflow buy pressure
                    tick_pressure = 0.0 if is_buyer_maker else 1.0
                    self.buy_pressure = 0.85 * self.buy_pressure + 0.15 * tick_pressure

                    now = time.time()
                    if now - last_emit >= 0.65:
                        self.prices.append(price)
                        self.volumes.append(qty * price)
                        self.timestamps.append(now)
                        last_emit = now
                        ticks_emitted += 1
                        await queue.put(self.get_features())

        except Exception:
            # Geometric Brownian Motion + Jump Diffusion fallback
            self.source_mode = "GBM JUMP-DIFFUSION STREAM"
            rng = np.random.default_rng()
            while ticks_emitted < max_ticks:
                await asyncio.sleep(0.55)
                last_p = self.prices[-1]
                shock = rng.normal(0.0001, 0.0022)
                if rng.random() < 0.12:
                    shock += rng.choice([-0.0055, 0.0055])  # Liquidity jump
                new_p = last_p * (1 + shock)
                new_v = float(self.volumes[-1] * rng.uniform(0.6, 2.4))
                self.buy_pressure = float(np.clip(0.5 + shock * 80, 0.05, 0.95))

                self.prices.append(new_p)
                self.volumes.append(new_v)
                self.timestamps.append(time.time())
                ticks_emitted += 1
                await queue.put(self.get_features())

        await queue.put(None)
