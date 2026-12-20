import os
import asyncio
from rich.live import Live
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.console import Console

from market_feed import LiveMarketEngine
from agents import ApexDegenAgent, DoomsdayBearAgent, MacroWhaleAgent, BayesianArbiter
from dashboard import export_interactive_report

console = Console()

def build_dashboard(f: dict, record: dict, agents: list, debate_log: list[Text]) -> Layout:
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="body"),
        Layout(name="footer", size=11)
    )
    layout["body"].split_row(
        Layout(name="market", ratio=1),
        Layout(name="agents", ratio=2)
    )

    # Header
    pnl = record["capital"] - 100000.0
    pnl_color = "bold green" if pnl >= 0 else "bold red"
    header_text = Text.assemble(
        (" ADVERSARIAL ALPHA ARENA ", "bold black on bright_cyan"),
        (f"  FEED: {f['mode']}  |  ", "dim"),
        (f"BTC/USD: ${f['price']:,.2f}  |  ", "bold white"),
        ("FUND EQUITY: ", "bold"),
        (f"${record['capital']:,.2f} ({pnl:+.2f})", pnl_color)
    )
    layout["header"].update(Panel(header_text, border_style="bright_cyan"))

    # Left Panel: Market Microstructure
    m_table = Table(show_header=False, expand=True, box=None)
    m_table.add_row("Tick #", f"[bold]{record['tick']}[/bold]")
    m_table.add_row("EMA Spread", f"{f['ema_spread_bps']:+.2f} bps")
    m_table.add_row("Bollinger Z-Score", f"{f['z_score']:+.3f}")
    m_table.add_row("RSI (14-tick)", f"{f['rsi']:.1f}")
    m_table.add_row("Volume Surge", f"{f['vol_ratio']:.2f}x")
    m_table.add_row("Orderflow Bid Skew", f"{f['buy_pressure']:.1%}")
    m_table.add_row("Arbiter Consensus", f"[bold yellow]{record['consensus']:+.3f}[/bold yellow]")
    m_table.add_row("Kelly Net Position", f"[bold cyan]{record['position']:+.3f}[/bold cyan]")
    layout["market"].update(Panel(m_table, title="[bold]Live Microstructure[/bold]", border_style="blue"))

    # Right Panel: Agent Darwinian Leaderboard
    a_table = Table(expand=True)
    a_table.add_column("Agent", style="bold")
    a_table.add_column("Archetype")
    a_table.add_column("Conviction", justify="right")
    a_table.add_column("Win Acc", justify="right")
    a_table.add_column("Bayesian Trust", justify="right")

    for ag, conv, _ in record["debates"]:
        c_str = f"[green]{conv:+.2f}[/green]" if conv > 0 else f"[red]{conv:+.2f}[/red]"
        a_table.add_row(
            f"[{ag.color}]{ag.name}[/{ag.color}]",
            ag.archetype,
            c_str,
            f"{ag.accuracy:.1f}%",
            f"[bold yellow]{ag.trust_weight:.3f}x[/bold yellow]"
        )
    layout["agents"].update(Panel(a_table, title="[bold]Darwinian Agent Weights[/bold]", border_style="magenta"))

    # Footer: Live Adversarial Debate Transcript
    log_render = Text("\n").join(debate_log[-7:])
    layout["footer"].update(Panel(log_render, title="[bold]Live Adversarial Council Transcript[/bold]", border_style="green"))

    return layout

async def main():
    os.makedirs("output", exist_ok=True)
    console.print("[bold cyan]Bootstrapping historical market microstructure...[/bold cyan]")

    feed = LiveMarketEngine(symbol="btcusdt", yf_ticker="BTC-USD")
    feed.seed_historical_context()

    agents = [ApexDegenAgent(), DoomsdayBearAgent(), MacroWhaleAgent()]
    arbiter = BayesianArbiter(agents=agents, initial_capital=100000.0)

    queue: asyncio.Queue = asyncio.Queue()
    stream_task = asyncio.create_task(feed.stream_ticks(queue, max_ticks=10000))

    debate_log: list[Text] = []
    tick_num = 0

    with Live(console=console, refresh_per_second=4, screen=True) as live:
        while True:
            features = await queue.get()
            if features is None:
                break

            tick_num += 1
            record = arbiter.step(tick_num, features)

            for ag, conv, arg in record["debates"]:
                if abs(conv) >= 0.25:
                    line = Text.assemble(
                        (f"[T{tick_num:02d}] ", "dim"),
                        (f"{ag.name}: ", f"bold {ag.color}"),
                        (arg, "white")
                    )
                    debate_log.append(line)

            live.update(build_dashboard(feed.get_features(), record, agents, debate_log))

    await stream_task
    export_interactive_report(arbiter.history, "output/arena_report.html")
    console.print("\n[bold green]Simulation Complete![/bold green]")
    console.print(f"Final Fund Equity: [bold]${arbiter.capital:,.2f}[/bold]")
    console.print("Interactive Plotly report saved to [bold cyan]output/arena_report.html[/bold cyan]\n")

if __name__ == "__main__":
    asyncio.run(main())
