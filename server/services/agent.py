"""Strands AI Agent Service with Persistent Sessions and Typed UI Output Definitions.

Wraps domain services (Monte Carlo, Backtesting, Sentiment Indicators, ETF News & History,
and Portfolio Tracking/Allocation) as Strands @tool functions and persists multi-turn
session memory via Strands FileSessionManager plus rich UI transcript storage.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from strands import Agent, tool
from strands.agent.conversation_manager import SlidingWindowConversationManager
from strands.models.openai import OpenAIModel
from strands.session import FileSessionManager
from strands.types.tools import ToolContext

from server.db.database import get_db
from server.schemas.agent_outputs import (
    BacktestResultOutput,
    BacktestSetupConfigOutput,
    EtfNewsProjectionOutput,
    InvestmentAllocationOutput,
    MonteCarloSimulationOutput,
    PortfolioOverviewOutput,
    SentimentIndicatorsOutput,
)
from server.services.backtest import BacktestSettings, run_backtest_service
from server.services.etfs import search_etfs_service
from server.services.monte_carlo import run_custom_monte_carlo_service
from server.services.portfolio import (
    calculate_investment_allocation_service,
    get_portfolio_summary_service,
)
from server.services.sentiment import (
    analyze_etf_news_and_projection_service,
    ensure_sentiment_env_loaded,
    get_sentiment_market_indicators_service,
)

logger = logging.getLogger(__name__)

_SERVER_DIR = Path(__file__).resolve().parent.parent
SESSION_STORAGE_DIR = str(_SERVER_DIR / "cache" / "agent_sessions")
DEFAULT_AGENT_MODEL = os.environ.get("OPENAI_AGENT_MODEL") or os.environ.get("OPENAI_MODEL", "gpt-5.4-mini")

_SESSION_LOCKS: Dict[str, threading.Lock] = {}
_GLOBAL_LOCK = threading.Lock()

SYSTEM_PROMPT = """You are Aura Quant AI, an institutional quantitative portfolio strategist and trading copilot powered by live market data, Monte Carlo engines, Black-Litterman optimization, ARIMA/GARCH econometric models, walk-forward backtesting, and Google News + OpenAI sentiment intelligence.

You have specialized quantitative tools that BOTH compute real analytics AND emit structured UI cards directly to the user's interface:
1. `simulate_monte_carlo_portfolio`: Run a Monte Carlo simulation given specific tickers and allocation weights (e.g., {"AAPL": 0.4, "SPY": 0.6}) with optional GARCH volatility and ARIMA return projections.
2. `get_news_sentiment_indicators`: Scan recent news headlines across market categories to return quantitative bullish/bearish sentiment indicators and suggested Black-Litterman views.
3. `run_strategy_backtest`: Execute a full walk-forward backtest over a historical date range with specified strategy (`black_litterman`, `mvo_max_sharpe`, `equal_weight`), initial_value, periodic budget, and optional GARCH/ARIMA/AI sentiment toggles.
4. `create_backtest_setup_ui`: Generate an interactive Backtest Configuration Blueprint UI card when the user asks to set up or prepare a backtest scenario rather than (or before) executing it immediately.
5. `analyze_etfs_news_and_history`: Inspect specific ETFs or stocks to retrieve their historical price trend metrics alongside related recent news articles and explain whether news sentiment + price history project a bullish or bearish return.
6. `get_current_portfolio_overview`: Retrieve the user's currently tracked portfolio valuation, holdings, P&L, Sharpe ratio, and weights.
7. `calculate_optimal_investment_plan`: Calculate an optimal capital deployment plan using Black-Litterman + MVO (with optional GARCH, ARIMA, and AI sentiment picks).
8. `search_market_tickers`: Look up ticker symbols by company or ETF name.

Guidelines:
- Always call the relevant tool(s) when the user asks for simulations, backtests, setups, ETF news projections, sentiment indicators, or portfolio numbers — never fabricate prices, returns, headlines, or backtest metrics.
- Distinguish between running a backtest (`run_strategy_backtest`) vs creating a UI setup blueprint (`create_backtest_setup_ui`):
  - If the user says "set up", "prepare", "configure", or "create a setup/UI for a backtest", call `create_backtest_setup_ui`.
  - If the user says "run", "test", "backtest", or "simulate this strategy over ...", call `run_strategy_backtest`.
- Keep your text response concise, insightful, and grounded in the tool output; the UI automatically renders interactive charts, tables, and article cards from every structured tool output.
"""


def _get_session_lock(session_id: str) -> threading.Lock:
    with _GLOBAL_LOCK:
        if session_id not in _SESSION_LOCKS:
            _SESSION_LOCKS[session_id] = threading.Lock()
        return _SESSION_LOCKS[session_id]


def sanitize_session_id(session_id: Optional[str]) -> str:
    """Ensure session_id is filesystem-safe and compatible with Strands FileSessionManager."""
    if not session_id or not session_id.strip():
        return f"sess_{uuid.uuid4().hex[:14]}"
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", session_id.strip())
    return cleaned[:64] if cleaned else f"sess_{uuid.uuid4().hex[:14]}"


def _transcript_path(session_id: str) -> Path:
    return Path(SESSION_STORAGE_DIR) / f"session_{session_id}" / "ui_transcript.json"


def _load_ui_transcript(session_id: str) -> Dict[str, Any]:
    path = _transcript_path(session_id)
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed reading ui_transcript.json for %s: %s", session_id, exc)
    now_iso = datetime.now(timezone.utc).isoformat()
    return {
        "session_id": session_id,
        "title": "New Strategy Session",
        "created_at": now_iso,
        "updated_at": now_iso,
        "messages": [],
    }


def _save_ui_transcript(session_id: str, data: Dict[str, Any]) -> None:
    path = _transcript_path(session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _record_tool_output(
    tool_context: ToolContext,
    tool_name: str,
    model_instance: Any,
    trace_summary: str,
) -> Dict[str, Any]:
    dumped = model_instance.model_dump()
    state = tool_context.invocation_state
    state.setdefault("structured_outputs", []).append(dumped)
    state.setdefault("tool_traces", []).append({
        "tool_name": tool_name,
        "status": "success",
        "summary": trace_summary,
        "output_type": dumped.get("output_type"),
    })
    return dumped


def _record_tool_error(tool_context: ToolContext, tool_name: str, err: Exception) -> str:
    msg = f"{tool_name} failed: {err}"
    state = tool_context.invocation_state
    state.setdefault("tool_traces", []).append({
        "tool_name": tool_name,
        "status": "error",
        "summary": str(err),
        "output_type": None,
    })
    return json.dumps({"error": msg})


@tool(context=True)
def simulate_monte_carlo_portfolio(
    allocations: Dict[str, float],
    tool_context: ToolContext,
    initial_value: float = 10000.0,
    horizon_days: int = 100,
    simulations: int = 400,
    alpha: float = 5.0,
    use_garch: bool = False,
    use_arima: bool = False,
    title: str = "Monte Carlo Portfolio Simulation",
) -> str:
    """
    Run a Monte Carlo forward simulation for a specific stock/ETF portfolio and allocations.

    Args:
        allocations: Mapping of ticker symbol to weight or percentage (e.g. {"SPY": 0.5, "QQQ": 0.3, "TLT": 0.2}).
        initial_value: Starting dollar valuation (default: 10000.0).
        horizon_days: Forward trading days to simulate (10 to 504, default: 100).
        simulations: Number of Monte Carlo simulation paths (50 to 1000, default: 400).
        alpha: Tail risk percentile for VaR/CVaR (e.g. 5.0 for 95% confidence).
        use_garch: Whether to use GARCH(1,1) conditional covariance instead of historical shrinkage.
        use_arima: Whether to use ARIMA(1,0,1) expected returns.
        title: Descriptive title for this simulation card.
    """
    try:
        res = run_custom_monte_carlo_service(
            allocations=allocations,
            initial_value=initial_value,
            horizon_days=max(10, min(504, int(horizon_days))),
            simulations=max(50, min(1000, int(simulations))),
            alpha=float(alpha),
            use_garch=bool(use_garch),
            use_arima=bool(use_arima),
        )
        model = MonteCarloSimulationOutput(title=title, **res)
        dumped = _record_tool_output(
            tool_context,
            "simulate_monte_carlo_portfolio",
            model,
            f"Simulated {len(model.tickers)} asset(s) over {model.horizon_days}d ({model.simulations} paths)",
        )
        return json.dumps({
            "tickers": dumped["tickers"],
            "allocations": dumped["allocations"],
            "portfolio_value": dumped["portfolio_value"],
            "expected_terminal_value": dumped["expected_terminal_value"],
            "median_terminal_value": dumped["median_terminal_value"],
            "expected_drift_pct": dumped["expected_drift_pct"],
            "var_dollar": dumped["var_dollar"],
            "cvar_dollar": dumped["cvar_dollar"],
            "prob_profit_pct": dumped["prob_profit_pct"],
        })
    except Exception as exc:
        return _record_tool_error(tool_context, "simulate_monte_carlo_portfolio", exc)


@tool(context=True)
def get_news_sentiment_indicators(
    tool_context: ToolContext,
    lookback_days: int = 7,
    top_n: int = 8,
    categories: Optional[List[str]] = None,
    min_sentiment: float = 0.15,
    min_articles: int = 2,
) -> str:
    """
    Analyze recent financial news sentiment to produce bullish/bearish market indicators and Black-Litterman views.

    Args:
        lookback_days: Number of past days of news to scan (1 to 30, default: 7).
        top_n: Maximum number of top tickers to highlight (default: 8).
        categories: Optional list of news categories (e.g. ["technology", "energy", "macroeconomics", "financials", "healthcare"]).
        min_sentiment: Minimum sentiment score threshold (-1.0 to 1.0, default: 0.15).
        min_articles: Minimum article mentions per ticker (default: 2).
    """
    try:
        res = get_sentiment_market_indicators_service(
            lookback_days=max(1, min(30, int(lookback_days))),
            top_n=max(2, min(15, int(top_n))),
            categories=categories,
            min_sentiment=float(min_sentiment),
            min_articles=max(1, int(min_articles)),
        )
        model = SentimentIndicatorsOutput(**res)
        dumped = _record_tool_output(
            tool_context,
            "get_news_sentiment_indicators",
            model,
            f"Scanned {model.headlines_processed} headlines; market bias: {model.market_bias}",
        )
        return json.dumps({
            "news_window": f"{dumped['start_date']} -> {dumped['end_date']}",
            "headlines_processed": dumped["headlines_processed"],
            "market_bias": dumped["market_bias"],
            "average_sentiment": dumped["average_sentiment"],
            "bullish_count": dumped["bullish_count"],
            "bearish_count": dumped["bearish_count"],
            "top_indicators": dumped["indicators"][:6],
        })
    except Exception as exc:
        return _record_tool_error(tool_context, "get_news_sentiment_indicators", exc)


@tool(context=True)
def run_strategy_backtest(
    tool_context: ToolContext,
    start_date: str = "2023-01-01",
    end_date: str = "2024-01-01",
    trading_period: str = "monthly",
    initial_value: float = 10000.0,
    budget: float = 500.0,
    strategy: str = "black_litterman",
    tickers: Optional[List[str]] = None,
    views: Optional[Dict[str, float]] = None,
    confidence: Optional[Dict[str, float]] = None,
    min_alloc: float = 0.05,
    max_alloc: float = 0.40,
    use_garch: bool = False,
    use_arima: bool = False,
    use_sentiment: bool = False,
    sentiment_top_n: int = 5,
    sentiment_categories: Optional[List[str]] = None,
) -> str:
    """
    Execute a walk-forward portfolio backtest over a specified trading period and parameters.

    Args:
        start_date: Backtest start date YYYY-MM-DD.
        end_date: Backtest end date YYYY-MM-DD.
        trading_period: Rebalance frequency: 'monthly' or 'daily'.
        initial_value: Starting portfolio value in USD (default: 10000.0).
        budget: Recurring contribution added per trading period (default: 500.0).
        strategy: 'black_litterman', 'mvo_max_sharpe', or 'equal_weight'.
        tickers: Portfolio ticker symbols (at least 2, e.g. ["SPY", "QQQ", "TLT", "GLD", "AAPL"]).
        views: Subjective annualized return views per ticker (used by black_litterman).
        confidence: Confidence levels 0-1 per ticker (used by black_litterman).
        min_alloc: Minimum allocation weight per asset (0.0 to 0.3).
        max_alloc: Maximum allocation weight per asset (0.2 to 1.0).
        use_garch: Enable GARCH(1,1) conditional volatility covariance.
        use_arima: Enable ARIMA(1,0,1) expected return forecasting.
        use_sentiment: Merge top-K bullish AI news sentiment stocks per rebalance period.
        sentiment_top_n: Top K sentiment stocks to merge when use_sentiment=True.
        sentiment_categories: Optional sentiment categories filter when use_sentiment=True.
    """
    try:
        clean_tickers = [t.strip().upper() for t in (tickers or ["SPY", "QQQ", "TLT", "GLD", "AAPL"]) if t.strip()]
        default_views = {t: 0.12 for t in clean_tickers}
        default_conf = {t: 0.75 for t in clean_tickers}
        if views:
            default_views.update({k.upper(): float(v) for k, v in views.items()})
        if confidence:
            default_conf.update({k.upper(): float(v) for k, v in confidence.items()})

        cfg = BacktestSettings(
            start_date=start_date,
            end_date=end_date,
            trading_period="daily" if trading_period.lower() == "daily" else "monthly",
            initial_value=float(initial_value),
            budget=float(budget),
            strategy=strategy if strategy in ("black_litterman", "mvo_max_sharpe", "equal_weight") else "black_litterman",
            tickers=clean_tickers,
            views=default_views,
            confidence=default_conf,
            min_alloc=float(min_alloc),
            max_alloc=float(max_alloc),
            use_garch=bool(use_garch),
            use_arima=bool(use_arima),
            use_sentiment=bool(use_sentiment),
            sentiment_top_n=max(1, min(15, int(sentiment_top_n))),
            sentiment_categories=sentiment_categories,
        )
        raw = run_backtest_service(cfg)
        # Keep curve payload responsive for UI/session storage if very long
        curve = raw.get("equity_curve", [])
        if len(curve) > 160:
            step = max(1, len(curve) // 160)
            sampled = curve[::step]
            if sampled[-1] != curve[-1]:
                sampled.append(curve[-1])
            raw["equity_curve"] = sampled

        model = BacktestResultOutput(**raw)
        dumped = _record_tool_output(
            tool_context,
            "run_strategy_backtest",
            model,
            f"{cfg.strategy} ({cfg.start_date} -> {cfg.end_date}) | Return {model.summary.total_return_pct:+.1f}%",
        )
        return json.dumps({
            "tickers_used": dumped["tickers_used"],
            "summary": dumped["summary"],
            "rebalance_count": len(dumped["rebalance_log"]),
        })
    except Exception as exc:
        return _record_tool_error(tool_context, "run_strategy_backtest", exc)


@tool(context=True)
def create_backtest_setup_ui(
    rationale: str,
    tool_context: ToolContext,
    start_date: str = "2023-01-01",
    end_date: str = "2024-01-01",
    trading_period: str = "monthly",
    initial_value: float = 10000.0,
    budget: float = 500.0,
    strategy: str = "black_litterman",
    tickers: Optional[List[str]] = None,
    views: Optional[Dict[str, float]] = None,
    confidence: Optional[Dict[str, float]] = None,
    min_alloc: float = 0.05,
    max_alloc: float = 0.40,
    use_garch: bool = False,
    use_arima: bool = False,
    use_sentiment: bool = False,
    sentiment_top_n: int = 5,
    sentiment_categories: Optional[List[str]] = None,
    title: str = "Interactive Backtest Configuration Blueprint",
) -> str:
    """
    Create an interactive Backtest Setup UI card so the user can review parameters, run it inline,
    or open the Backtesting Studio pre-filled with this configuration.

    Args:
        rationale: Brief explanation of why these backtest parameters fit the user's goal.
        start_date: Backtest start date YYYY-MM-DD.
        end_date: Backtest end date YYYY-MM-DD.
        trading_period: 'monthly' or 'daily'.
        initial_value: Starting capital in USD.
        budget: Recurring contribution per trading period.
        strategy: 'black_litterman', 'mvo_max_sharpe', or 'equal_weight'.
        tickers: List of ticker symbols for the backtest.
        views: Return views dictionary per ticker.
        confidence: Confidence dictionary per ticker.
        min_alloc: Minimum allocation constraint.
        max_alloc: Maximum allocation constraint.
        use_garch: Whether to enable GARCH(1,1) covariance.
        use_arima: Whether to enable ARIMA(1,0,1) expected returns.
        use_sentiment: Whether to enable per-rebalance AI sentiment news picks.
        sentiment_top_n: Top K sentiment stocks per rebalance.
        sentiment_categories: Optional news categories for AI sentiment.
        title: Card heading.
    """
    try:
        clean_tickers = [t.strip().upper() for t in (tickers or ["SPY", "QQQ", "TLT", "GLD", "AAPL"]) if t.strip()]
        v_map = {t: 0.12 for t in clean_tickers}
        c_map = {t: 0.75 for t in clean_tickers}
        if views:
            v_map.update({k.upper(): float(v) for k, v in views.items()})
        if confidence:
            c_map.update({k.upper(): float(v) for k, v in confidence.items()})

        model = BacktestSetupConfigOutput(
            title=title,
            rationale=rationale,
            start_date=start_date,
            end_date=end_date,
            trading_period="daily" if trading_period.lower() == "daily" else "monthly",
            initial_value=float(initial_value),
            budget=float(budget),
            strategy=strategy if strategy in ("black_litterman", "mvo_max_sharpe", "equal_weight") else "black_litterman",
            tickers=clean_tickers,
            views=v_map,
            confidence=c_map,
            min_alloc=float(min_alloc),
            max_alloc=float(max_alloc),
            use_garch=bool(use_garch),
            use_arima=bool(use_arima),
            use_sentiment=bool(use_sentiment),
            sentiment_top_n=max(1, min(15, int(sentiment_top_n))),
            sentiment_categories=sentiment_categories,
        )
        dumped = _record_tool_output(
            tool_context,
            "create_backtest_setup_ui",
            model,
            f"Prepared interactive backtest setup for {', '.join(clean_tickers)} ({model.strategy})",
        )
        return json.dumps({"status": "setup_ui_created", "config": dumped})
    except Exception as exc:
        return _record_tool_error(tool_context, "create_backtest_setup_ui", exc)


@tool(context=True)
def analyze_etfs_news_and_history(
    tickers: List[str],
    tool_context: ToolContext,
    lookback_days: int = 14,
    price_range: str = "6m",
    headline_limit: int = 8,
) -> str:
    """
    Analyze specific ETFs or stocks by combining their historical price performance/trend
    with related Google News articles scored for bullish or bearish forward projection.

    Args:
        tickers: List of ETF or stock ticker symbols (e.g. ["SPY", "QQQ", "TLT"] or ["XLK", "NVDA"]).
        lookback_days: Days of recent news to fetch (3 to 30, default: 14).
        price_range: Historical price lookback ('1m', '3m', '6m', '1y', '5y', default: '6m').
        headline_limit: Maximum headlines per query (default: 8).
    """
    try:
        res = analyze_etf_news_and_projection_service(
            tickers=tickers,
            lookback_days=int(lookback_days),
            price_range=price_range,
            limit=max(3, min(15, int(headline_limit))),
        )
        model = EtfNewsProjectionOutput(**res)
        dumped = _record_tool_output(
            tool_context,
            "analyze_etfs_news_and_history",
            model,
            f"Analyzed {', '.join(a.ticker for a in model.assets)} ({model.news_window})",
        )
        return json.dumps({
            "news_window": dumped["news_window"],
            "assets": [
                {
                    "ticker": a["ticker"],
                    "name": a["name"],
                    "current_price": a["current_price"],
                    "historical_return_pct": a["historical_return_pct"],
                    "trend_signal": a["trend_signal"],
                    "news_sentiment_score": a["news_sentiment_score"],
                    "projected_direction": a["projected_direction"],
                    "projected_return_pct": a["projected_return_pct"],
                    "article_count": len(a["related_articles"]),
                    "top_headlines": [
                        {
                            "headline": art["headline"],
                            "projection_impact": art["projection_impact"],
                            "sentiment_score": art["sentiment_score"],
                            "reason": art["reason"],
                        }
                        for art in a["related_articles"][:4]
                    ],
                }
                for a in dumped["assets"]
            ],
        })
    except Exception as exc:
        return _record_tool_error(tool_context, "analyze_etfs_news_and_history", exc)


@tool(context=True)
def get_current_portfolio_overview(tool_context: ToolContext) -> str:
    """Retrieve the user's current tracked portfolio valuation, holdings, P&L, Sharpe ratio, and allocations."""
    db_gen = get_db()
    db = next(db_gen)
    try:
        res = get_portfolio_summary_service(db)
        model = PortfolioOverviewOutput(
            portfolio_value=res["portfolio_value"],
            expected_annual_return=res["expected_annual_return"],
            total_volatility=res["total_volatility"],
            sharpe_ratio=res["sharpe_ratio"],
            holdings=res["holdings"],
            allocations=res["allocations"],
        )
        dumped = _record_tool_output(
            tool_context,
            "get_current_portfolio_overview",
            model,
            f"Portfolio value ${model.portfolio_value:,.2f} across {len(model.holdings)} holdings",
        )
        return json.dumps({
            "portfolio_value": dumped["portfolio_value"],
            "expected_annual_return": dumped["expected_annual_return"],
            "total_volatility": dumped["total_volatility"],
            "sharpe_ratio": dumped["sharpe_ratio"],
            "allocations": dumped["allocations"],
            "holdings": dumped["holdings"],
        })
    except Exception as exc:
        return _record_tool_error(tool_context, "get_current_portfolio_overview", exc)
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass


@tool(context=True)
def calculate_optimal_investment_plan(
    tool_context: ToolContext,
    budget: Optional[float] = None,
    tickers: Optional[List[str]] = None,
    use_garch: bool = False,
    use_arima: bool = False,
    use_sentiment: bool = False,
    sentiment_categories: Optional[List[str]] = None,
    min_alloc: float = 0.05,
) -> str:
    """
    Calculate an optimal investment allocation using Black-Litterman + MVO with optional GARCH,
    ARIMA, and AI sentiment ticker selection (dry-run without committing trades).

    Args:
        budget: Dollar amount to allocate (defaults to user's daily budget).
        tickers: Optional list of ticker symbols to allocate across.
        use_garch: Use GARCH(1,1) conditional volatility covariance.
        use_arima: Use ARIMA(1,0,1) expected returns.
        use_sentiment: Include bullish AI sentiment news picks.
        sentiment_categories: Optional categories filter for news sentiment.
        min_alloc: Minimum allocation per asset.
    """
    db_gen = get_db()
    db = next(db_gen)
    try:
        res = calculate_investment_allocation_service(
            db=db,
            budget=budget,
            use_garch=bool(use_garch),
            use_arima=bool(use_arima),
            use_sentiment=bool(use_sentiment),
            min_alloc=float(min_alloc),
            custom_tickers=tickers,
            sentiment_categories=sentiment_categories,
        )
        model = InvestmentAllocationOutput(
            budget=res["budget"],
            use_garch=res["use_garch"],
            use_arima=res["use_arima"],
            use_sentiment=res["use_sentiment"],
            expected_annual_return=res["expected_annual_return"],
            annual_volatility=res["annual_volatility"],
            sharpe_ratio=res["sharpe_ratio"],
            allocations=res["allocations"],
        )
        dumped = _record_tool_output(
            tool_context,
            "calculate_optimal_investment_plan",
            model,
            f"Allocated ${model.budget:,.2f} across {len(model.allocations)} assets (Sharpe {model.sharpe_ratio:.2f})",
        )
        return json.dumps(dumped)
    except Exception as exc:
        return _record_tool_error(tool_context, "calculate_optimal_investment_plan", exc)
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass


@tool
def search_market_tickers(query: str = "") -> str:
    """
    Search Yahoo Finance for stock or ETF ticker symbols matching a query string.

    Args:
        query: Search keyword or ticker symbol (e.g. 'semiconductor', 'ARKK', 'gold').
    """
    results = search_etfs_service(q=query, max_results=8)
    return json.dumps(results)


AGENT_TOOLS = [
    simulate_monte_carlo_portfolio,
    get_news_sentiment_indicators,
    run_strategy_backtest,
    create_backtest_setup_ui,
    analyze_etfs_news_and_history,
    get_current_portfolio_overview,
    calculate_optimal_investment_plan,
    search_market_tickers,
]


def _extract_result_text(result: Any) -> str:
    """Safely extract clean text from Strands AgentResult."""
    text = str(result).strip()
    if text:
        return text
    msg = getattr(result, "message", None)
    if isinstance(msg, dict):
        parts = [b.get("text", "") for b in msg.get("content", []) if isinstance(b, dict) and "text" in b]
        return "\n".join(parts).strip()
    return ""


def _derive_session_title(first_message: str) -> str:
    cleaned = " ".join(first_message.strip().split())
    if len(cleaned) <= 46:
        return cleaned
    return cleaned[:43] + "..."


def run_agent_chat_turn(
    message: str,
    session_id: Optional[str] = None,
    model_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute a single conversational turn with the Strands Agent, preserving full session
    conversation memory via FileSessionManager and returning structured UI outputs.
    """
    ensure_sentiment_env_loaded()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured in server/.env.")

    clean_session_id = sanitize_session_id(session_id)
    chosen_model = model_id or DEFAULT_AGENT_MODEL

    lock = _get_session_lock(clean_session_id)
    with lock:
        os.makedirs(SESSION_STORAGE_DIR, exist_ok=True)
        transcript = _load_ui_transcript(clean_session_id)

        user_msg = {
            "message_id": f"msg_{uuid.uuid4().hex[:12]}",
            "role": "user",
            "content": message.strip(),
            "tool_calls": [],
            "structured_outputs": [],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        session_manager = FileSessionManager(
            session_id=clean_session_id,
            storage_dir=SESSION_STORAGE_DIR,
        )

        openai_model = OpenAIModel(
            client_args={"api_key": api_key},
            model_id=chosen_model,
            stream=False,
        )

        agent = Agent(
            model=openai_model,
            tools=AGENT_TOOLS,
            system_prompt=SYSTEM_PROMPT,
            agent_id="quant_copilot",
            session_manager=session_manager,
            conversation_manager=SlidingWindowConversationManager(window_size=30),
            callback_handler=None,
        )

        invocation_state: Dict[str, Any] = {
            "structured_outputs": [],
            "tool_traces": [],
        }

        result = agent(message.strip(), invocation_state=invocation_state)
        assistant_text = _extract_result_text(result)

        assistant_msg = {
            "message_id": f"msg_{uuid.uuid4().hex[:12]}",
            "role": "assistant",
            "content": assistant_text or "Completed quantitative analysis.",
            "tool_calls": invocation_state.get("tool_traces", []),
            "structured_outputs": invocation_state.get("structured_outputs", []),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        if not transcript["messages"]:
            transcript["title"] = _derive_session_title(message)
        transcript["messages"].extend([user_msg, assistant_msg])
        transcript["updated_at"] = datetime.now(timezone.utc).isoformat()
        _save_ui_transcript(clean_session_id, transcript)

        return {
            "session_id": clean_session_id,
            "message": assistant_msg,
            "history_length": len(transcript["messages"]),
        }


def list_agent_sessions_service() -> List[Dict[str, Any]]:
    """List all persisted agent chat sessions sorted by most recently updated."""
    base = Path(SESSION_STORAGE_DIR)
    if not base.exists():
        return []

    sessions: List[Dict[str, Any]] = []
    for entry in base.iterdir():
        if not entry.is_dir() or not entry.name.startswith("session_"):
            continue
        session_id = entry.name[len("session_"):]
        transcript = _load_ui_transcript(session_id)
        sessions.append({
            "session_id": session_id,
            "title": transcript.get("title", session_id),
            "created_at": transcript.get("created_at", ""),
            "updated_at": transcript.get("updated_at", ""),
            "message_count": len(transcript.get("messages", [])),
        })

    return sorted(sessions, key=lambda s: s.get("updated_at", ""), reverse=True)


def get_agent_session_history_service(session_id: str) -> Dict[str, Any]:
    """Retrieve the full UI transcript and structured cards for a given session."""
    clean_id = sanitize_session_id(session_id)
    path = _transcript_path(clean_id)
    if not path.exists():
        raise LookupError(f"Agent session '{clean_id}' not found.")
    return _load_ui_transcript(clean_id)


def delete_agent_session_service(session_id: str) -> Dict[str, Any]:
    """Delete an agent session folder from storage."""
    clean_id = sanitize_session_id(session_id)
    session_dir = Path(SESSION_STORAGE_DIR) / f"session_{clean_id}"
    if not session_dir.exists():
        raise LookupError(f"Agent session '{clean_id}' not found.")
    shutil.rmtree(session_dir)
    return {"status": "deleted", "session_id": clean_id}
