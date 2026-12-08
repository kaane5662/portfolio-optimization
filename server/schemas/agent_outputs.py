"""Structured Output Type Definitions for the Quantitative Portfolio AI Agent.

Defines strongly typed Pydantic v2 models for every rich UI response block the
Strands agent can produce via tool calls:
1. MonteCarloSimulationOutput  - forward cone & VaR/CVaR for specific tickers + allocations
2. SentimentIndicatorsOutput     - bullish/bearish market indicators from news sentiment
3. BacktestResultOutput          - executed walk-forward backtest performance & equity curve
4. BacktestSetupConfigOutput     - interactive UI blueprint to configure/launch a backtest
5. EtfNewsProjectionOutput       - ETF/stock history + related news predicting bullish/bearish outlook
6. PortfolioOverviewOutput       - current tracked portfolio valuation & holdings
7. InvestmentAllocationOutput    - Black-Litterman + MVO allocation breakdown for a budget
"""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field


class TrajectoryConePoint(BaseModel):
    day: int
    date: str
    p5: float
    p25: float
    median: float
    p75: float
    p95: float


class MonteCarloSimulationOutput(BaseModel):
    output_type: Literal["monte_carlo_simulation"] = "monte_carlo_simulation"
    title: str = "Monte Carlo Portfolio Simulation"
    tickers: List[str]
    allocations: Dict[str, float]
    portfolio_value: float
    horizon_days: int
    simulations: int
    expected_drift_pct: float
    expected_terminal_value: float
    median_terminal_value: float
    var_dollar: float
    var_pct: float
    cvar_dollar: float
    cvar_pct: float
    prob_profit_pct: float
    use_garch: bool = False
    use_arima: bool = False
    trajectory_cone: List[TrajectoryConePoint]


class SentimentIndicatorItem(BaseModel):
    ticker: str
    company_name: str
    signal: Literal["bullish", "bearish", "neutral"]
    sentiment: float
    bullish_ratio: float
    bearish_ratio: float
    avg_confidence: float
    avg_relevance: float
    news_volume: int
    suggested_view: float
    suggested_confidence: float


class SentimentIndicatorsOutput(BaseModel):
    output_type: Literal["sentiment_indicators"] = "sentiment_indicators"
    title: str = "News Sentiment Quantitative Indicators"
    start_date: str
    end_date: str
    headlines_processed: int
    tickers_discovered: int
    market_bias: Literal["bullish", "bearish", "mixed"]
    average_sentiment: float
    bullish_count: int
    bearish_count: int
    categories_used: List[str]
    indicators: List[SentimentIndicatorItem]
    suggested_views: Dict[str, float]
    suggested_confidence: Dict[str, float]


class BacktestSummaryMetrics(BaseModel):
    initial_value: float
    periodic_budget: float
    total_capital_invested: float
    final_portfolio_value: float
    total_profit: float
    total_return_pct: float
    cagr_pct: float
    annualized_volatility_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    win_rate_pct: float
    total_trading_days: int
    use_garch: bool = False
    use_arima: bool = False
    use_sentiment: bool = False
    benchmark_final_value: float
    benchmark_return_pct: float


class BacktestEquityPoint(BaseModel):
    date: str
    portfolio_value: float
    benchmark_value: float
    capital_invested: float
    drawdown_pct: float


class BacktestRebalanceEntry(BaseModel):
    date: str
    weights: Dict[str, float]
    portfolio_value: float
    capital_invested: float
    garch_applied: bool = False
    arima_applied: bool = False
    sentiment_applied: bool = False
    ai_tickers_merged: List[str] = Field(default_factory=list)


class BacktestResultOutput(BaseModel):
    output_type: Literal["backtest_result"] = "backtest_result"
    title: str = "Strategy Backtest Execution Result"
    settings: Dict[str, Any]
    tickers_used: List[str]
    summary: BacktestSummaryMetrics
    equity_curve: List[BacktestEquityPoint]
    rebalance_log: List[BacktestRebalanceEntry] = Field(default_factory=list)
    sentiment_report: Optional[Dict[str, Any]] = None


class BacktestSetupConfigOutput(BaseModel):
    output_type: Literal["backtest_setup_config"] = "backtest_setup_config"
    title: str = "Interactive Backtest Configuration Blueprint"
    rationale: str
    start_date: str = "2023-01-01"
    end_date: str = "2024-01-01"
    trading_period: Literal["daily", "monthly"] = "monthly"
    initial_value: float = 10000.0
    budget: float = 500.0
    strategy: Literal["black_litterman", "mvo_max_sharpe", "equal_weight"] = "black_litterman"
    tickers: List[str]
    views: Dict[str, float]
    confidence: Dict[str, float]
    min_alloc: float = 0.05
    max_alloc: float = 0.40
    use_garch: bool = False
    use_arima: bool = False
    use_sentiment: bool = False
    sentiment_top_n: int = 5
    sentiment_categories: Optional[List[str]] = None


class RelatedNewsArticleItem(BaseModel):
    headline: str
    source: str
    published_at: str
    url: str = ""
    sentiment_score: float
    projection_impact: Literal["bullish", "bearish", "neutral"]
    relevance: float
    confidence: float
    reason: str
    affected_tickers: List[str] = Field(default_factory=list)


class EtfHistoricalPoint(BaseModel):
    date: str
    price: float


class EtfNewsAssetProjection(BaseModel):
    ticker: str
    name: str
    current_price: float
    range_selected: str
    historical_return_pct: float
    annualized_volatility_pct: float
    sharpe_ratio: float
    sma_50: float
    sma_200: float
    trend_signal: Literal["bullish", "bearish", "neutral"]
    news_sentiment_score: float
    projected_direction: Literal["bullish", "bearish", "neutral"]
    projected_return_pct: float
    confidence: float
    analysis_summary: str
    related_articles: List[RelatedNewsArticleItem]
    historical_prices: List[EtfHistoricalPoint]


class EtfNewsProjectionOutput(BaseModel):
    output_type: Literal["etf_news_projection"] = "etf_news_projection"
    title: str = "ETF & Stock News Sentiment + Historical Return Projection"
    lookback_days: int
    price_range: str
    news_window: str
    assets: List[EtfNewsAssetProjection]


class PortfolioHoldingItem(BaseModel):
    ticker: str
    units: float
    avg_cost: float
    current_price: float
    market_value: float
    total_cost: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    allocated: float = 0.0


class PortfolioOverviewOutput(BaseModel):
    output_type: Literal["portfolio_overview"] = "portfolio_overview"
    title: str = "Current Tracked Portfolio Overview"
    portfolio_value: float
    expected_annual_return: float
    total_volatility: float
    sharpe_ratio: float
    holdings: List[PortfolioHoldingItem]
    allocations: Dict[str, float]


class AllocationBreakdownItem(BaseModel):
    ticker: str
    current_price: float
    allocated_weight: float
    allocated_dollar: float
    shares_to_buy: float
    projected_return: float
    conditional_volatility: Optional[float] = None
    ai_recommended: bool = False


class InvestmentAllocationOutput(BaseModel):
    output_type: Literal["investment_allocation"] = "investment_allocation"
    title: str = "Optimal Portfolio Allocation Plan"
    budget: float
    use_garch: bool
    use_arima: bool
    use_sentiment: bool
    expected_annual_return: float
    annual_volatility: float
    sharpe_ratio: float
    allocations: List[AllocationBreakdownItem]


AgentTypedOutput = Annotated[
    Union[
        MonteCarloSimulationOutput,
        SentimentIndicatorsOutput,
        BacktestResultOutput,
        BacktestSetupConfigOutput,
        EtfNewsProjectionOutput,
        PortfolioOverviewOutput,
        InvestmentAllocationOutput,
    ],
    Field(discriminator="output_type"),
]

AGENT_OUTPUT_MODELS = [
    MonteCarloSimulationOutput,
    SentimentIndicatorsOutput,
    BacktestResultOutput,
    BacktestSetupConfigOutput,
    EtfNewsProjectionOutput,
    PortfolioOverviewOutput,
    InvestmentAllocationOutput,
]


class ToolCallTraceItem(BaseModel):
    tool_name: str
    status: Literal["success", "error"] = "success"
    summary: str
    output_type: Optional[str] = None


class AgentChatMessage(BaseModel):
    message_id: str
    role: Literal["user", "assistant"]
    content: str
    tool_calls: List[ToolCallTraceItem] = Field(default_factory=list)
    structured_outputs: List[Dict[str, Any]] = Field(default_factory=list)
    created_at: str


class AgentChatRequest(BaseModel):
    session_id: Optional[str] = Field(None, description="Existing session UUID/ID; omitted starts a new session")
    message: str = Field(..., min_length=1, description="User prompt for the Strands portfolio agent")
    model_id: Optional[str] = Field(None, description="Optional OpenAI model override (e.g. gpt-5.4-mini)")


class AgentChatResponse(BaseModel):
    session_id: str
    message: AgentChatMessage
    history_length: int


class AgentSessionSummary(BaseModel):
    session_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


class AgentSessionHistoryResponse(BaseModel):
    session_id: str
    title: str
    created_at: str
    updated_at: str
    messages: List[AgentChatMessage]


def get_registered_output_schemas() -> Dict[str, Any]:
    """Return JSON schemas for all defined AI output types."""
    return {
        model.model_fields["output_type"].default: model.model_json_schema()
        for model in AGENT_OUTPUT_MODELS
    }
