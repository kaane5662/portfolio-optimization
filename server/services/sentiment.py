"""Sentiment, News Indicators, and ETF News Projection Services.

Bridges server/sentiment.py with FastAPI routers and Strands AI agent tools.
Includes news sentiment market indicator aggregation, Black-Litterman view mapping,
resilient price fetching, and ticker/ETF-specific news + history projections.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
import numpy as np
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from server.get_prices import get_ticker_prices
from server.sentiment import (
    MODEL as SENTIMENT_MODEL,
    SEARCH_QUERIES,
    deduplicate_articles,
    get_ticker_sentiment,
    search_news,
)

logger = logging.getLogger(__name__)

# Cache AI sentiment results for 15 minutes to avoid redundant RSS/OpenAI calls
_SENTIMENT_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
SENTIMENT_CACHE_TTL = 900.0

ETF_TOPIC_HINTS: Dict[str, str] = {
    "SPY": "S&P 500 stock market US equities",
    "QQQ": "Nasdaq 100 big tech semiconductor AI stocks",
    "VTI": "US stock market equities economy",
    "VOO": "S&P 500 US stocks earnings",
    "IVV": "S&P 500 corporate earnings",
    "IWM": "Russell 2000 small cap stocks interest rates",
    "TLT": "US Treasury bond yields Federal Reserve",
    "GLD": "gold prices inflation Federal Reserve safe haven",
    "BND": "US bond market yields Federal Reserve",
    "VNQ": "commercial real estate REITs mortgage rates",
    "EEM": "emerging markets global trade dollar",
    "XLF": "US banking financials interest rates bank earnings",
    "XLK": "technology semiconductor artificial intelligence cloud",
    "XLE": "crude oil energy OPEC natural gas stocks",
    "XLV": "healthcare pharmaceuticals FDA clinical trials",
    "XLI": "industrials manufacturing aerospace infrastructure",
}


def ensure_sentiment_env_loaded() -> None:
    """Ensure server/.env is loaded so OPENAI_API_KEY is available regardless of CWD."""
    if os.getenv("OPENAI_API_KEY"):
        return
    server_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env_path = os.path.join(server_dir, ".env")
    if os.path.exists(env_path):
        load_dotenv(env_path)
    else:
        load_dotenv()


def run_async_safely(coro):
    """Run an async coroutine from synchronous FastAPI worker threads or nested loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


def sentiment_to_bl_view(sentiment_score: float) -> float:
    """Map sentiment [-1, 1] into a bounded annualized Black-Litterman return view."""
    return round(max(-0.05, min(0.35, 0.08 + float(sentiment_score) * 0.22)), 4)


def sentiment_to_bl_confidence(avg_confidence: float) -> float:
    """Clamp sentiment confidence [0, 1] into a stable Idzorek confidence range."""
    return round(max(0.20, min(0.95, float(avg_confidence))), 4)


def select_tickers_via_sentiment(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    lookback_days: int = 7,
    top_n: int = 7,
    limit: int = 5,
    min_sentiment: float = 0.2,
    min_articles: int = 3,
    categories: Optional[List[str]] = None,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """
    Pure functional wrapper invoking get_ticker_sentiment from server/sentiment.py.
    Normalizes dates, validates categories, caches results, and derives BL views/confidence.
    """
    ensure_sentiment_env_loaded()

    if end_date is None:
        end_dt = datetime.now(timezone.utc).date()
        end_date_str = end_dt.isoformat()
    else:
        end_date_str = end_date.strip()
        end_dt = datetime.fromisoformat(end_date_str).date()

    if start_date is None:
        start_dt = end_dt - timedelta(days=max(1, lookback_days))
        start_date_str = start_dt.isoformat()
    else:
        start_date_str = start_date.strip()

    clean_categories: Optional[List[str]] = None
    if categories:
        invalid = [c for c in categories if c not in SEARCH_QUERIES]
        if invalid:
            raise ValueError(
                f"Unknown sentiment categories: {invalid}. Valid options: {list(SEARCH_QUERIES.keys())}"
            )
        clean_categories = sorted(list(dict.fromkeys(categories)))

    cache_key = (
        f"{start_date_str}|{end_date_str}|{top_n}|{limit}|"
        f"{min_sentiment}|{min_articles}|{','.join(clean_categories or ['ALL'])}"
    )
    now_ts = datetime.now(timezone.utc).timestamp()

    if not force_refresh and cache_key in _SENTIMENT_CACHE:
        cached_ts, cached_res = _SENTIMENT_CACHE[cache_key]
        if now_ts - cached_ts < SENTIMENT_CACHE_TTL:
            return {**cached_res, "cached": True}

    raw = run_async_safely(
        get_ticker_sentiment(
            start_date=start_date_str,
            end_date=end_date_str,
            top_n=top_n,
            limit=limit,
            min_sentiment=min_sentiment,
            min_articles=min_articles,
            categories=clean_categories,
        )
    )

    selected_assets = raw.get("selected_assets", [])
    all_assets = raw.get("all_assets", [])
    fallback_used = False

    if len(selected_assets) < 2 and all_assets:
        bullish_ranked = [a for a in all_assets if a.get("sentiment", 0.0) > 0]
        if bullish_ranked:
            selected_assets = bullish_ranked[:top_n]
            fallback_used = True

    enriched_selected = []
    suggested_views: Dict[str, float] = {}
    suggested_confidence: Dict[str, float] = {}

    for item in selected_assets:
        ticker = item["ticker"].strip().upper()
        view_val = sentiment_to_bl_view(item.get("sentiment", 0.2))
        conf_val = sentiment_to_bl_confidence(item.get("avg_confidence", 0.75))
        suggested_views[ticker] = view_val
        suggested_confidence[ticker] = conf_val
        enriched_selected.append({
            **item,
            "ticker": ticker,
            "suggested_view": view_val,
            "suggested_confidence": conf_val,
        })

    result = {
        "start_date": raw.get("start_date", start_date_str),
        "end_date": raw.get("end_date", end_date_str),
        "headlines_processed": raw.get("headlines_processed", 0),
        "tickers_discovered": raw.get("tickers_discovered", 0),
        "selected_tickers": [a["ticker"] for a in enriched_selected],
        "selected_assets": enriched_selected,
        "all_assets": all_assets[:25],
        "suggested_views": suggested_views,
        "suggested_confidence": suggested_confidence,
        "categories_used": clean_categories or list(SEARCH_QUERIES.keys()),
        "available_categories": list(SEARCH_QUERIES.keys()),
        "fallback_relaxed_thresholds": fallback_used,
        "cached": False,
    }

    _SENTIMENT_CACHE[cache_key] = (now_ts, result)
    return result


def get_sentiment_market_indicators_service(
    lookback_days: int = 7,
    top_n: int = 8,
    limit: int = 5,
    min_sentiment: float = 0.15,
    min_articles: int = 2,
    categories: Optional[List[str]] = None,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """
    Aggregates potential bullish and bearish quantitative indicators derived from recent news sentiment.
    Leverages select_tickers_via_sentiment and scores broad market bias + signal strength.
    """
    res = select_tickers_via_sentiment(
        lookback_days=lookback_days,
        top_n=top_n,
        limit=limit,
        min_sentiment=min_sentiment,
        min_articles=min_articles,
        categories=categories,
        force_refresh=force_refresh,
    )

    all_assets = res.get("all_assets", [])
    bullish_count = sum(1 for a in all_assets if a.get("sentiment", 0.0) > 0.15)
    bearish_count = sum(1 for a in all_assets if a.get("sentiment", 0.0) < -0.15)
    avg_sent = (
        float(np.mean([a.get("sentiment", 0.0) for a in all_assets]))
        if all_assets
        else 0.0
    )

    if avg_sent >= 0.15 and bullish_count >= bearish_count:
        market_bias = "bullish"
    elif avg_sent <= -0.15 and bearish_count > bullish_count:
        market_bias = "bearish"
    else:
        market_bias = "mixed"

    indicators = []
    seen_tickers = set()
    candidates = list(res.get("selected_assets", [])) + [
        a for a in sorted(all_assets, key=lambda x: abs(x.get("sentiment", 0.0)), reverse=True)
    ]
    for item in candidates:
        t = item["ticker"].strip().upper()
        if t in seen_tickers:
            continue
        seen_tickers.add(t)
        sent_score = float(item.get("sentiment", 0.0))
        if sent_score >= 0.2:
            signal = "bullish"
        elif sent_score <= -0.2:
            signal = "bearish"
        else:
            signal = "neutral"

        indicators.append({
            "ticker": t,
            "company_name": item.get("company_name", t),
            "signal": signal,
            "sentiment": round(sent_score, 4),
            "bullish_ratio": round(float(item.get("bullish_ratio", 0.0)), 4),
            "bearish_ratio": round(float(item.get("bearish_ratio", 0.0)), 4),
            "avg_confidence": round(float(item.get("avg_confidence", 0.7)), 4),
            "avg_relevance": round(float(item.get("avg_relevance", 0.5)), 4),
            "news_volume": int(item.get("news_volume", 0)),
            "suggested_view": sentiment_to_bl_view(sent_score),
            "suggested_confidence": sentiment_to_bl_confidence(item.get("avg_confidence", 0.7)),
        })
        if len(indicators) >= max(top_n, 10):
            break

    return {
        "start_date": res["start_date"],
        "end_date": res["end_date"],
        "headlines_processed": res["headlines_processed"],
        "tickers_discovered": res["tickers_discovered"],
        "market_bias": market_bias,
        "average_sentiment": round(avg_sent, 4),
        "bullish_count": bullish_count,
        "bearish_count": bearish_count,
        "categories_used": res["categories_used"],
        "indicators": indicators,
        "suggested_views": res["suggested_views"],
        "suggested_confidence": res["suggested_confidence"],
    }


class _ArticleTargetImpact(BaseModel):
    id: int
    sentiment: float = Field(ge=-1.0, le=1.0)
    relevance: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    projection_impact: str
    reason: str
    affected_tickers: List[str] = Field(default_factory=list)


class _BatchTargetNewsResponse(BaseModel):
    results: List[_ArticleTargetImpact]


async def _analyze_articles_for_symbol(
    ticker: str,
    asset_name: str,
    start_date: str,
    end_date: str,
    limit: int = 8,
) -> List[Dict[str, Any]]:
    """Fetch Google News RSS articles via search_news and score directional impact for target ETF/stock."""
    queries = [f"{ticker} ETF OR stock"]
    topic_hint = ETF_TOPIC_HINTS.get(ticker)
    if topic_hint:
        queries.append(topic_hint)
    elif asset_name and asset_name != f"{ticker} Asset":
        queries.append(f"{asset_name} market news")

    semaphore = asyncio.Semaphore(2)
    timeout = aiohttp.ClientTimeout(total=25)
    raw_articles: List[Dict[str, Any]] = []

    async with aiohttp.ClientSession(timeout=timeout) as session:
        tasks = [
            search_news(
                session=session,
                semaphore=semaphore,
                query=q,
                category=ticker,
                start_date=start_date,
                end_date=end_date,
                limit=limit,
                min_sleep=0.2,
                max_sleep=0.6,
            )
            for q in queries
        ]
        batches = await asyncio.gather(*tasks, return_exceptions=True)
        for batch in batches:
            if isinstance(batch, list):
                raw_articles.extend(batch)

    articles = deduplicate_articles(raw_articles)[: max(limit, 10)]
    if not articles:
        return []

    instructions = (
        f"You are an institutional quantitative news analyst evaluating news impact specifically for "
        f"asset {ticker} ({asset_name}). For each headline, assess whether it projects a bullish, "
        f"bearish, or neutral return over the near term, provide sentiment (-1.0 to 1.0), relevance (0 to 1), "
        f"confidence (0 to 1), concise 1-sentence reason explaining the link to {ticker}, and key affected_tickers."
    )
    payload = {
        "target_asset": {"ticker": ticker, "name": asset_name},
        "headlines": [
            {
                "id": idx,
                "headline": art["headline"],
                "source": art.get("source", ""),
                "published_at": art.get("published_at", ""),
            }
            for idx, art in enumerate(articles)
        ],
    }

    async with AsyncOpenAI(max_retries=2, timeout=60) as client:
        response = await client.responses.parse(
            model=SENTIMENT_MODEL,
            input=[
                {"role": "system", "content": instructions},
                {"role": "user", "content": json.dumps(payload)},
            ],
            text_format=_BatchTargetNewsResponse,
            store=False,
        )

    parsed = response.output_parsed
    if not parsed:
        return []

    enriched: List[Dict[str, Any]] = []
    for item in parsed.results:
        if 0 <= item.id < len(articles):
            art = articles[item.id]
            sent_val = float(item.sentiment)
            if sent_val > 0.15:
                impact = "bullish"
            elif sent_val < -0.15:
                impact = "bearish"
            else:
                impact = "neutral"

            enriched.append({
                "headline": art["headline"],
                "source": art.get("source") or "Google News",
                "published_at": art.get("published_at", ""),
                "url": art.get("url", ""),
                "sentiment_score": round(sent_val, 3),
                "projection_impact": impact,
                "relevance": round(float(item.relevance), 3),
                "confidence": round(float(item.confidence), 3),
                "reason": item.reason,
                "affected_tickers": [t.strip().upper() for t in item.affected_tickers[:5]],
            })

    return sorted(enriched, key=lambda x: abs(x["sentiment_score"]) * x["relevance"], reverse=True)


def analyze_etf_news_and_projection_service(
    tickers: List[str],
    lookback_days: int = 14,
    price_range: str = "6m",
    limit: int = 8,
) -> Dict[str, Any]:
    """
    Combines historical stock/ETF price behavior with real related news articles and
    sentiment analysis to project bullish or bearish return expectations.
    """
    ensure_sentiment_env_loaded()

    clean_tickers = list(dict.fromkeys([t.strip().upper() for t in tickers if t.strip()]))
    if not clean_tickers:
        raise ValueError("At least one ETF or stock ticker must be provided.")

    range_days_map = {"1m": 32, "3m": 93, "6m": 183, "1y": 366, "5y": 1830}
    hist_days = range_days_map.get(price_range.lower(), 183)
    hist_start = (datetime.now(timezone.utc).date() - timedelta(days=hist_days)).isoformat()

    news_end = datetime.now(timezone.utc).date()
    news_start = news_end - timedelta(days=max(3, min(lookback_days, 30)))

    prices_df, valid_tickers = fetch_prices_resilient(clean_tickers, start=hist_start, min_rows=5)

    asset_names: Dict[str, str] = {}
    for t in valid_tickers:
        try:
            search = yf.Search(t, max_results=1)
            if search.quotes:
                q0 = search.quotes[0]
                asset_names[t] = q0.get("shortname") or q0.get("longname") or f"{t} Asset"
            else:
                asset_names[t] = f"{t} Asset"
        except Exception:
            asset_names[t] = f"{t} Asset"

    items_out: List[Dict[str, Any]] = []
    for t in valid_tickers:
        series = prices_df[t].dropna()
        current_price = float(series.iloc[-1])
        first_price = float(series.iloc[0])
        hist_return_pct = ((current_price / first_price) - 1.0) * 100.0 if first_price > 0 else 0.0

        rets = series.pct_change(fill_method=None).dropna()
        ann_vol_pct = float(rets.std() * np.sqrt(252) * 100.0) if len(rets) > 5 else 15.0
        years = max(len(series) / 252.0, 0.08)
        cagr = ((current_price / first_price) ** (1.0 / years) - 1.0) if (current_price > 0 and first_price > 0) else 0.0
        sharpe = (cagr - 0.035) / max(ann_vol_pct / 100.0, 1e-4)

        sma_50 = float(series.tail(50).mean()) if len(series) >= 50 else float(series.mean())
        sma_200 = float(series.tail(200).mean()) if len(series) >= 200 else float(series.mean())

        if current_price >= sma_50 and sma_50 >= sma_200 * 0.99:
            trend_signal = "bullish"
        elif current_price < sma_50 and current_price < sma_200:
            trend_signal = "bearish"
        else:
            trend_signal = "neutral"

        try:
            related_articles = run_async_safely(
                _analyze_articles_for_symbol(
                    ticker=t,
                    asset_name=asset_names[t],
                    start_date=news_start.isoformat(),
                    end_date=news_end.isoformat(),
                    limit=limit,
                )
            )
        except Exception as exc:
            logger.warning("Related news lookup failed for %s: %s", t, exc)
            related_articles = []

        if related_articles:
            scores = np.array([a["sentiment_score"] for a in related_articles])
            weights = np.array([max(0.05, a["relevance"] * a["confidence"]) for a in related_articles])
            news_sent = float(np.average(scores, weights=weights))
            avg_conf = float(np.mean([a["confidence"] for a in related_articles]))
        else:
            news_sent = 0.0
            avg_conf = 0.5

        hist_annual_tilt = float(np.clip(cagr, -0.25, 0.35))
        news_annual_tilt = float(np.clip(news_sent * 0.22, -0.22, 0.22))
        projected_annual_return_pct = (0.45 * hist_annual_tilt + 0.55 * news_annual_tilt) * 100.0

        if projected_annual_return_pct >= 5.0 or (news_sent >= 0.15 and trend_signal != "bearish"):
            projected_direction = "bullish"
        elif projected_annual_return_pct <= -2.0 or (news_sent <= -0.15 and trend_signal != "bullish"):
            projected_direction = "bearish"
        else:
            projected_direction = "neutral"

        hist_points = [
            {"date": dt.strftime("%Y-%m-%d"), "price": round(float(val), 2)}
            for dt, val in series.tail(60).items()
        ]

        items_out.append({
            "ticker": t,
            "name": asset_names[t],
            "current_price": round(current_price, 2),
            "range_selected": price_range,
            "historical_return_pct": round(hist_return_pct, 2),
            "annualized_volatility_pct": round(ann_vol_pct, 2),
            "sharpe_ratio": round(sharpe, 2),
            "sma_50": round(sma_50, 2),
            "sma_200": round(sma_200, 2),
            "trend_signal": trend_signal,
            "news_sentiment_score": round(news_sent, 4),
            "projected_direction": projected_direction,
            "projected_return_pct": round(projected_annual_return_pct, 2),
            "confidence": round(avg_conf, 3),
            "analysis_summary": (
                f"{t} ({asset_names[t]}) is currently ${current_price:.2f} with a {hist_return_pct:+.1f}% "
                f"return over {price_range.upper()} ({trend_signal} price trend) and weighted news sentiment "
                f"{news_sent:+.2f} across {len(related_articles)} related article(s), projecting a "
                f"{projected_direction.upper()} forward outlook ({projected_annual_return_pct:+.1f}% annualized blend)."
            ),
            "related_articles": related_articles,
            "historical_prices": hist_points,
        })

    return {
        "lookback_days": lookback_days,
        "price_range": price_range,
        "news_window": f"{news_start.isoformat()} -> {news_end.isoformat()}",
        "assets": items_out,
    }


def fetch_prices_resilient(
    tickers: List[str],
    start: str,
    end: Optional[str] = None,
    min_rows: int = 10,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Fetch historical closing prices via get_ticker_prices.
    If a combined download fails due to one invalid/missing AI-selected ticker,
    validates candidates individually and returns prices for valid tickers only.
    """
    clean_tickers = list(dict.fromkeys([t.strip().upper() for t in tickers if t.strip()]))
    if not clean_tickers:
        raise ValueError("Tickers list cannot be empty.")

    try:
        df = get_ticker_prices(clean_tickers, start=start, end=end)
        valid = [t for t in clean_tickers if t in df.columns]
        if len(df) >= min_rows and valid:
            return df, valid
    except Exception as exc:
        logger.warning("Combined price fetch failed (%s); probing individual tickers.", exc)

    valid_tickers: List[str] = []
    for t in clean_tickers:
        try:
            single_df = get_ticker_prices([t], start=start, end=end)
            if t in single_df.columns and len(single_df) >= min_rows:
                valid_tickers.append(t)
        except Exception:
            logger.info("Skipping ticker %s due to insufficient price history.", t)

    if not valid_tickers:
        raise ValueError("No tickers had sufficient price history in the requested range.")

    df = get_ticker_prices(valid_tickers, start=start, end=end)
    final_valid = [t for t in valid_tickers if t in df.columns]
    return df, final_valid
