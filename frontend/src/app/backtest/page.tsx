"use client";

import React, { useState, useEffect } from "react";
import Link from "next/link";
import {
  ArrowLeft,
  Play,
  TrendingUp,
  DollarSign,
  Activity,
  Calendar,
  Layers,
  RefreshCw,
  Compass,
  CheckCircle2,
  AlertCircle,
  Sliders,
  Wallet,
  Search,
  Plus,
  X,
  Sparkles,
  Bot,
} from "lucide-react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  AreaChart,
  Area,
  Legend,
} from "recharts";

interface BacktestSummary {
  initial_value: number;
  periodic_budget: number;
  total_capital_invested: number;
  final_portfolio_value: number;
  total_profit: number;
  total_return_pct: number;
  cagr_pct: number;
  annualized_volatility_pct: number;
  sharpe_ratio: number;
  max_drawdown_pct: number;
  win_rate_pct: number;
  total_trading_days: number;
  use_garch?: boolean;
  use_arima?: boolean;
  use_sentiment?: boolean;
  benchmark_final_value: number;
  benchmark_return_pct: number;
}

interface SentimentAsset {
  ticker: string;
  company_name: string;
  sentiment: number;
  bullish_ratio: number;
  avg_confidence: number;
  avg_relevance: number;
  news_volume: number;
  source_count: number;
  suggested_view: number;
  suggested_confidence: number;
}

interface SentimentReport {
  start_date: string;
  end_date: string;
  headlines_processed: number;
  tickers_discovered: number;
  selected_tickers: string[];
  selected_assets: SentimentAsset[];
  rebalance_scans?: Array<{
    rebalance_date: string;
    news_window: string;
    headlines_processed: number;
    tickers_discovered: number;
    ai_tickers_merged: string[];
  }>;
}

interface EquityPoint {
  date: string;
  portfolio_value: number;
  benchmark_value: number;
  capital_invested: number;
  drawdown_pct: number;
}

interface BacktestResponse {
  settings: any;
  tickers_used?: string[];
  sentiment_report?: SentimentReport | null;
  summary: BacktestSummary;
  equity_curve: EquityPoint[];
  rebalance_log: Array<{
    date: string;
    weights: Record<string, number>;
    portfolio_value: number;
    capital_invested: number;
    ai_tickers_merged?: string[];
  }>;
}

const INITIAL_TICKERS = ["SPY", "QQQ", "TLT", "GLD", "AAPL", "MSFT", "NVDA", "AMZN"];
const SENTIMENT_CATEGORIES = [
  { id: "technology", label: "Technology" },
  { id: "financials", label: "Financials" },
  { id: "energy", label: "Energy" },
  { id: "healthcare", label: "Healthcare" },
  { id: "consumer_discretionary", label: "Consumer Disc." },
  { id: "consumer_staples", label: "Consumer Staples" },
  { id: "industrials", label: "Industrials" },
  { id: "real_estate", label: "Real Estate" },
  { id: "utilities", label: "Utilities" },
  { id: "materials", label: "Materials" },
  { id: "communication_services", label: "Comm. Services" },
  { id: "macroeconomics", label: "Macroeconomics" },
  { id: "geopolitics", label: "Geopolitics" },
  { id: "corporate_events", label: "Corporate Events" },
];

export default function BacktestPage() {
  // Page Settings (NOT user config)
  const [startDate, setStartDate] = useState("2023-01-01");
  const [endDate, setEndDate] = useState("2024-01-01");
  const [tradingPeriod, setTradingPeriod] = useState<"daily" | "monthly">("monthly");
  const [initialValue, setInitialValue] = useState<number>(10000.0);
  const [budget, setBudget] = useState<number>(500.0);
  const [strategy, setStrategy] = useState<"black_litterman" | "mvo_max_sharpe" | "equal_weight">("black_litterman");
  const [selectedTickers, setSelectedTickers] = useState<string[]>(["SPY", "QQQ", "TLT", "GLD", "AAPL"]);
  const [availableTickers, setAvailableTickers] = useState<string[]>(INITIAL_TICKERS);

  // Asset Search state for expanding universe via /api/etfs/search
  const [assetSearchQuery, setAssetSearchQuery] = useState("");
  const [assetSearchResults, setAssetSearchResults] = useState<Array<{ ticker: string; name: string; category: string }>>([]);
  const [isSearchingAsset, setIsSearchingAsset] = useState(false);

  // Page-specific Views and Confidences
  const [views, setViews] = useState<Record<string, number>>({
    SPY: 0.12,
    QQQ: 0.16,
    TLT: 0.04,
    GLD: 0.10,
    AAPL: 0.15,
    MSFT: 0.16,
    NVDA: 0.25,
    AMZN: 0.18,
  });

  const [confidence, setConfidence] = useState<Record<string, number>>({
    SPY: 0.90,
    QQQ: 0.85,
    TLT: 0.70,
    GLD: 0.80,
    AAPL: 0.75,
    MSFT: 0.80,
    NVDA: 0.70,
    AMZN: 0.75,
  });

  const [minAlloc, setMinAlloc] = useState(0.05);
  const [useGarch, setUseGarch] = useState(false);
  const [useArima, setUseArima] = useState(false);

  // AI Sentiment Ticker Selection state (toggle + Top K stocks & Categories only)
  const [useSentiment, setUseSentiment] = useState(false);
  const [sentimentTopN, setSentimentTopN] = useState(5);
  const [sentimentCategories, setSentimentCategories] = useState<string[]>([
    "technology",
    "financials",
    "macroeconomics",
  ]);

  // Search effect querying /api/etfs/search
  useEffect(() => {
    if (!assetSearchQuery.trim()) {
      setAssetSearchResults([]);
      return;
    }
    const timer = setTimeout(async () => {
      setIsSearchingAsset(true);
      try {
        const res = await fetch(`/api/etfs/search?q=${encodeURIComponent(assetSearchQuery.trim())}`);
        if (res.ok) {
          const list = await res.json();
          setAssetSearchResults(list.slice(0, 6));
        }
      } catch (err) {
        console.error("Asset search failed:", err);
      } finally {
        setIsSearchingAsset(false);
      }
    }, 200);
    return () => clearTimeout(timer);
  }, [assetSearchQuery]);

  // Add asset to universe and automatically create Black-Litterman view
  const handleAddAsset = (ticker: string) => {
    const clean = ticker.trim().toUpperCase();
    if (!clean) return;

    if (!availableTickers.includes(clean)) {
      setAvailableTickers((prev) => [...prev, clean]);
    }
    if (!selectedTickers.includes(clean)) {
      setSelectedTickers((prev) => [...prev, clean]);
    }

    // Automatically create Black-Litterman return view and confidence for the asset
    setViews((prev) => ({
      ...prev,
      [clean]: prev[clean] !== undefined ? prev[clean] : 0.12,
    }));
    setConfidence((prev) => ({
      ...prev,
      [clean]: prev[clean] !== undefined ? prev[clean] : 0.80,
    }));

    setAssetSearchQuery("");
    setAssetSearchResults([]);
  };

  const handleRemoveAsset = (ticker: string) => {
    if (selectedTickers.length <= 2 && selectedTickers.includes(ticker)) {
      alert("Backtest requires at least 2 tickers in the universe.");
      return;
    }
    setSelectedTickers((prev) => prev.filter((t) => t !== ticker));
    setAvailableTickers((prev) => prev.filter((t) => t !== ticker));
  };

  const toggleTicker = (t: string) => {
    if (selectedTickers.includes(t)) {
      if (selectedTickers.length <= 2) {
        alert("Must select at least 2 tickers for backtesting.");
        return;
      }
      setSelectedTickers(selectedTickers.filter((item) => item !== t));
    } else {
      setSelectedTickers([...selectedTickers, t]);
      // Ensure Black-Litterman view and confidence exist
      setViews((prev) => ({
        ...prev,
        [t]: prev[t] !== undefined ? prev[t] : 0.12,
      }));
      setConfidence((prev) => ({
        ...prev,
        [t]: prev[t] !== undefined ? prev[t] : 0.80,
      }));
    }
  };

  const toggleSentimentCategory = (catId: string) => {
    setSentimentCategories((prev) =>
      prev.includes(catId) ? prev.filter((c) => c !== catId) : [...prev, catId]
    );
  };

  // Results state
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<BacktestResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const runBacktest = async () => {
    setRunning(true);
    setError(null);
    try {
      const payload: Record<string, any> = {
        start_date: startDate,
        end_date: endDate,
        trading_period: tradingPeriod,
        initial_value: initialValue,
        budget: budget,
        strategy: strategy,
        tickers: selectedTickers,
        views: views,
        confidence: confidence,
        min_alloc: minAlloc,
        max_alloc: 0.40,
        use_garch: useGarch,
        use_arima: useArima,
      };
      if (useSentiment) {
        payload.use_sentiment = true;
        payload.sentiment_top_n = sentimentTopN;
        if (sentimentCategories.length > 0) {
          payload.sentiment_categories = sentimentCategories;
        }
      }

      const res = await fetch("/api/backtest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Backtest execution failed");
      }

      const data: BacktestResponse = await res.json();
      setResult(data);
    } catch (err: any) {
      console.error(err);
      setError(err.message || "Failed to execute backtest");
    } finally {
      setRunning(false);
    }
  };

  // Apply Agent-generated setup blueprint if navigated with ?prefill=agent, otherwise run default on mount
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    if (params.get("prefill") === "agent") {
      const raw = localStorage.getItem("aq_backtest_prefill");
      if (raw) {
        try {
          const cfg = JSON.parse(raw);
          if (cfg.start_date) setStartDate(cfg.start_date);
          if (cfg.end_date) setEndDate(cfg.end_date);
          if (cfg.trading_period === "daily" || cfg.trading_period === "monthly") {
            setTradingPeriod(cfg.trading_period);
          }
          if (typeof cfg.initial_value === "number") setInitialValue(cfg.initial_value);
          if (typeof cfg.budget === "number") setBudget(cfg.budget);
          if (cfg.strategy) setStrategy(cfg.strategy);
          if (Array.isArray(cfg.tickers) && cfg.tickers.length >= 2) {
            setSelectedTickers(cfg.tickers);
            setAvailableTickers((prev) => Array.from(new Set([...prev, ...cfg.tickers])));
          }
          if (cfg.views) setViews((prev) => ({ ...prev, ...cfg.views }));
          if (cfg.confidence) setConfidence((prev) => ({ ...prev, ...cfg.confidence }));
          if (typeof cfg.min_alloc === "number") setMinAlloc(cfg.min_alloc);
          if (typeof cfg.use_garch === "boolean") setUseGarch(cfg.use_garch);
          if (typeof cfg.use_arima === "boolean") setUseArima(cfg.use_arima);
          if (typeof cfg.use_sentiment === "boolean") setUseSentiment(cfg.use_sentiment);
          if (typeof cfg.sentiment_top_n === "number") setSentimentTopN(cfg.sentiment_top_n);
          if (Array.isArray(cfg.sentiment_categories)) setSentimentCategories(cfg.sentiment_categories);
          localStorage.removeItem("aq_backtest_prefill");

          // Execute directly using the prefilled payload so first render reflects agent config
          (async () => {
            setRunning(true);
            setError(null);
            try {
              const res = await fetch("/api/backtest", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                  start_date: cfg.start_date,
                  end_date: cfg.end_date,
                  trading_period: cfg.trading_period,
                  initial_value: cfg.initial_value,
                  budget: cfg.budget,
                  strategy: cfg.strategy,
                  tickers: cfg.tickers,
                  views: cfg.views,
                  confidence: cfg.confidence,
                  min_alloc: cfg.min_alloc ?? 0.05,
                  max_alloc: cfg.max_alloc ?? 0.40,
                  use_garch: Boolean(cfg.use_garch),
                  use_arima: Boolean(cfg.use_arima),
                  use_sentiment: Boolean(cfg.use_sentiment),
                  sentiment_top_n: cfg.sentiment_top_n ?? 5,
                  sentiment_categories: cfg.sentiment_categories ?? null,
                }),
              });
              if (res.ok) {
                const json: BacktestResponse = await res.json();
                setResult(json);
              }
            } catch (e) {
              console.error("Prefilled backtest failed:", e);
            } finally {
              setRunning(false);
            }
          })();
          return;
        } catch (err) {
          console.error("Failed parsing aq_backtest_prefill:", err);
        }
      }
    }
    runBacktest();
  }, []);

  return (
    <div className="flex flex-col min-h-screen bg-slate-950 text-slate-100 font-sans">
      {/* Top Header */}
      <header className="border-b border-slate-800/80 bg-slate-900/60 backdrop-blur-xl sticky top-0 z-40 px-6 py-4">
        <div className="max-w-7xl mx-auto flex items-center justify-between">
          <div className="flex items-center gap-4">
            <Link
              href="/"
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white text-xs font-medium transition cursor-pointer"
            >
              <ArrowLeft className="w-4 h-4" />
              Portfolio Dashboard
            </Link>

            <div className="h-4 w-px bg-slate-800"></div>

            <div className="flex items-center gap-2">
              <Compass className="w-5 h-5 text-indigo-400" />
              <h1 className="text-lg font-bold text-white tracking-tight">STRATEGY BACKTESTING STUDIO</h1>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <Link
              href="/agent"
              className="flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-cyan-600/20 hover:bg-cyan-600/30 border border-cyan-500/40 text-cyan-300 text-xs font-semibold transition"
            >
              <Bot className="w-4 h-4" />
              AI Agent
            </Link>
            <button
              onClick={runBacktest}
              disabled={running}
              className="flex items-center gap-2 px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-bold shadow-lg shadow-indigo-600/30 transition cursor-pointer"
            >
              <Play className={`w-3.5 h-3.5 ${running ? "animate-spin" : ""}`} />
              {running ? "Simulating..." : "Run Backtest"}
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto w-full px-6 py-8 flex-1 flex flex-col gap-6">
        {/* Settings on the PAGE (Independent of User Config) */}
        <section className="p-6 rounded-2xl bg-slate-900/80 border border-slate-800 shadow-md flex flex-col gap-5">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <div>
              <h2 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                <Sliders className="w-4 h-4 text-cyan-400" />
                Backtest Configuration (Settings on Page)
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Configure walk-forward backtest parameters, time boundaries, periodic budget contributions, and strategy models.
              </p>
            </div>
            <span className="text-[10px] px-2.5 py-1 rounded bg-slate-950 text-cyan-300 font-mono border border-slate-800">
              Page-Specific Settings
            </span>
          </div>

          {/* Form Controls Grid */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4 text-xs font-mono">
            {/* Start Date */}
            <div>
              <label className="block text-slate-400 mb-1">Start Date:</label>
              <input
                type="date"
                value={startDate}
                onChange={(e) => setStartDate(e.target.value)}
                className="w-full p-2.5 rounded-xl bg-slate-950 border border-slate-800 text-white focus:outline-none focus:border-cyan-500"
              />
            </div>

            {/* End Date */}
            <div>
              <label className="block text-slate-400 mb-1">End Date:</label>
              <input
                type="date"
                value={endDate}
                onChange={(e) => setEndDate(e.target.value)}
                className="w-full p-2.5 rounded-xl bg-slate-950 border border-slate-800 text-white focus:outline-none focus:border-cyan-500"
              />
            </div>

            {/* Trading Period */}
            <div>
              <label className="block text-slate-400 mb-1">Trading Period:</label>
              <select
                value={tradingPeriod}
                onChange={(e) => setTradingPeriod(e.target.value as any)}
                className="w-full p-2.5 rounded-xl bg-slate-950 border border-slate-800 text-white focus:outline-none focus:border-cyan-500"
              >
                <option value="monthly">Monthly Rebalance</option>
                <option value="daily">Daily Rebalance</option>
              </select>
            </div>

            {/* Initial Value */}
            <div>
              <label className="block text-slate-400 mb-1">Initial Value ($):</label>
              <input
                type="number"
                min="1000"
                step="500"
                value={initialValue}
                onChange={(e) => setInitialValue(parseFloat(e.target.value))}
                className="w-full p-2.5 rounded-xl bg-slate-950 border border-slate-800 text-white focus:outline-none focus:border-cyan-500"
              />
            </div>

            {/* Periodic Budget */}
            <div>
              <label className="block text-slate-400 mb-1">Budget / Period ($):</label>
              <input
                type="number"
                min="0"
                step="100"
                value={budget}
                onChange={(e) => setBudget(parseFloat(e.target.value))}
                className="w-full p-2.5 rounded-xl bg-slate-950 border border-slate-800 text-white focus:outline-none focus:border-cyan-500"
              />
            </div>
          </div>

          {/* Strategy Selection & Tickers */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 pt-2">
            <div>
              <label className="block text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">
                Optimization Strategy:
              </label>
              <div className="grid grid-cols-3 gap-2 text-xs font-mono">
                {[
                  { id: "black_litterman", label: "Black-Litterman MVO" },
                  { id: "mvo_max_sharpe", label: "MVO Max Sharpe" },
                  { id: "equal_weight", label: "Equal Weight 1/N" },
                ].map((s) => (
                  <button
                    key={s.id}
                    onClick={() => setStrategy(s.id as any)}
                    className={`py-2 px-2.5 rounded-xl border text-center transition cursor-pointer font-bold ${
                      strategy === s.id
                        ? "bg-indigo-600 text-white border-indigo-400 shadow-sm"
                        : "bg-slate-950 text-slate-400 border-slate-800 hover:text-white"
                    }`}
                  >
                    {s.label}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between mb-2">
                <label className="block text-xs font-semibold text-slate-400 uppercase tracking-wider">
                  Asset Universe ({selectedTickers.length} Selected):
                </label>
                <span className="text-[10px] text-slate-500 font-mono">
                  Min 2 required • Search & select any asset
                </span>
              </div>

              {/* Asset Search & Select Input */}
              <div className="relative mb-2.5">
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    if (assetSearchQuery.trim()) {
                      handleAddAsset(assetSearchQuery.trim());
                    }
                  }}
                  className="relative"
                >
                  <Search className="absolute left-3 top-2.5 w-3.5 h-3.5 text-slate-400" />
                  <input
                    type="text"
                    value={assetSearchQuery}
                    onChange={(e) => setAssetSearchQuery(e.target.value)}
                    placeholder="Search ETF/Stock (e.g. VTI, JPM, TSLA, BND)..."
                    className="w-full pl-9 pr-20 py-2 rounded-xl bg-slate-950 border border-slate-800 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-500 font-mono transition"
                  />
                  <button
                    type="submit"
                    disabled={!assetSearchQuery.trim()}
                    className="absolute right-1.5 top-1 px-2.5 py-1 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white text-[11px] font-bold transition cursor-pointer flex items-center gap-1"
                  >
                    <Plus className="w-3 h-3" />
                    Add
                  </button>
                </form>

                {/* Live Search Suggestions Dropdown */}
                {assetSearchResults.length > 0 && (
                  <div className="absolute top-11 left-0 right-0 z-50 bg-slate-900 border border-slate-700 rounded-xl shadow-2xl overflow-hidden max-h-56 overflow-y-auto">
                    {assetSearchResults.map((item) => (
                      <div
                        key={item.ticker}
                        onClick={() => handleAddAsset(item.ticker)}
                        className="flex items-center justify-between px-3.5 py-2 hover:bg-slate-800 transition border-b border-slate-800/60 last:border-0 cursor-pointer"
                      >
                        <div className="flex items-center gap-2">
                          <span className="font-bold font-mono text-cyan-300 text-xs">{item.ticker}</span>
                          <span className="text-[11px] text-slate-300 truncate max-w-[180px] sm:max-w-[260px]">
                            {item.name}
                          </span>
                        </div>
                        <div className="flex items-center gap-2">
                          <span className="text-[9px] text-slate-400 bg-slate-950 px-1.5 py-0.5 rounded font-mono">
                            {item.category}
                          </span>
                          <span className="text-[10px] text-indigo-400 font-bold flex items-center gap-0.5 hover:text-indigo-300">
                            <Plus className="w-3 h-3" /> Select
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Asset Chips */}
              <div className="flex flex-wrap gap-1.5">
                {availableTickers.map((t) => (
                  <div key={t} className="inline-flex items-center">
                    <button
                      type="button"
                      onClick={() => toggleTicker(t)}
                      className={`px-3 py-1.5 rounded-lg text-xs font-mono font-bold transition cursor-pointer border ${
                        selectedTickers.includes(t)
                          ? "bg-cyan-600 text-white border-cyan-400"
                          : "bg-slate-950 text-slate-400 border-slate-800 hover:text-white"
                      }`}
                    >
                      {t} {selectedTickers.includes(t) && "✓"}
                    </button>
                    {!INITIAL_TICKERS.includes(t) && (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          handleRemoveAsset(t);
                        }}
                        className="ml-1 p-1 rounded-md bg-slate-950 hover:bg-rose-950 border border-slate-800 hover:border-rose-800 text-slate-500 hover:text-rose-300 transition cursor-pointer"
                        title={`Remove ${t} from Universe`}
                      >
                        <X className="w-3 h-3" />
                      </button>
                    )}
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Dynamic Advanced Forecasting Models (GARCH, ARIMA & AI Sentiment) */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            {/* GARCH Conditional Volatility Toggle */}
            <div className="p-4 rounded-xl bg-slate-950/70 border border-slate-800 flex flex-col justify-between gap-4">
              <div className="flex items-start gap-3">
                <div
                  className={`p-2 rounded-lg shrink-0 ${
                    useGarch
                      ? "bg-cyan-500/20 text-cyan-400 border border-cyan-500/40"
                      : "bg-slate-800 text-slate-400"
                  }`}
                >
                  <Activity className="w-5 h-5" />
                </div>
                <div>
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="text-xs font-bold text-white uppercase tracking-wider">
                      GARCH(1,1) Covariance
                    </span>
                    <span
                      className={`text-[9px] px-2 py-0.5 rounded font-mono font-bold ${
                        useGarch
                          ? "bg-cyan-950 text-cyan-400 border border-cyan-800"
                          : "bg-slate-900 text-slate-400 border border-slate-800"
                      }`}
                    >
                      {useGarch ? "DYNAMIC GARCH ACTIVE" : "SHRINKAGE COV"}
                    </span>
                  </div>
                  <p className="text-xs text-slate-400 mt-1">
                    Forecast dynamic conditional volatility & covariance matrix using GARCH(1,1) instead of static historical covariance.
                  </p>
                </div>
              </div>

              <div className="flex justify-end">
                <button
                  type="button"
                  onClick={() => setUseGarch(!useGarch)}
                  className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition flex items-center gap-1.5 cursor-pointer ${
                    useGarch
                      ? "bg-cyan-500 hover:bg-cyan-400 text-slate-950 shadow-lg shadow-cyan-500/20"
                      : "bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700"
                  }`}
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${useGarch ? "rotate-180 transition-transform" : ""}`} />
                  {useGarch ? "Disable GARCH" : "Enable GARCH Covariance"}
                </button>
              </div>
            </div>

            {/* ARIMA Return Forecast Toggle */}
            <div className="p-4 rounded-xl bg-slate-950/70 border border-slate-800 flex flex-col justify-between gap-4">
              <div className="flex items-start gap-3">
                <div
                  className={`p-2 rounded-lg shrink-0 ${
                    useArima
                      ? "bg-amber-500/20 text-amber-400 border border-amber-500/40"
                      : "bg-slate-800 text-slate-400"
                  }`}
                >
                  <TrendingUp className="w-5 h-5" />
                </div>
                <div>
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="text-xs font-bold text-white uppercase tracking-wider">
                      ARIMA(1,0,1) Return Projection
                    </span>
                    <span
                      className={`text-[9px] px-2 py-0.5 rounded font-mono font-bold ${
                        useArima
                          ? "bg-amber-950 text-amber-300 border border-amber-800"
                          : "bg-slate-900 text-slate-400 border border-slate-800"
                      }`}
                    >
                      {useArima ? "ARIMA(1,0,1) ACTIVE" : "HISTORICAL EMA RETURNS"}
                    </span>
                  </div>
                  <p className="text-xs text-slate-400 mt-1">
                    Project expected returns via ARIMA(1,0,1) time series forecasting instead of historical exponential moving averages.
                  </p>
                </div>
              </div>

              <div className="flex justify-end">
                <button
                  type="button"
                  onClick={() => setUseArima(!useArima)}
                  className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition flex items-center gap-1.5 cursor-pointer ${
                    useArima
                      ? "bg-amber-500 hover:bg-amber-400 text-slate-950 shadow-lg shadow-amber-500/20"
                      : "bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700"
                  }`}
                >
                  <TrendingUp className="w-3.5 h-3.5" />
                  {useArima ? "Disable ARIMA" : "Enable ARIMA Projections"}
                </button>
              </div>
            </div>

            {/* AI Sentiment Ticker Selector Toggle (sentiment.py) */}
            <div className="p-4 rounded-xl bg-slate-950/70 border border-slate-800 flex flex-col justify-between gap-4">
              <div className="flex items-start gap-3">
                <div
                  className={`p-2 rounded-lg shrink-0 ${
                    useSentiment
                      ? "bg-emerald-500/20 text-emerald-400 border border-emerald-500/40"
                      : "bg-slate-800 text-slate-400"
                  }`}
                >
                  <Sparkles className="w-5 h-5" />
                </div>
                <div>
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="text-xs font-bold text-white uppercase tracking-wider">
                      AI Sentiment Rebalance Picks
                    </span>
                    <span
                      className={`text-[9px] px-2 py-0.5 rounded font-mono font-bold ${
                        useSentiment
                          ? "bg-emerald-950 text-emerald-300 border border-emerald-800"
                          : "bg-slate-900 text-slate-400 border border-slate-800"
                      }`}
                    >
                      {useSentiment ? "FIXED + AI MERGED" : "FIXED PORTFOLIO ONLY"}
                    </span>
                  </div>
                  <p className="text-xs text-slate-400 mt-1">
                    Scan market news during each {tradingPeriod} rebalance (<code className="text-emerald-300">sentiment.py</code>) and merge top {sentimentTopN} stocks with the fixed portfolio.
                  </p>
                </div>
              </div>

              <div className="flex items-center justify-end">
                <button
                  type="button"
                  onClick={() => setUseSentiment(!useSentiment)}
                  className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition flex items-center gap-1.5 cursor-pointer ${
                    useSentiment
                      ? "bg-emerald-500 hover:bg-emerald-400 text-slate-950 shadow-lg shadow-emerald-500/20"
                      : "bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700"
                  }`}
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  {useSentiment ? "Disable AI Sentiment" : "Enable AI Sentiment"}
                </button>
              </div>
            </div>
          </div>

          {/* AI Sentiment Options: Top K Stocks & Categories Only */}
          {useSentiment && (
            <div className="p-4 rounded-xl bg-slate-950/80 border border-emerald-900/50 flex flex-col gap-3 text-xs font-mono">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <Sparkles className="w-4 h-4 text-emerald-400" />
                  <span className="font-bold text-white uppercase">AI Sentiment Options</span>
                </div>
                <div className="flex items-center gap-2">
                  <label className="text-slate-400 text-[11px]">Top K Stocks:</label>
                  <input
                    type="number"
                    min={1}
                    max={15}
                    value={sentimentTopN}
                    onChange={(e) => setSentimentTopN(Math.max(1, Math.min(15, parseInt(e.target.value, 10) || 5)))}
                    className="w-16 px-2 py-1 rounded-lg bg-slate-900 border border-slate-800 text-white text-[11px] text-center"
                  />
                </div>
              </div>

              {/* Categories Chips */}
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-[10px] text-slate-400 mr-1">Categories:</span>
                {SENTIMENT_CATEGORIES.map((cat) => (
                  <button
                    key={cat.id}
                    type="button"
                    onClick={() => toggleSentimentCategory(cat.id)}
                    className={`px-2 py-0.5 rounded text-[10px] border transition cursor-pointer ${
                      sentimentCategories.includes(cat.id)
                        ? "bg-emerald-950 text-emerald-300 border-emerald-700"
                        : "bg-slate-900 text-slate-400 border-slate-800 hover:text-white"
                    }`}
                  >
                    {cat.label}
                  </button>
                ))}
                <button
                  type="button"
                  onClick={() => setSentimentCategories([])}
                  className={`px-2 py-0.5 rounded text-[10px] border transition cursor-pointer ${
                    sentimentCategories.length === 0
                      ? "bg-emerald-600 text-white border-emerald-400"
                      : "bg-slate-900 text-slate-400 border-slate-800 hover:text-white"
                  }`}
                >
                  All Categories
                </button>
              </div>
            </div>
          )}

          {/* Page-Specific Black-Litterman Views Matrix */}
          {strategy === "black_litterman" && (
            <div className="p-4 rounded-xl bg-slate-950/70 border border-slate-800/80">
              <div className="flex items-center justify-between mb-3">
                <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider block">
                  Black-Litterman Return Views & Confidence ({selectedTickers.length} Assets Active):
                </span>
                <span className="text-[10px] text-cyan-400 font-mono">
                  All universe assets automatically integrated with views
                </span>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-3">
                {selectedTickers.map((t) => (
                  <div key={t} className="p-3 rounded-lg bg-slate-900 border border-slate-800 text-xs font-mono">
                    <div className="flex items-center justify-between mb-2">
                      <span className="font-bold text-white text-sm">{t}</span>
                      <span className="text-cyan-300 font-bold">
                        {((views[t] ?? 0.12) * 100).toFixed(0)}% ret • {((confidence[t] ?? 0.8) * 100).toFixed(0)}% conf
                      </span>
                    </div>
                    <div className="flex flex-col gap-1.5">
                      <input
                        type="range"
                        min="-0.05"
                        max="0.30"
                        step="0.01"
                        value={views[t] ?? 0.12}
                        onChange={(e) => setViews({ ...views, [t]: parseFloat(e.target.value) })}
                        className="w-full accent-cyan-400"
                      />
                      <input
                        type="range"
                        min="0.20"
                        max="0.95"
                        step="0.05"
                        value={confidence[t] ?? 0.80}
                        onChange={(e) => setConfidence({ ...confidence, [t]: parseFloat(e.target.value) })}
                        className="w-full accent-indigo-400"
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>

        {/* Error notification */}
        {error && (
          <div className="p-4 rounded-xl bg-rose-950/70 border border-rose-800 text-rose-300 text-xs flex items-center gap-2">
            <AlertCircle className="w-5 h-5 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {/* Backtest Results Display */}
        {result && (
          <div className="flex flex-col gap-6 animate-fade-in">
            {/* Strategy Model Badge Bar */}
            <div className="flex flex-wrap items-center justify-between gap-3 p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 text-xs font-mono">
              <div className="flex items-center gap-2 flex-wrap">
                <span className="text-slate-400">Strategy:</span>
                <span className="px-2 py-0.5 rounded bg-indigo-950 text-indigo-300 border border-indigo-800/60 font-bold uppercase">
                  {result.settings.strategy.replace("_", " ")}
                </span>
                <span className="text-slate-600">•</span>
                <span className="text-slate-400">Covariance:</span>
                <span
                  className={`px-2 py-0.5 rounded font-bold ${
                    result.settings.use_garch
                      ? "bg-cyan-950 text-cyan-300 border border-cyan-800"
                      : "bg-slate-800 text-slate-300 border border-slate-700"
                  }`}
                >
                  {result.settings.use_garch
                    ? "GARCH(1,1) Dynamic"
                    : "Ledoit-Wolf Shrinkage"}
                </span>
                <span className="text-slate-600">•</span>
                <span className="text-slate-400">Expected Returns:</span>
                <span
                  className={`px-2 py-0.5 rounded font-bold ${
                    result.settings.use_arima
                      ? "bg-amber-950 text-amber-300 border border-amber-800"
                      : "bg-slate-800 text-slate-300 border border-slate-700"
                  }`}
                >
                  {result.settings.use_arima
                    ? "ARIMA(1,0,1) Forecast"
                    : "Historical EMA"}
                </span>
                <span className="text-slate-600">•</span>
                <span className="text-slate-400">Tickers:</span>
                <span
                  className={`px-2 py-0.5 rounded font-bold ${
                    result.settings.use_sentiment
                      ? "bg-emerald-950 text-emerald-300 border border-emerald-800"
                      : "bg-slate-800 text-slate-300 border border-slate-700"
                  }`}
                >
                  {result.settings.use_sentiment
                    ? `Fixed + AI Merged (${result.tickers_used?.length || 0})`
                    : `Fixed (${result.tickers_used?.length || selectedTickers.length})`}
                </span>
              </div>
              <div className="text-slate-400">
                Rebalance: <span className="text-white font-bold capitalize">{result.settings.trading_period}</span> • Trading Days: <span className="text-white font-bold">{result.summary.total_trading_days}</span>
              </div>
            </div>

            {/* AI Sentiment Discovery Report Results */}
            {result.sentiment_report && (
              <section className="p-5 rounded-2xl bg-slate-900/80 border border-emerald-900/60 shadow-md flex flex-col gap-3">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2.5">
                  <div className="flex items-center gap-2">
                    <Sparkles className="w-4 h-4 text-emerald-400" />
                    <h3 className="text-xs font-bold text-white uppercase tracking-wider">
                      AI Sentiment Merged Opportunities Across Rebalances ({result.sentiment_report.selected_tickers.length} Unique AI Stocks)
                    </h3>
                  </div>
                  <div className="text-[11px] font-mono text-slate-400">
                    Rebalances Scanned:{" "}
                    <span className="text-white font-bold">{result.sentiment_report.rebalance_scans?.length || 0}</span> • Headlines:{" "}
                    <span className="text-emerald-300 font-bold">{result.sentiment_report.headlines_processed}</span>
                  </div>
                </div>

                {result.sentiment_report.selected_assets.length > 0 && (
                  <div className="overflow-x-auto max-h-56">
                    <table className="w-full text-left text-xs font-mono">
                      <thead className="bg-slate-950 text-slate-400 uppercase text-[10px] border-b border-slate-800">
                        <tr>
                          <th className="py-2 px-3">Ticker</th>
                          <th className="py-2 px-3">Company</th>
                          <th className="py-2 px-3">Sentiment</th>
                          <th className="py-2 px-3">Bullish %</th>
                          <th className="py-2 px-3">Confidence</th>
                          <th className="py-2 px-3">News Vol</th>
                          <th className="py-2 px-3">BL View</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60">
                        {result.sentiment_report.selected_assets.map((asset) => (
                          <tr key={asset.ticker} className="hover:bg-slate-800/30">
                            <td className="py-2 px-3 font-bold text-emerald-300">
                              <Link href={`/etfs/${asset.ticker}`} className="hover:underline">
                                {asset.ticker}
                              </Link>
                            </td>
                            <td className="py-2 px-3 text-slate-300">{asset.company_name}</td>
                            <td className="py-2 px-3 font-bold text-emerald-400">+{asset.sentiment.toFixed(2)}</td>
                            <td className="py-2 px-3 text-cyan-300">{(asset.bullish_ratio * 100).toFixed(0)}%</td>
                            <td className="py-2 px-3 text-indigo-300">{(asset.avg_confidence * 100).toFixed(0)}%</td>
                            <td className="py-2 px-3 text-slate-400">{asset.news_volume}</td>
                            <td className="py-2 px-3 font-bold text-white">+{(asset.suggested_view * 100).toFixed(1)}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </section>
            )}

            {/* Metric Summary Cards */}
            <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-3">
              <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800">
                <span className="text-[10px] text-slate-400 uppercase font-mono">Final Value</span>
                <div className="text-xl font-bold font-mono text-cyan-300 mt-1">
                  ${result.summary.final_portfolio_value.toLocaleString("en-US", { minimumFractionDigits: 0 })}
                </div>
                <span className="text-[10px] text-slate-500">
                  Invested: ${result.summary.total_capital_invested.toLocaleString()}
                </span>
              </div>

              <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800">
                <span className="text-[10px] text-slate-400 uppercase font-mono">Total Return</span>
                <div
                  className={`text-xl font-bold font-mono mt-1 ${
                    result.summary.total_return_pct >= 0 ? "text-emerald-400" : "text-rose-400"
                  }`}
                >
                  {result.summary.total_return_pct >= 0 ? "+" : ""}{result.summary.total_return_pct.toFixed(2)}%
                </div>
                <span className="text-[10px] text-slate-500">
                  Profit: ${result.summary.total_profit.toLocaleString()}
                </span>
              </div>

              <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800">
                <span className="text-[10px] text-slate-400 uppercase font-mono">CAGR</span>
                <div className="text-xl font-bold font-mono text-emerald-300 mt-1">
                  {result.summary.cagr_pct.toFixed(2)}%
                </div>
                <span className="text-[10px] text-slate-500">Annualized growth</span>
              </div>

              <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800">
                <span className="text-[10px] text-slate-400 uppercase font-mono">Sharpe Ratio</span>
                <div className="text-xl font-bold font-mono text-indigo-300 mt-1">
                  {result.summary.sharpe_ratio.toFixed(2)}
                </div>
                <span className="text-[10px] text-slate-500">
                  Vol: {result.summary.annualized_volatility_pct.toFixed(1)}%
                </span>
              </div>

              <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800">
                <span className="text-[10px] text-slate-400 uppercase font-mono">Max Drawdown</span>
                <div className="text-xl font-bold font-mono text-rose-400 mt-1">
                  -{result.summary.max_drawdown_pct.toFixed(2)}%
                </div>
                <span className="text-[10px] text-slate-500">Win Rate: {result.summary.win_rate_pct.toFixed(0)}%</span>
              </div>

              <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800">
                <span className="text-[10px] text-slate-400 uppercase font-mono">SPY Benchmark</span>
                <div className="text-xl font-bold font-mono text-slate-300 mt-1">
                  ${result.summary.benchmark_final_value.toLocaleString("en-US", { minimumFractionDigits: 0 })}
                </div>
                <span className="text-[10px] text-slate-500">
                  Return: {result.summary.benchmark_return_pct >= 0 ? "+" : ""}{result.summary.benchmark_return_pct.toFixed(2)}%
                </span>
              </div>
            </div>

            {/* Growth of Portfolio Chart */}
            <div className="p-6 rounded-2xl bg-slate-900/80 border border-slate-800 shadow-md">
              <div className="flex items-center justify-between mb-4">
                <div>
                  <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                    <TrendingUp className="w-4 h-4 text-emerald-400" />
                    Portfolio Growth vs SPY Benchmark Over Time
                  </h3>
                  <p className="text-xs text-slate-400">
                    Walk-forward equity curve with ${initialValue.toLocaleString()} starting value and $
                    {budget.toLocaleString()} contributed per {tradingPeriod}.
                  </p>
                </div>
              </div>

              <div className="h-96 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={result.equity_curve} margin={{ top: 10, right: 20, left: 10, bottom: 0 }}>
                    <XAxis dataKey="date" stroke="#64748b" tick={{ fontSize: 11 }} />
                    <YAxis
                      stroke="#64748b"
                      tickFormatter={(v) => `$${(v / 1000).toFixed(0)}k`}
                      domain={["auto", "auto"]}
                      tick={{ fontSize: 11 }}
                    />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", borderRadius: "0.5rem" }}
                      formatter={(val: any, name: any) => [
                        typeof val === "number" ? `$${val.toLocaleString("en-US", { minimumFractionDigits: 2 })}` : String(val),
                        String(name || ""),
                      ]}
                    />
                    <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
                    <Line
                      type="monotone"
                      dataKey="portfolio_value"
                      stroke="#38bdf8"
                      strokeWidth={2.5}
                      dot={false}
                      name="Active Strategy Portfolio ($)"
                    />
                    <Line
                      type="monotone"
                      dataKey="benchmark_value"
                      stroke="#94a3b8"
                      strokeWidth={1.5}
                      strokeDasharray="4 4"
                      dot={false}
                      name="SPY Benchmark Buy-and-Hold ($)"
                    />
                    <Line
                      type="monotone"
                      dataKey="capital_invested"
                      stroke="#818cf8"
                      strokeWidth={1}
                      dot={false}
                      name="Total Capital Contributed ($)"
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Drawdown Curve */}
            <div className="p-6 rounded-2xl bg-slate-900/80 border border-slate-800 shadow-md">
              <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider block mb-3">
                Underwater Drawdown Curve (% Decline from Historical Peak)
              </span>
              <div className="h-44 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={result.equity_curve} margin={{ top: 5, right: 20, left: 10, bottom: 0 }}>
                    <XAxis dataKey="date" stroke="#64748b" tick={{ fontSize: 10 }} />
                    <YAxis stroke="#64748b" tickFormatter={(v) => `${v}%`} tick={{ fontSize: 10 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }}
                      formatter={(val: any) => [typeof val === "number" ? `${val.toFixed(2)}%` : val, "Drawdown"]}
                    />
                    <Area type="monotone" dataKey="drawdown_pct" stroke="#f43f5e" fill="#f43f5e" fillOpacity={0.2} name="Drawdown %" />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Rebalance Schedule Log */}
            <div className="p-6 rounded-2xl bg-slate-900/80 border border-slate-800 shadow-md">
              <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider block mb-3">
                Sample Rebalance Schedule & Asset Allocation Allocations
              </span>
              <div className="overflow-x-auto max-h-64">
                <table className="w-full text-left text-xs font-mono">
                  <thead className="bg-slate-950 text-slate-400 uppercase text-[10px] border-b border-slate-800">
                    <tr>
                      <th className="py-2.5 px-3">Date</th>
                      <th className="py-2.5 px-3">Portfolio Value</th>
                      <th className="py-2.5 px-3">Capital Contributed</th>
                      <th className="py-2.5 px-3">Optimal Target Allocations</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {result.rebalance_log.map((r, i) => (
                      <tr key={i} className="hover:bg-slate-800/30">
                        <td className="py-2.5 px-3 font-bold text-white">{r.date}</td>
                        <td className="py-2.5 px-3 text-cyan-300 font-bold">${r.portfolio_value.toLocaleString()}</td>
                        <td className="py-2.5 px-3 text-slate-300">${r.capital_invested.toLocaleString()}</td>
                        <td className="py-2.5 px-3">
                          <div className="flex flex-wrap gap-1.5">
                            {Object.entries(r.weights).map(([t, w]) => {
                              const isAiMerged = r.ai_tickers_merged?.includes(t);
                              return (
                                <span
                                  key={t}
                                  className={`px-1.5 py-0.5 rounded border text-[10px] ${
                                    isAiMerged
                                      ? "bg-emerald-950/70 border-emerald-800 text-emerald-300"
                                      : "bg-slate-950 border-slate-800 text-slate-200"
                                  }`}
                                >
                                  {t}: <b>{(w * 100).toFixed(1)}%</b>
                                  {isAiMerged && <span className="ml-1 text-[8px] text-emerald-400">AI</span>}
                                </span>
                              );
                            })}
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
