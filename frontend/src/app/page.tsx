"use client";

import React, { useState, useEffect, useCallback } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  TrendingUp,
  TrendingDown,
  DollarSign,
  Activity,
  Layers,
  RefreshCw,
  Sliders,
  History,
  PieChart as PieChartIcon,
  Search,
  ArrowUpRight,
  ArrowDownRight,
  CheckCircle2,
  Calendar,
  Compass,
  ArrowRight,
  Wallet,
  Sparkles,
  Newspaper,
  Plus,
  Bot,
} from "lucide-react";
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  BarChart,
  Bar,
  Legend,
} from "recharts";

interface UserSettings {
  min_sharpe: number;
  min_alloc: number;
  monthly_budget: number;
  views: Record<string, number>;
  confidence: Record<string, number>;
}

interface HoldingItem {
  ticker: string;
  units: number;
  avg_cost: number;
  current_price: number;
  market_value: number;
  total_cost: number;
  unrealized_pnl: number;
  unrealized_pnl_pct: number;
  allocated: number;
}

interface PortfolioData {
  user: {
    id: number;
    email: string;
    name: string;
    settings: UserSettings;
  };
  portfolio_value: number;
  expected_annual_return: number;
  total_volatility: number;
  sharpe_ratio: number;
  holdings: HoldingItem[];
  allocations: Record<string, number>;
}

interface ForecastData {
  portfolio_value: number;
  horizon_days: number;
  expected_drift_pct: number;
  expected_terminal_value: number;
  median_terminal_value: number;
  var_dollar: number;
  var_pct: number;
  cvar_dollar: number;
  cvar_pct: number;
  prob_profit_pct: number;
  trajectory_cone: Array<{
    day: number;
    date: string;
    p5: number;
    p25: number;
    median: number;
    p75: number;
    p95: number;
  }>;
}

const PIE_COLORS = ["#38bdf8", "#818cf8", "#34d399", "#f472b6", "#fbbf24", "#a78bfa", "#2dd4bf"];

const SENTIMENT_SECTORS = [
  { id: "technology", label: "Technology" },
  { id: "financials", label: "Financials" },
  { id: "energy", label: "Energy" },
  { id: "healthcare", label: "Healthcare" },
  { id: "macroeconomics", label: "Macro" },
  { id: "corporate_events", label: "Corporate Events" },
];

export default function HomePage() {
  const router = useRouter();
  const [portfolio, setPortfolio] = useState<PortfolioData | null>(null);
  const [forecast, setForecast] = useState<ForecastData | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [searchQuery, setSearchQuery] = useState("");
  const [searchResults, setSearchResults] = useState<Array<{ ticker: string; name: string; category: string }>>([]);

  // Views & Confidence Matrix state
  const [views, setViews] = useState<Record<string, number>>({});
  const [confidence, setConfidence] = useState<Record<string, number>>({});
  const [minAlloc, setMinAlloc] = useState<number>(0.05);
  const [savingViews, setSavingViews] = useState(false);
  const [optimizationResult, setOptimizationResult] = useState<any>(null);

  // Daily Investment state
  const [investing, setInvesting] = useState(false);
  const [useGarchInvest, setUseGarchInvest] = useState(false);
  const [useArimaInvest, setUseArimaInvest] = useState(false);
  const [useSentimentInvest, setUseSentimentInvest] = useState(false);
  const [calculatingInvest, setCalculatingInvest] = useState(false);
  const [investmentCalculation, setInvestmentCalculation] = useState<any>(null);
  const [investSuccess, setInvestSuccess] = useState<string | null>(null);

  // AI Sentiment Recommendations state (toggled off until user activates)
  const [aiScannerEnabled, setAiScannerEnabled] = useState(false);
  const [scanningRecs, setScanningRecs] = useState(false);
  const [aiRecommendations, setAiRecommendations] = useState<any>(null);
  const [recLookbackDays, setRecLookbackDays] = useState(7);
  const [recTopN, setRecTopN] = useState(7);
  const [recCategories, setRecCategories] = useState<string[]>([
    "technology",
    "financials",
    "macroeconomics",
  ]);
  const [recError, setRecError] = useState<string | null>(null);

  const [notification, setNotification] = useState<string | null>(null);

  const showNotification = (msg: string) => {
    setNotification(msg);
    setTimeout(() => setNotification(null), 4000);
  };

  // Fetch portfolio
  const fetchPortfolio = useCallback(async () => {
    try {
      const res = await fetch("/api/portfolio");
      if (!res.ok) throw new Error("Failed to load portfolio");
      const data: PortfolioData = await res.json();
      setPortfolio(data);
      if (data.user?.settings) {
        setViews(data.user.settings.views || {});
        setConfidence(data.user.settings.confidence || {});
        setMinAlloc(data.user.settings.min_alloc || 0.05);
      }
    } catch (err) {
      console.error(err);
    }
  }, []);

  // Fetch forecast
  const fetchForecast = useCallback(async () => {
    try {
      const res = await fetch("/api/portfolio/forecast?horizon_days=100&sims=300");
      if (!res.ok) return;
      const data: ForecastData = await res.json();
      setForecast(data);
    } catch (err) {
      console.error(err);
    }
  }, []);

  useEffect(() => {
    const init = async () => {
      setLoading(true);
      await fetchPortfolio();
      await fetchForecast();
      setLoading(false);
    };
    init();
  }, [fetchPortfolio, fetchForecast]);

  // Live search as user types
  useEffect(() => {
    if (!searchQuery.trim()) {
      setSearchResults([]);
      return;
    }
    const timer = setTimeout(async () => {
      try {
        const res = await fetch(`/api/etfs/search?q=${encodeURIComponent(searchQuery)}`);
        if (res.ok) {
          const list = await res.json();
          setSearchResults(list.slice(0, 6));
        }
      } catch (err) {
        console.error(err);
      }
    }, 250);
    return () => clearTimeout(timer);
  }, [searchQuery]);

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (searchQuery.trim()) {
      router.push(`/etfs/${searchQuery.trim().toUpperCase()}`);
    }
  };

  // Save Views & Re-optimize Black-Litterman MVO
  const handleSaveViews = async () => {
    setSavingViews(true);
    try {
      const res = await fetch("/api/portfolio/views", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          views,
          confidence,
          min_alloc: minAlloc,
        }),
      });
      if (!res.ok) throw new Error("Optimization failed");
      const data = await res.json();
      setOptimizationResult(data);
      showNotification("Black-Litterman model updated with subjective views and confidence levels!");
      await fetchPortfolio();
      await fetchForecast();
    } catch (err: any) {
      alert(err.message || "Error updating views");
    } finally {
      setSavingViews(false);
    }
  };

  const toggleRecCategory = (catId: string) => {
    setRecCategories((prev) =>
      prev.includes(catId) ? prev.filter((c) => c !== catId) : [...prev, catId]
    );
  };

  // Scan AI Ticker Recommendations using server/sentiment.py
  const handleScanRecommendations = async (forceRefresh = false) => {
    setScanningRecs(true);
    setRecError(null);
    try {
      const res = await fetch("/api/portfolio/recommendations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          lookback_days: recLookbackDays,
          top_n: recTopN,
          min_sentiment: 0.2,
          min_articles: 3,
          categories: recCategories.length > 0 ? recCategories : null,
          force_refresh: forceRefresh,
        }),
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "AI sentiment scan failed");
      }
      const data = await res.json();
      setAiRecommendations(data);
      showNotification(`AI discovered ${data.selected_tickers?.length || 0} bullish ticker opportunities!`);
    } catch (err: any) {
      console.error(err);
      setRecError(err.message || "Failed to fetch AI sentiment recommendations");
    } finally {
      setScanningRecs(false);
    }
  };

  // Apply AI recommendations into user's Black-Litterman views & persist via /api/portfolio/views
  const handleApplyAiToViews = async (assetsToApply: Array<{ ticker: string; suggested_view: number; suggested_confidence: number }>) => {
    const mergedViews = { ...views };
    const mergedConf = { ...confidence };
    for (const a of assetsToApply) {
      mergedViews[a.ticker] = a.suggested_view;
      mergedConf[a.ticker] = a.suggested_confidence;
    }
    setViews(mergedViews);
    setConfidence(mergedConf);
    setSavingViews(true);
    try {
      const res = await fetch("/api/portfolio/views", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          views: mergedViews,
          confidence: mergedConf,
          min_alloc: minAlloc,
        }),
      });
      if (!res.ok) throw new Error("Failed to apply AI picks into Black-Litterman MVO");
      const data = await res.json();
      setOptimizationResult(data);
      showNotification(`Integrated ${assetsToApply.length} AI sentiment pick(s) into Black-Litterman MVO!`);
      await fetchPortfolio();
    } catch (err: any) {
      alert(err.message || "Error integrating AI views");
    } finally {
      setSavingViews(false);
    }
  };

  // Calculate investment allocation without executing
  const handleCalculateInvestment = async () => {
    setCalculatingInvest(true);
    try {
      const payload: Record<string, any> = {
        use_garch: useGarchInvest,
        use_arima: useArimaInvest,
      };
      if (useSentimentInvest) {
        payload.use_sentiment = true;
        payload.sentiment_lookback_days = recLookbackDays;
        payload.sentiment_top_n = recTopN;
        if (recCategories.length > 0) {
          payload.sentiment_categories = recCategories;
        }
      }

      const res = await fetch("/api/portfolio/calculate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Investment calculation failed");
      }
      const data = await res.json();
      setInvestmentCalculation(data);
      if (data.sentiment_report) {
        setAiRecommendations(data.sentiment_report);
      }
      showNotification(
        `Investment allocation calculated using ${
          useArimaInvest ? "ARIMA(1,0,1)" : "historical"
        } expected returns${useSentimentInvest ? " + AI Sentiment Picks" : ""}!`
      );
    } catch (err: any) {
      alert(err.message || "Calculation failed");
    } finally {
      setCalculatingInvest(false);
    }
  };

  // Execute daily investment using user's monthly budget
  const handleDailyInvestment = async () => {
    setInvesting(true);
    setInvestSuccess(null);
    try {
      const payload: Record<string, any> = {
        use_garch: useGarchInvest,
        use_arima: useArimaInvest,
      };
      if (useSentimentInvest) {
        payload.use_sentiment = true;
        payload.sentiment_lookback_days = recLookbackDays;
        payload.sentiment_top_n = recTopN;
        if (recCategories.length > 0) {
          payload.sentiment_categories = recCategories;
        }
      }

      const res = await fetch("/api/portfolio/invest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Investment failed");
      }
      const result = await res.json();
      const tags: string[] = [];
      if (result.use_garch) tags.push("GARCH Cov");
      if (result.use_arima) tags.push("ARIMA Returns");
      if (result.use_sentiment) tags.push("AI Sentiment Picks");
      const tagStr = tags.length > 0 ? ` (${tags.join(" + ")})` : "";
      setInvestSuccess(
        `Invested $${result.invested_today} across ${result.executed_transactions?.length || 0} assets!${tagStr}`
      );
      showNotification("Daily investment executed based on Black-Litterman MVO allocation!");
      await fetchPortfolio();
      await fetchForecast();
    } catch (err: any) {
      alert(err.message || "Investment execution error");
    } finally {
      setInvesting(false);
    }
  };

  return (
    <div className="flex flex-col min-h-screen bg-slate-950 text-slate-100 font-sans">
      {/* Toast Notification */}
      {notification && (
        <div className="fixed top-4 right-4 z-50 bg-emerald-600/90 border border-emerald-400 text-white px-5 py-3 rounded-lg shadow-2xl backdrop-blur-md flex items-center gap-3 animate-fade-in text-sm font-medium">
          <CheckCircle2 className="w-5 h-5 text-emerald-200 shrink-0" />
          <span>{notification}</span>
        </div>
      )}

      {/* Top Navigation Bar */}
      <header className="border-b border-slate-800/80 bg-slate-900/60 backdrop-blur-xl sticky top-0 z-40 px-6 py-4">
        <div className="max-w-7xl mx-auto flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-lg bg-gradient-to-tr from-cyan-500 to-indigo-600 flex items-center justify-center font-bold text-lg tracking-wider shadow-lg shadow-cyan-500/20">
              AQ
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-xl font-bold tracking-tight text-white">ALPHA QUANT</span>
                <span className="text-xs px-2 py-0.5 rounded-full bg-cyan-950 text-cyan-400 border border-cyan-800/50 font-mono">
                  PORTFOLIO TRACKER
                </span>
              </div>
              <p className="text-xs text-slate-400 font-mono">
                Modern Portfolio Theory • Monte Carlo Forecast • Black-Litterman
              </p>
            </div>
          </div>

          {/* ETF Search Bar */}
          <div className="relative flex-1 max-w-md">
            <form onSubmit={handleSearchSubmit} className="relative">
              <Search className="absolute left-3.5 top-3 w-4 h-4 text-slate-400" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search ETF or Stock (e.g. SPY, QQQ, VTI, TLT)..."
                className="w-full pl-10 pr-4 py-2 rounded-xl bg-slate-950/80 border border-slate-700/80 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-cyan-500 focus:ring-1 focus:ring-cyan-500 font-mono transition"
              />
            </form>

            {/* Search Dropdown Suggestions */}
            {searchResults.length > 0 && (
              <div className="absolute top-12 left-0 right-0 z-50 bg-slate-900 border border-slate-700 rounded-xl shadow-2xl overflow-hidden">
                {searchResults.map((item) => (
                  <Link
                    key={item.ticker}
                    href={`/etfs/${item.ticker}`}
                    onClick={() => setSearchResults([])}
                    className="flex items-center justify-between px-4 py-2.5 hover:bg-slate-800/80 transition border-b border-slate-800/50 last:border-0"
                  >
                    <div>
                      <span className="font-bold font-mono text-cyan-300 text-sm mr-2">{item.ticker}</span>
                      <span className="text-xs text-slate-300">{item.name}</span>
                    </div>
                    <span className="text-[10px] text-slate-400 bg-slate-950 px-2 py-0.5 rounded font-mono">
                      {item.category}
                    </span>
                  </Link>
                ))}
              </div>
            )}
          </div>

          {/* Links */}
          <div className="flex items-center gap-3">
            <Link
              href="/agent"
              className="flex items-center gap-1.5 px-4 py-2 rounded-lg bg-cyan-600/20 hover:bg-cyan-600/30 border border-cyan-500/40 text-cyan-300 text-xs font-semibold transition"
            >
              <Bot className="w-4 h-4" />
              AI Agent
            </Link>
            <Link
              href="/backtest"
              className="flex items-center gap-1.5 px-4 py-2 rounded-lg bg-indigo-600/20 hover:bg-indigo-600/30 border border-indigo-500/40 text-indigo-300 text-xs font-semibold transition"
            >
              <Compass className="w-4 h-4" />
              Backtesting Studio
            </Link>
          </div>
        </div>
      </header>

      {/* Main Dashboard Body */}
      <main className="max-w-7xl mx-auto w-full px-6 py-6 flex-1 flex flex-col gap-6">
        {/* Core Portfolio Valuation Bar */}
        <section className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div className="p-5 rounded-2xl bg-slate-900/70 border border-slate-800/80 shadow-sm flex flex-col justify-between">
            <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider flex items-center gap-2">
              <DollarSign className="w-4 h-4 text-cyan-400" />
              Portfolio Value
            </span>
            <div className="mt-3 text-3xl font-bold font-mono text-white">
              ${portfolio ? portfolio.portfolio_value.toLocaleString("en-US", { minimumFractionDigits: 2 }) : "..."}
            </div>
            <div className="mt-2 text-xs text-slate-400 font-mono">
              Calculated via live % allocation × yfinance price
            </div>
          </div>

          <div className="p-5 rounded-2xl bg-slate-900/70 border border-slate-800/80 shadow-sm flex flex-col justify-between">
            <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider flex items-center gap-2">
              <TrendingUp className="w-4 h-4 text-emerald-400" />
              Expected Annual Return
            </span>
            <div className="mt-3 text-3xl font-bold font-mono text-emerald-400">
              {portfolio ? `${(portfolio.expected_annual_return * 100).toFixed(2)}%` : "..."}
            </div>
            <div className="mt-2 text-xs text-slate-400 font-mono">
              Sharpe Ratio: {portfolio ? portfolio.sharpe_ratio.toFixed(2) : "0.00"}
            </div>
          </div>

          <div className="p-5 rounded-2xl bg-slate-900/70 border border-slate-800/80 shadow-sm flex flex-col justify-between">
            <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider flex items-center gap-2">
              <Activity className="w-4 h-4 text-amber-400" />
              Total Volatility
            </span>
            <div className="mt-3 text-3xl font-bold font-mono text-amber-300">
              {portfolio ? `${(portfolio.total_volatility * 100).toFixed(2)}%` : "..."}
            </div>
            <div className="mt-2 text-xs text-slate-400 font-mono">
              Annualized standard deviation
            </div>
          </div>

          <div className="p-5 rounded-2xl bg-slate-900/70 border border-slate-800/80 shadow-sm flex flex-col justify-between">
            <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider flex items-center gap-2">
              <Wallet className="w-4 h-4 text-indigo-400" />
              Monthly Budget
            </span>
            <div className="mt-3 text-3xl font-bold font-mono text-indigo-300">
              ${portfolio?.user?.settings?.monthly_budget ? portfolio.user.settings.monthly_budget.toLocaleString() : "5,000"}
            </div>
            <div className="mt-2 text-xs text-slate-400 font-mono flex items-center justify-between">
              <span>Daily Rate: ~${portfolio ? Math.round(portfolio.user.settings.monthly_budget / 21) : 238}/day</span>
            </div>
          </div>
        </section>

        {/* Expected Drift with Monte Carlo Simulation */}
        <section className="p-6 rounded-2xl bg-slate-900/80 border border-slate-800 shadow-md flex flex-col gap-5">
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div>
              <h2 className="text-lg font-bold text-white flex items-center gap-2">
                <Activity className="w-5 h-5 text-cyan-400" />
                Expected Drift with Monte Carlo Simulation
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Forecast of portfolio trajectory using correlated Geometric Brownian Motion (<code className="text-cyan-300">mc.py</code>).
              </p>
            </div>

            {forecast && (
              <div className="flex items-center gap-4 text-xs font-mono">
                <div className="px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-800">
                  <span className="text-slate-400">Expected Drift: </span>
                  <span className="text-cyan-300 font-bold">
                    {forecast.expected_drift_pct >= 0 ? "+" : ""}{forecast.expected_drift_pct.toFixed(2)}%
                  </span>
                </div>
                <div className="px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-800">
                  <span className="text-slate-400">Exp Terminal Value: </span>
                  <span className="text-emerald-400 font-bold">
                    ${forecast.expected_terminal_value.toLocaleString("en-US", { minimumFractionDigits: 0 })}
                  </span>
                </div>
                <div className="px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-800">
                  <span className="text-slate-400">VaR (95%): </span>
                  <span className="text-rose-400 font-bold">
                    -${forecast.var_dollar.toLocaleString("en-US", { minimumFractionDigits: 0 })} (-{forecast.var_pct}%)
                  </span>
                </div>
              </div>
            )}
          </div>

          {/* Cone of Uncertainty Chart */}
          <div className="h-80 w-full mt-2">
            {forecast && forecast.trajectory_cone.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={forecast.trajectory_cone} margin={{ top: 10, right: 30, left: 10, bottom: 0 }}>
                  <defs>
                    <linearGradient id="coneGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#06b6d4" stopOpacity={0.35} />
                      <stop offset="95%" stopColor="#06b6d4" stopOpacity={0.05} />
                    </linearGradient>
                  </defs>
                  <XAxis dataKey="date" stroke="#64748b" tick={{ fontSize: 11 }} />
                  <YAxis
                    stroke="#64748b"
                    domain={["auto", "auto"]}
                    tickFormatter={(v) => `$${(v / 1000).toFixed(0)}k`}
                    tick={{ fontSize: 11 }}
                  />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", borderRadius: "0.5rem" }}
                    formatter={(val: any, name: any) => [
                      typeof val === "number" ? `$${val.toLocaleString("en-US", { minimumFractionDigits: 2 })}` : String(val),
                      String(name || ""),
                    ]}
                  />
                  <Area type="monotone" dataKey="p95" stroke="#38bdf8" strokeDasharray="3 3" fill="url(#coneGrad)" name="95th %ile (Bull Tail)" />
                  <Area type="monotone" dataKey="p75" stroke="#60a5fa" strokeDasharray="2 2" fill="none" name="75th %ile" />
                  <Area type="monotone" dataKey="median" stroke="#ffffff" strokeWidth={2.5} fill="none" name="Median Forecast" />
                  <Area type="monotone" dataKey="p25" stroke="#818cf8" strokeDasharray="2 2" fill="none" name="25th %ile" />
                  <Area type="monotone" dataKey="p5" stroke="#f43f5e" strokeDasharray="3 3" fill="none" name="5th %ile (VaR Tail)" />
                </AreaChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-slate-500">
                Loading forecast simulation...
              </div>
            )}
          </div>
        </section>

        {/* Two-Column Layout: Black-Litterman Integration & Daily Investments */}
        <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Black-Litterman Integration into MVO */}
          <div className="p-6 rounded-2xl bg-slate-900/80 border border-slate-800 shadow-md flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between mb-2">
                <h3 className="text-base font-bold text-white flex items-center gap-2">
                  <Sliders className="w-5 h-5 text-indigo-400" />
                  Black-Litterman Subjective Views & Confidence
                </h3>
                <span className="text-[10px] px-2 py-0.5 rounded bg-indigo-950 text-indigo-300 font-mono border border-indigo-800">
                  Bayesian MVO
                </span>
              </div>
              <p className="text-xs text-slate-400 mb-4">
                Insert expected return views and confidence levels for ETFs to blend with market equilibrium priors (<code className="text-indigo-300">bl.py</code>).
              </p>

              <div className="flex flex-col gap-3.5 max-h-72 overflow-y-auto pr-1">
                {Object.keys(views).map((ticker) => (
                  <div key={ticker} className="p-3 rounded-xl bg-slate-950 border border-slate-800 flex flex-col gap-2">
                    <div className="flex items-center justify-between">
                      <span className="font-bold font-mono text-sm text-cyan-300">{ticker}</span>
                      <span className="text-xs font-mono text-slate-400">
                        View: <b className="text-white">{(views[ticker] * 100).toFixed(1)}%</b> • Conf:{" "}
                        <b className="text-indigo-300">{((confidence[ticker] || 0.75) * 100).toFixed(0)}%</b>
                      </span>
                    </div>

                    <div className="grid grid-cols-2 gap-4">
                      <div>
                        <div className="text-[10px] text-slate-400 mb-1">Return View:</div>
                        <input
                          type="range"
                          min="-0.05"
                          max="0.35"
                          step="0.01"
                          value={views[ticker]}
                          onChange={(e) =>
                            setViews({ ...views, [ticker]: parseFloat(e.target.value) })
                          }
                          className="w-full accent-cyan-400 cursor-pointer"
                        />
                      </div>
                      <div>
                        <div className="text-[10px] text-slate-400 mb-1">Confidence:</div>
                        <input
                          type="range"
                          min="0.10"
                          max="0.99"
                          step="0.05"
                          value={confidence[ticker] || 0.75}
                          onChange={(e) =>
                            setConfidence({ ...confidence, [ticker]: parseFloat(e.target.value) })
                          }
                          className="w-full accent-indigo-400 cursor-pointer"
                        />
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="mt-5 pt-4 border-t border-slate-800 flex items-center justify-between">
              <div className="flex items-center gap-2 text-xs font-mono text-slate-400">
                <span>Min Alloc:</span>
                <input
                  type="number"
                  min="0.01"
                  max="0.20"
                  step="0.01"
                  value={minAlloc}
                  onChange={(e) => setMinAlloc(parseFloat(e.target.value))}
                  className="w-16 px-2 py-1 rounded bg-slate-950 border border-slate-800 text-white font-mono text-xs"
                />
              </div>

              <button
                onClick={handleSaveViews}
                disabled={savingViews}
                className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-bold transition shadow-lg shadow-indigo-600/30 cursor-pointer"
              >
                {savingViews ? "Optimizing MVO..." : "Integrate Views into MVO"}
              </button>
            </div>
          </div>

          {/* Daily Investment Execution & Current Allocations */}
          <div className="p-6 rounded-2xl bg-slate-900/80 border border-slate-800 shadow-md flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between mb-2">
                <h3 className="text-base font-bold text-white flex items-center gap-2">
                  <Wallet className="w-5 h-5 text-emerald-400" />
                  Daily Investment Execution
                </h3>
                <span className="text-[10px] px-2 py-0.5 rounded bg-emerald-950 text-emerald-300 font-mono border border-emerald-800">
                  Simulated Bank
                </span>
              </div>
              <p className="text-xs text-slate-400 mb-4">
                Investments are made daily using optimal MVO & Black-Litterman allocations and your monthly budget ($
                {portfolio?.user?.settings?.monthly_budget || 5000}).
              </p>

              {investSuccess && (
                <div className="p-3 mb-4 rounded-xl bg-emerald-950/80 border border-emerald-800 text-emerald-300 text-xs flex items-center gap-2">
                  <CheckCircle2 className="w-4 h-4 shrink-0" />
                  <span>{investSuccess}</span>
                </div>
              )}

              {/* Holdings breakdown table */}
              <div className="overflow-x-auto max-h-56">
                <table className="w-full text-left text-xs font-mono">
                  <thead className="bg-slate-950 text-slate-400 uppercase text-[10px] border-b border-slate-800">
                    <tr>
                      <th className="py-2 px-3">ETF</th>
                      <th className="py-2 px-3">Units</th>
                      <th className="py-2 px-3">Price</th>
                      <th className="py-2 px-3">Market Value</th>
                      <th className="py-2 px-3">Alloc %</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {portfolio?.holdings.map((h) => (
                      <tr key={h.ticker} className="hover:bg-slate-800/30">
                        <td className="py-2.5 px-3 font-bold text-white">
                          <Link href={`/etfs/${h.ticker}`} className="hover:text-cyan-400 transition">
                            {h.ticker}
                          </Link>
                        </td>
                        <td className="py-2.5 px-3">{h.units.toFixed(2)}</td>
                        <td className="py-2.5 px-3">${h.current_price.toFixed(2)}</td>
                        <td className="py-2.5 px-3 font-bold text-cyan-300">${h.market_value.toLocaleString()}</td>
                        <td className="py-2.5 px-3">
                          <span className="px-2 py-0.5 rounded bg-slate-950 text-slate-300 border border-slate-800">
                            {(h.allocated * 100).toFixed(1)}%
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

              {/* Investment Calculation Breakdown Display */}
              {investmentCalculation && (
                <div className="mt-4 p-4 rounded-xl bg-slate-950/80 border border-slate-800 text-xs font-mono animate-fade-in">
                  <div className="flex items-center justify-between mb-3 border-b border-slate-800 pb-2 flex-wrap gap-2">
                    <span className="font-bold text-white uppercase flex items-center gap-2">
                      <TrendingUp className="w-4 h-4 text-amber-400" />
                      Investment Calculation ({investmentCalculation.use_arima ? "ARIMA(1,0,1)" : "Historical"}
                      {investmentCalculation.use_sentiment ? " + AI Sentiment" : ""} • Budget: ${investmentCalculation.budget})
                    </span>
                    <div className="flex items-center gap-3 text-[11px]">
                      <span className="text-slate-400">
                        Exp Return: <b className="text-emerald-400">{(investmentCalculation.expected_annual_return * 100).toFixed(1)}%</b>
                      </span>
                      <span className="text-slate-400">
                        Sharpe: <b className="text-indigo-300">{investmentCalculation.sharpe_ratio.toFixed(2)}</b>
                      </span>
                    </div>
                  </div>

                  <div className="overflow-x-auto max-h-48">
                    <table className="w-full text-left text-[11px]">
                      <thead className="text-slate-400 uppercase text-[9px] border-b border-slate-800">
                        <tr>
                          <th className="py-1.5 px-2">Ticker</th>
                          <th className="py-1.5 px-2">Price</th>
                          <th className="py-1.5 px-2">Weight</th>
                          <th className="py-1.5 px-2">Target $</th>
                          <th className="py-1.5 px-2">Shares</th>
                          <th className="py-1.5 px-2">Proj Return</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/40">
                        {investmentCalculation.allocations.map((a: any) => (
                          <tr key={a.ticker} className="hover:bg-slate-900/40">
                            <td className="py-1.5 px-2 font-bold text-white">
                              <Link href={`/etfs/${a.ticker}`} className="hover:text-cyan-400 transition">
                                {a.ticker}
                              </Link>
                              {a.ai_recommended && (
                                <span className="ml-1.5 px-1 py-0.2 rounded bg-emerald-950 text-emerald-300 text-[8px] border border-emerald-800">
                                  AI PICK
                                </span>
                              )}
                            </td>
                            <td className="py-1.5 px-2">${a.current_price.toFixed(2)}</td>
                            <td className="py-1.5 px-2 font-bold text-cyan-300">{(a.allocated_weight * 100).toFixed(1)}%</td>
                            <td className="py-1.5 px-2">${a.allocated_dollar.toFixed(2)}</td>
                            <td className="py-1.5 px-2 text-slate-300">{a.shares_to_buy.toFixed(3)}</td>
                            <td className="py-1.5 px-2 font-bold text-amber-400">
                              {(a.projected_return * 100).toFixed(1)}%
                              {investmentCalculation.use_arima && (
                                <span className="ml-1 px-1 py-0.2 rounded bg-amber-950 text-amber-300 text-[8px] border border-amber-800">
                                  ARIMA
                                </span>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

            <div className="mt-5 pt-4 border-t border-slate-800 flex flex-col gap-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 flex-wrap">
                  <button
                    type="button"
                    onClick={() => setUseSentimentInvest(!useSentimentInvest)}
                    className={`px-2.5 py-1 rounded text-[11px] font-mono font-bold transition border cursor-pointer ${
                      useSentimentInvest
                        ? "bg-emerald-950 text-emerald-300 border-emerald-700 shadow-sm"
                        : "bg-slate-950 text-slate-400 border-slate-800 hover:text-white"
                    }`}
                  >
                    {useSentimentInvest ? "✓ AI Sentiment Picks" : "+ AI Sentiment Picks"}
                  </button>
                  <button
                    type="button"
                    onClick={() => setUseArimaInvest(!useArimaInvest)}
                    className={`px-2.5 py-1 rounded text-[11px] font-mono font-bold transition border cursor-pointer ${
                      useArimaInvest
                        ? "bg-amber-950 text-amber-300 border-amber-700 shadow-sm"
                        : "bg-slate-950 text-slate-400 border-slate-800 hover:text-white"
                    }`}
                  >
                    {useArimaInvest ? "✓ ARIMA(1,0,1) Returns" : "+ Use ARIMA Returns"}
                  </button>
                  <button
                    type="button"
                    onClick={() => setUseGarchInvest(!useGarchInvest)}
                    className={`px-2.5 py-1 rounded text-[11px] font-mono font-bold transition border cursor-pointer ${
                      useGarchInvest
                        ? "bg-cyan-950 text-cyan-300 border-cyan-700 shadow-sm"
                        : "bg-slate-950 text-slate-400 border-slate-800 hover:text-white"
                    }`}
                  >
                    {useGarchInvest ? "✓ GARCH(1,1) Active" : "+ Use GARCH Cov"}
                  </button>
                  <span className="text-xs text-slate-400 font-mono">
                    Rate: ~${portfolio ? Math.round(portfolio.user.settings.monthly_budget / 21) : 238} / day
                  </span>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    onClick={handleCalculateInvestment}
                    disabled={calculatingInvest}
                    className="px-3.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-bold transition border border-slate-700 cursor-pointer"
                  >
                    {calculatingInvest ? "Calculating..." : "Calculate Allocation"}
                  </button>
                  <button
                    onClick={handleDailyInvestment}
                    disabled={investing}
                    className="px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-bold transition shadow-lg shadow-emerald-600/30 cursor-pointer"
                  >
                    {investing ? "Investing..." : "Execute Today's Investment"}
                  </button>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* AI Ticker Recommendations Panel (sentiment.py - Toggleable) */}
        <section className="p-6 rounded-2xl bg-slate-900/80 border border-slate-800 shadow-md flex flex-col gap-4">
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
            <div>
              <h2 className="text-base font-bold text-white flex items-center gap-2">
                <Sparkles className="w-5 h-5 text-emerald-400" />
                AI Opportunity Scanner &amp; Ticker Recommendations
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Discover bullish stock opportunities from market news using AI sentiment analysis (<code className="text-emerald-300">sentiment.py</code>) and feed them into your Black-Litterman portfolio.
              </p>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setAiScannerEnabled(!aiScannerEnabled)}
                className={`px-3.5 py-2 rounded-xl text-xs font-bold transition flex items-center gap-1.5 cursor-pointer border ${
                  aiScannerEnabled
                    ? "bg-emerald-500 hover:bg-emerald-400 text-slate-950 border-emerald-400 shadow-lg shadow-emerald-500/20"
                    : "bg-slate-950 hover:bg-slate-800 text-slate-300 border-slate-700"
                }`}
              >
                <Sparkles className="w-3.5 h-3.5" />
                {aiScannerEnabled ? "AI Scanner Enabled" : "Enable AI Ticker Scanner"}
              </button>
            </div>
          </div>

          {aiScannerEnabled && (
            <div className="flex flex-col gap-4 pt-3 border-t border-slate-800 animate-fade-in">
              <div className="flex flex-wrap items-center justify-between gap-3 text-xs font-mono">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-[11px] text-slate-400 mr-1">Sectors:</span>
                  {SENTIMENT_SECTORS.map((cat) => (
                    <button
                      key={cat.id}
                      type="button"
                      onClick={() => toggleRecCategory(cat.id)}
                      className={`px-2.5 py-1 rounded-lg text-[11px] border transition cursor-pointer ${
                        recCategories.includes(cat.id)
                          ? "bg-emerald-950 text-emerald-300 border-emerald-700"
                          : "bg-slate-950 text-slate-400 border-slate-800 hover:text-white"
                      }`}
                    >
                      {cat.label}
                    </button>
                  ))}
                  <button
                    type="button"
                    onClick={() => setRecCategories([])}
                    className={`px-2.5 py-1 rounded-lg text-[11px] border transition cursor-pointer ${
                      recCategories.length === 0
                        ? "bg-emerald-600 text-white border-emerald-400"
                        : "bg-slate-950 text-slate-400 border-slate-800 hover:text-white"
                    }`}
                  >
                    All Sectors
                  </button>
                </div>

                <div className="flex items-center gap-2">
                  <select
                    value={recLookbackDays}
                    onChange={(e) => setRecLookbackDays(parseInt(e.target.value, 10))}
                    className="px-2.5 py-1.5 rounded-lg bg-slate-950 border border-slate-800 text-white text-xs"
                  >
                    <option value={3}>3d Window</option>
                    <option value={7}>7d Window</option>
                    <option value={14}>14d Window</option>
                  </select>
                  <select
                    value={recTopN}
                    onChange={(e) => setRecTopN(parseInt(e.target.value, 10))}
                    className="px-2.5 py-1.5 rounded-lg bg-slate-950 border border-slate-800 text-white text-xs"
                  >
                    <option value={5}>Top 5</option>
                    <option value={7}>Top 7</option>
                    <option value={10}>Top 10</option>
                  </select>
                  <button
                    type="button"
                    onClick={() => handleScanRecommendations(false)}
                    disabled={scanningRecs}
                    className="px-4 py-1.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white text-xs font-bold transition flex items-center gap-1.5 cursor-pointer shadow-lg shadow-emerald-600/20"
                  >
                    <Newspaper className={`w-3.5 h-3.5 ${scanningRecs ? "animate-pulse" : ""}`} />
                    {scanningRecs ? "Scanning Market News..." : "Scan AI Stock Picks"}
                  </button>
                </div>
              </div>

              {recError && (
                <div className="p-3 rounded-xl bg-rose-950/70 border border-rose-800 text-rose-300 text-xs font-mono">
                  {recError}
                </div>
              )}

              {aiRecommendations && (
                <div className="flex flex-col gap-3 p-4 rounded-xl bg-slate-950/80 border border-slate-800 text-xs font-mono">
                  <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-slate-800">
                    <span className="text-slate-300">
                      Analyzed <b className="text-emerald-300">{aiRecommendations.headlines_processed}</b> headlines ({aiRecommendations.start_date} → {aiRecommendations.end_date}) • Discovered <b className="text-cyan-300">{aiRecommendations.tickers_discovered}</b> tickers
                    </span>
                    {aiRecommendations.selected_assets?.length > 0 && (
                      <button
                        type="button"
                        onClick={() => handleApplyAiToViews(aiRecommendations.selected_assets)}
                        disabled={savingViews}
                        className="px-3 py-1 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-[11px] font-bold transition flex items-center gap-1 cursor-pointer"
                      >
                        <Plus className="w-3 h-3" />
                        Apply All Picks to Black-Litterman Views
                      </button>
                    )}
                  </div>

                  {aiRecommendations.selected_assets?.length > 0 ? (
                    <div className="overflow-x-auto max-h-64">
                      <table className="w-full text-left text-xs">
                        <thead className="text-slate-400 uppercase text-[10px] border-b border-slate-800">
                          <tr>
                            <th className="py-2 px-2.5">Ticker</th>
                            <th className="py-2 px-2.5">Company</th>
                            <th className="py-2 px-2.5">Price</th>
                            <th className="py-2 px-2.5">Sentiment</th>
                            <th className="py-2 px-2.5">Bullish %</th>
                            <th className="py-2 px-2.5">Confidence</th>
                            <th className="py-2 px-2.5">Mentions</th>
                            <th className="py-2 px-2.5">Suggested View</th>
                            <th className="py-2 px-2.5 text-right">Action</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-800/60">
                          {aiRecommendations.selected_assets.map((item: any) => (
                            <tr key={item.ticker} className="hover:bg-slate-900/50">
                              <td className="py-2 px-2.5 font-bold text-emerald-300">
                                <Link href={`/etfs/${item.ticker}`} className="hover:underline">
                                  {item.ticker}
                                </Link>
                              </td>
                              <td className="py-2 px-2.5 text-slate-300">{item.company_name}</td>
                              <td className="py-2 px-2.5 text-white">
                                {item.current_price != null ? `$${item.current_price.toFixed(2)}` : "N/A"}
                              </td>
                              <td className="py-2 px-2.5 font-bold text-emerald-400">
                                +{item.sentiment.toFixed(2)}
                              </td>
                              <td className="py-2 px-2.5 text-cyan-300">
                                {(item.bullish_ratio * 100).toFixed(0)}%
                              </td>
                              <td className="py-2 px-2.5 text-indigo-300">
                                {(item.avg_confidence * 100).toFixed(0)}%
                              </td>
                              <td className="py-2 px-2.5 text-slate-400">{item.news_volume}</td>
                              <td className="py-2 px-2.5 font-bold text-white">
                                +{(item.suggested_view * 100).toFixed(1)}%
                              </td>
                              <td className="py-2 px-2.5 text-right">
                                <button
                                  type="button"
                                  onClick={() => handleApplyAiToViews([item])}
                                  className="px-2 py-1 rounded bg-slate-800 hover:bg-indigo-600 text-slate-200 hover:text-white text-[10px] font-bold transition cursor-pointer"
                                >
                                  + Add to Views
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : (
                    <div className="py-4 text-center text-slate-400">
                      No tickers met the minimum sentiment threshold for this scan window. Try expanding sectors or lookback window.
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
