"use client";

import React, { useState, useEffect, useCallback } from "react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import {
  ArrowLeft,
  TrendingUp,
  TrendingDown,
  DollarSign,
  Activity,
  Layers,
  RefreshCw,
  Search,
  Calendar,
  AlertTriangle,
  CheckCircle2,
  ShieldAlert,
} from "lucide-react";
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
} from "recharts";

interface ETFDetails {
  ticker: string;
  name: string;
  category: string;
  current_price: number;
  change_1d: number;
  change_1d_pct: number;
  range_selected: string;
  period_high: number;
  period_low: number;
  total_period_return_pct: number;
  factors: {
    annualized_volatility_pct: number;
    sharpe_ratio: number;
    cagr_pct: number;
    max_drawdown_pct: number;
    sma_50: number;
    sma_200: number;
    above_sma_50: boolean;
    above_sma_200: boolean;
  };
  historical_prices: Array<{
    date: string;
    price: number;
  }>;
  monte_carlo_prediction: {
    horizon_days: number;
    simulations: number;
    expected_terminal_price: number;
    median_terminal_price: number;
    drift_pct: number;
    var_95_dollar: number;
    cvar_95_dollar: number;
    forecast_cone: Array<{
      day: number;
      date: string;
      p5: number;
      p25: number;
      median: number;
      p75: number;
      p95: number;
    }>;
  };
}

export default function ETFDetailPage() {
  const params = useParams();
  const router = useRouter();
  const ticker = (typeof params.ticker === "string" ? params.ticker : "SPY").toUpperCase();

  const [range, setRange] = useState<"1m" | "3m" | "6m" | "1y" | "5y">("1y");
  const [data, setData] = useState<ETFDetails | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const fetchETF = useCallback(async (t: string, r: string) => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`/api/etfs/${t}?range=${r}`);
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || `Failed to fetch ETF details for ${t}`);
      }
      const json: ETFDetails = await res.json();
      setData(json);
    } catch (err: any) {
      console.error(err);
      setError(err.message || "Failed to load ETF details");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchETF(ticker, range);
  }, [ticker, range, fetchETF]);

  return (
    <div className="flex flex-col min-h-screen bg-slate-950 text-slate-100 font-sans">
      {/* Header */}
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

            <div className="flex items-center gap-3">
              <span className="text-xl font-bold font-mono text-cyan-400">{ticker}</span>
              {data && (
                <span className="text-xs text-slate-400 font-sans hidden sm:inline">
                  {data.name} • <span className="text-slate-500">{data.category}</span>
                </span>
              )}
            </div>
          </div>

          <Link
            href="/backtest"
            className="px-3.5 py-1.5 rounded-lg bg-indigo-600/20 hover:bg-indigo-600/30 border border-indigo-500/40 text-indigo-300 text-xs font-semibold transition"
          >
            Backtest this ETF
          </Link>
        </div>
      </header>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto w-full px-6 py-8 flex-1 flex flex-col gap-6">
        {loading ? (
          <div className="h-96 flex flex-col items-center justify-center text-slate-400 gap-3">
            <RefreshCw className="w-8 h-8 animate-spin text-cyan-400" />
            <p className="text-sm font-mono">Fetching market data & generating Monte Carlo forecast...</p>
          </div>
        ) : error ? (
          <div className="p-8 rounded-2xl bg-rose-950/40 border border-rose-800 text-center">
            <AlertTriangle className="w-10 h-10 text-rose-400 mx-auto mb-3" />
            <h3 className="text-base font-bold text-white mb-1">Failed to Load {ticker}</h3>
            <p className="text-xs text-rose-300 max-w-md mx-auto mb-4">{error}</p>
            <Link
              href="/"
              className="px-4 py-2 rounded-xl bg-slate-800 text-slate-200 text-xs font-semibold hover:bg-slate-700"
            >
              Return to Search
            </Link>
          </div>
        ) : data ? (
          <>
            {/* Price Banner & Range Selector */}
            <div className="p-6 rounded-2xl bg-slate-900/80 border border-slate-800 flex flex-col md:flex-row md:items-center justify-between gap-4">
              <div>
                <div className="flex items-baseline gap-3">
                  <span className="text-4xl font-bold font-mono text-white">${data.current_price.toFixed(2)}</span>
                  <span
                    className={`flex items-center font-mono text-sm font-bold ${
                      data.change_1d >= 0 ? "text-emerald-400" : "text-rose-400"
                    }`}
                  >
                    {data.change_1d >= 0 ? <TrendingUp className="w-4 h-4 mr-1" /> : <TrendingDown className="w-4 h-4 mr-1" />}
                    {data.change_1d >= 0 ? "+" : ""}${data.change_1d.toFixed(2)} ({data.change_1d_pct >= 0 ? "+" : ""}
                    {data.change_1d_pct.toFixed(2)}%)
                  </span>
                </div>
                <div className="mt-1 text-xs text-slate-400 font-mono">
                  Range Return:{" "}
                  <b className={data.total_period_return_pct >= 0 ? "text-emerald-400" : "text-rose-400"}>
                    {data.total_period_return_pct >= 0 ? "+" : ""}{data.total_period_return_pct.toFixed(2)}%
                  </b>{" "}
                  • Low: ${data.period_low.toFixed(2)} • High: ${data.period_high.toFixed(2)}
                </div>
              </div>

              {/* Range Buttons */}
              <div className="flex items-center gap-1.5 p-1 rounded-xl bg-slate-950 border border-slate-800 text-xs font-mono">
                {(["1m", "3m", "6m", "1y", "5y"] as const).map((r) => (
                  <button
                    key={r}
                    onClick={() => setRange(r)}
                    className={`px-3 py-1.5 rounded-lg font-bold uppercase transition cursor-pointer ${
                      range === r
                        ? "bg-cyan-600 text-white shadow-md shadow-cyan-600/30"
                        : "text-slate-400 hover:text-white"
                    }`}
                  >
                    {r}
                  </button>
                ))}
              </div>
            </div>

            {/* Historical Price Chart */}
            <div className="p-6 rounded-2xl bg-slate-900/80 border border-slate-800">
              <div className="flex items-center justify-between mb-4">
                <h3 className="text-sm font-bold text-white uppercase tracking-wider">
                  Historical Price Trend ({range.toUpperCase()})
                </h3>
                <span className="text-xs text-slate-400 font-mono">
                  {data.historical_prices.length} daily closing observations
                </span>
              </div>

              <div className="h-80 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={data.historical_prices} margin={{ top: 10, right: 10, left: 10, bottom: 0 }}>
                    <defs>
                      <linearGradient id="priceGrad" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#06b6d4" stopOpacity={0.35} />
                        <stop offset="95%" stopColor="#06b6d4" stopOpacity={0.0} />
                      </linearGradient>
                    </defs>
                    <XAxis dataKey="date" stroke="#64748b" tick={{ fontSize: 11 }} />
                    <YAxis
                      stroke="#64748b"
                      domain={["auto", "auto"]}
                      tickFormatter={(v) => `$${v.toFixed(0)}`}
                      tick={{ fontSize: 11 }}
                    />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", borderRadius: "0.5rem" }}
                      formatter={(val: any, name: any) => [
                        typeof val === "number" ? `$${val.toFixed(2)}` : String(val),
                        String(name || "Price"),
                      ]}
                    />
                    <Area type="monotone" dataKey="price" stroke="#38bdf8" strokeWidth={2} fill="url(#priceGrad)" name="Close Price" />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Monte Carlo Forward Prediction ("Where it is heading") */}
            <div className="p-6 rounded-2xl bg-slate-900/80 border border-slate-800 shadow-md flex flex-col gap-5">
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                <div>
                  <h3 className="text-base font-bold text-white flex items-center gap-2">
                    <Activity className="w-5 h-5 text-indigo-400" />
                    Monte Carlo Prediction: Where {ticker} Is Heading
                  </h3>
                  <p className="text-xs text-slate-400 mt-0.5">
                    Projected 60-day price path simulation powered by <code className="text-indigo-300">mc.py</code> (
                    {data.monte_carlo_prediction.simulations} paths).
                  </p>
                </div>

                <div className="flex items-center gap-3 text-xs font-mono">
                  <div className="px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-800">
                    <span className="text-slate-400">Expected Terminal Price: </span>
                    <span className="text-emerald-400 font-bold">
                      ${data.monte_carlo_prediction.expected_terminal_price.toFixed(2)} (
                      {data.monte_carlo_prediction.drift_pct >= 0 ? "+" : ""}
                      {data.monte_carlo_prediction.drift_pct.toFixed(2)}%)
                    </span>
                  </div>
                  <div className="px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-800">
                    <span className="text-slate-400">VaR (95%): </span>
                    <span className="text-rose-400 font-bold">
                      -${data.monte_carlo_prediction.var_95_dollar.toFixed(2)}
                    </span>
                  </div>
                </div>
              </div>

              {/* Cone Chart */}
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={data.monte_carlo_prediction.forecast_cone} margin={{ top: 10, right: 20, left: 10, bottom: 0 }}>
                    <defs>
                      <linearGradient id="fcGrad" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#818cf8" stopOpacity={0.3} />
                        <stop offset="95%" stopColor="#818cf8" stopOpacity={0.05} />
                      </linearGradient>
                    </defs>
                    <XAxis dataKey="date" stroke="#64748b" tick={{ fontSize: 11 }} />
                    <YAxis
                      stroke="#64748b"
                      domain={["auto", "auto"]}
                      tickFormatter={(v) => `$${v.toFixed(0)}`}
                      tick={{ fontSize: 11 }}
                    />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", borderRadius: "0.5rem" }}
                      formatter={(val: any, name: any) => [
                        typeof val === "number" ? `$${val.toFixed(2)}` : String(val),
                        String(name || ""),
                      ]}
                    />
                    <Area type="monotone" dataKey="p95" stroke="#818cf8" strokeDasharray="3 3" fill="url(#fcGrad)" name="95th %ile Bull Path" />
                    <Area type="monotone" dataKey="p75" stroke="#a5b4fc" strokeDasharray="2 2" fill="none" name="75th %ile" />
                    <Area type="monotone" dataKey="median" stroke="#ffffff" strokeWidth={2.5} fill="none" name="Median Target" />
                    <Area type="monotone" dataKey="p25" stroke="#c4b5fd" strokeDasharray="2 2" fill="none" name="25th %ile" />
                    <Area type="monotone" dataKey="p5" stroke="#f43f5e" strokeDasharray="3 3" fill="none" name="5th %ile Bearish VaR" />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Quantitative Factors Cards */}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800">
                <span className="text-[11px] text-slate-400 uppercase font-mono">Annualized Volatility</span>
                <div className="text-2xl font-bold font-mono text-amber-300 mt-1">
                  {data.factors.annualized_volatility_pct.toFixed(2)}%
                </div>
                <span className="text-[10px] text-slate-500">252-day scaled standard deviation</span>
              </div>

              <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800">
                <span className="text-[11px] text-slate-400 uppercase font-mono">Sharpe Ratio</span>
                <div className="text-2xl font-bold font-mono text-cyan-300 mt-1">
                  {data.factors.sharpe_ratio.toFixed(2)}
                </div>
                <span className="text-[10px] text-slate-500">Benchmark Rf: 3.5%</span>
              </div>

              <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800">
                <span className="text-[11px] text-slate-400 uppercase font-mono">Max Drawdown</span>
                <div className="text-2xl font-bold font-mono text-rose-400 mt-1">
                  -{data.factors.max_drawdown_pct.toFixed(2)}%
                </div>
                <span className="text-[10px] text-slate-500">Peak-to-trough decline</span>
              </div>

              <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800">
                <span className="text-[11px] text-slate-400 uppercase font-mono">Moving Averages</span>
                <div className="text-xs font-mono text-slate-300 mt-2 flex flex-col gap-1">
                  <div>
                    SMA 50: <b className="text-white">${data.factors.sma_50.toFixed(2)}</b>{" "}
                    <span className={data.factors.above_sma_50 ? "text-emerald-400" : "text-rose-400"}>
                      ({data.factors.above_sma_50 ? "Above" : "Below"})
                    </span>
                  </div>
                  <div>
                    SMA 200: <b className="text-white">${data.factors.sma_200.toFixed(2)}</b>{" "}
                    <span className={data.factors.above_sma_200 ? "text-emerald-400" : "text-rose-400"}>
                      ({data.factors.above_sma_200 ? "Above" : "Below"})
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </>
        ) : null}
      </main>
    </div>
  );
}
