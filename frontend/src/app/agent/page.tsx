"use client";

import React, { useState, useEffect, useRef } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  ArrowLeft,
  Bot,
  Compass,
  Send,
  Plus,
  Trash2,
  Play,
  ExternalLink,
  TrendingUp,
  TrendingDown,
  Activity,
  Sparkles,
  Newspaper,
  Sliders,
  Layers,
  Wallet,
  MessageSquare,
  RefreshCw,
  CheckCircle2,
  AlertCircle,
  ArrowUpRight,
} from "lucide-react";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
} from "recharts";

interface ToolTraceItem {
  tool_name: string;
  status: "success" | "error";
  summary: string;
  output_type?: string | null;
}

interface AgentMessage {
  message_id: string;
  role: "user" | "assistant";
  content: string;
  tool_calls: ToolTraceItem[];
  structured_outputs: Array<Record<string, any>>;
  created_at: string;
}

interface SessionSummary {
  session_id: string;
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
}

const PROMPT_PRESETS = [
  {
    label: "Monte Carlo Portfolio Sim",
    prompt:
      "Run a 120-day Monte Carlo simulation on a $25,000 portfolio with 40% NVDA, 30% SPY, 20% QQQ, and 10% GLD using GARCH volatility.",
  },
  {
    label: "News Sentiment Indicators",
    prompt:
      "Scan the latest technology and macroeconomics financial news for bullish and bearish sentiment indicators.",
  },
  {
    label: "ETF News + History Projection",
    prompt:
      "Analyze QQQ and TLT: what related news articles project a bullish or bearish return based on recent news sentiment and their stock history?",
  },
  {
    label: "Interactive Backtest Setup UI",
    prompt:
      "Set up a Black-Litterman backtest from 2023-01-01 to 2024-06-01 with $10,000 initial value and $500 monthly budget on SPY, QQQ, TLT, GLD, NVDA with GARCH and AI sentiment enabled.",
  },
  {
    label: "Run Strategy Backtest",
    prompt:
      "Run a monthly mvo_max_sharpe backtest from 2023-01-01 to 2024-01-01 starting at $15,000 with $500 monthly contributions on SPY, QQQ, TLT, GLD, AAPL using ARIMA.",
  },
  {
    label: "Tracked Portfolio & Optimal Plan",
    prompt:
      "Show my current tracked portfolio overview and calculate an optimal $1,000 investment allocation using Black-Litterman.",
  },
];

const SESSION_STORAGE_KEY = "aq_agent_active_session_id";

function MonteCarloCard({ data }: { data: Record<string, any> }) {
  return (
    <div className="rounded-2xl bg-slate-900/90 border border-cyan-500/30 p-5 flex flex-col gap-4 shadow-lg">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
        <div>
          <span className="text-[10px] font-mono uppercase tracking-wider text-cyan-400 bg-cyan-950/60 border border-cyan-500/30 px-2 py-0.5 rounded">
            monte_carlo_simulation
          </span>
          <h4 className="text-sm font-bold text-white mt-1.5 flex items-center gap-2">
            <Activity className="w-4 h-4 text-cyan-400" />
            {data.title || "Monte Carlo Portfolio Simulation"}
          </h4>
        </div>
        <div className="flex items-center gap-2 text-[11px] font-mono text-slate-400">
          <span>{data.horizon_days}d Horizon</span>
          <span>•</span>
          <span>{data.simulations} Paths</span>
          {data.use_garch && (
            <span className="px-2 py-0.5 rounded bg-indigo-950/70 text-indigo-300 border border-indigo-500/30">
              GARCH
            </span>
          )}
          {data.use_arima && (
            <span className="px-2 py-0.5 rounded bg-amber-950/70 text-amber-300 border border-amber-500/30">
              ARIMA
            </span>
          )}
        </div>
      </div>

      {/* Allocation pills */}
      <div className="flex flex-wrap gap-2">
        {Object.entries(data.allocations || {}).map(([ticker, weight]: [string, any]) => (
          <span
            key={ticker}
            className="text-xs font-mono px-2.5 py-1 rounded-lg bg-slate-950 border border-slate-800 text-cyan-300"
          >
            {ticker}: {(Number(weight) * 100).toFixed(1)}%
          </span>
        ))}
      </div>

      {/* KPI Row */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <div className="p-3 rounded-xl bg-slate-950/80 border border-slate-800">
          <div className="text-[10px] font-mono uppercase text-slate-400">Expected Terminal</div>
          <div className="text-base font-bold font-mono text-emerald-400 mt-1">
            ${Number(data.expected_terminal_value || 0).toLocaleString()}
          </div>
          <div className="text-[11px] font-mono text-slate-400">
            Drift {Number(data.expected_drift_pct) >= 0 ? "+" : ""}
            {data.expected_drift_pct}%
          </div>
        </div>
        <div className="p-3 rounded-xl bg-slate-950/80 border border-slate-800">
          <div className="text-[10px] font-mono uppercase text-slate-400">Median Terminal</div>
          <div className="text-base font-bold font-mono text-white mt-1">
            ${Number(data.median_terminal_value || 0).toLocaleString()}
          </div>
          <div className="text-[11px] font-mono text-slate-400">
            Start ${Number(data.portfolio_value || 0).toLocaleString()}
          </div>
        </div>
        <div className="p-3 rounded-xl bg-slate-950/80 border border-slate-800">
          <div className="text-[10px] font-mono uppercase text-slate-400">95% VaR / CVaR</div>
          <div className="text-base font-bold font-mono text-rose-400 mt-1">
            -${Number(data.var_dollar || 0).toLocaleString()}
          </div>
          <div className="text-[11px] font-mono text-slate-400">
            CVaR -${Number(data.cvar_dollar || 0).toLocaleString()}
          </div>
        </div>
        <div className="p-3 rounded-xl bg-slate-950/80 border border-slate-800">
          <div className="text-[10px] font-mono uppercase text-slate-400">Prob. of Profit</div>
          <div className="text-base font-bold font-mono text-cyan-300 mt-1">
            {data.prob_profit_pct}%
          </div>
          <div className="text-[11px] font-mono text-slate-400">Above Initial Value</div>
        </div>
      </div>

      {/* Cone Chart */}
      {Array.isArray(data.trajectory_cone) && data.trajectory_cone.length > 0 && (
        <div className="h-56 w-full bg-slate-950/60 border border-slate-800/80 rounded-xl p-3">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={data.trajectory_cone}>
              <XAxis dataKey="date" stroke="#64748b" fontSize={10} />
              <YAxis
                stroke="#64748b"
                fontSize={10}
                domain={["auto", "auto"]}
                tickFormatter={(v) => `$${Math.round(Number(v) / 1000)}k`}
              />
              <Tooltip
                contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: 12 }}
                formatter={(val: any) => [`$${Number(val).toLocaleString()}`, undefined]}
              />
              <Area type="monotone" dataKey="p95" stroke="#38bdf8" fill="#38bdf8" fillOpacity={0.12} name="95th Pct" />
              <Area type="monotone" dataKey="median" stroke="#10b981" fill="#10b981" fillOpacity={0.22} name="Median" />
              <Area type="monotone" dataKey="p5" stroke="#f43f5e" fill="#f43f5e" fillOpacity={0.10} name="5th Pct" />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}

function SentimentIndicatorsCard({ data }: { data: Record<string, any> }) {
  const bias = String(data.market_bias || "mixed").toUpperCase();
  const biasClass =
    bias === "BULLISH"
      ? "text-emerald-300 bg-emerald-950/60 border-emerald-500/40"
      : bias === "BEARISH"
      ? "text-rose-300 bg-rose-950/60 border-rose-500/40"
      : "text-amber-300 bg-amber-950/60 border-amber-500/40";

  return (
    <div className="rounded-2xl bg-slate-900/90 border border-amber-500/30 p-5 flex flex-col gap-4 shadow-lg">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
        <div>
          <span className="text-[10px] font-mono uppercase tracking-wider text-amber-300 bg-amber-950/60 border border-amber-500/30 px-2 py-0.5 rounded">
            sentiment_indicators
          </span>
          <h4 className="text-sm font-bold text-white mt-1.5 flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-amber-400" />
            {data.title || "News Sentiment Quantitative Indicators"}
          </h4>
        </div>
        <div className="flex items-center gap-2 text-xs font-mono">
          <span className={`px-2.5 py-1 rounded-full border font-bold ${biasClass}`}>
            {bias} BIAS ({Number(data.average_sentiment) >= 0 ? "+" : ""}
            {Number(data.average_sentiment || 0).toFixed(2)})
          </span>
        </div>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono">
        <div className="p-2.5 rounded-xl bg-slate-950/70 border border-slate-800">
          <span className="text-slate-400 block text-[10px]">HEADLINES SCANNED</span>
          <span className="text-white font-bold text-sm">{data.headlines_processed}</span>
        </div>
        <div className="p-2.5 rounded-xl bg-slate-950/70 border border-slate-800">
          <span className="text-slate-400 block text-[10px]">BULLISH SIGNALS</span>
          <span className="text-emerald-400 font-bold text-sm">{data.bullish_count}</span>
        </div>
        <div className="p-2.5 rounded-xl bg-slate-950/70 border border-slate-800">
          <span className="text-slate-400 block text-[10px]">BEARISH SIGNALS</span>
          <span className="text-rose-400 font-bold text-sm">{data.bearish_count}</span>
        </div>
        <div className="p-2.5 rounded-xl bg-slate-950/70 border border-slate-800">
          <span className="text-slate-400 block text-[10px]">WINDOW</span>
          <span className="text-slate-200 font-bold text-[11px]">
            {data.start_date} → {data.end_date}
          </span>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-slate-800 text-[10px] font-mono uppercase text-slate-400">
              <th className="py-2 pr-3">Ticker</th>
              <th className="py-2 pr-3">Signal</th>
              <th className="py-2 pr-3 text-right">Sentiment</th>
              <th className="py-2 pr-3 text-right">Bullish %</th>
              <th className="py-2 pr-3 text-right">Volume</th>
              <th className="py-2 text-right">BL View / Conf</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60 font-mono">
            {(data.indicators || []).map((ind: any) => (
              <tr key={ind.ticker} className="hover:bg-slate-800/30">
                <td className="py-2 pr-3">
                  <Link href={`/etfs/${ind.ticker}`} className="font-bold text-cyan-300 hover:underline">
                    {ind.ticker}
                  </Link>
                  <div className="text-[10px] text-slate-400 font-sans truncate max-w-[140px]">
                    {ind.company_name}
                  </div>
                </td>
                <td className="py-2 pr-3">
                  <span
                    className={`px-2 py-0.5 rounded text-[10px] uppercase font-bold ${
                      ind.signal === "bullish"
                        ? "bg-emerald-950/80 text-emerald-300 border border-emerald-500/30"
                        : ind.signal === "bearish"
                        ? "bg-rose-950/80 text-rose-300 border border-rose-500/30"
                        : "bg-slate-800 text-slate-300"
                    }`}
                  >
                    {ind.signal}
                  </span>
                </td>
                <td
                  className={`py-2 pr-3 text-right font-bold ${
                    ind.sentiment >= 0 ? "text-emerald-400" : "text-rose-400"
                  }`}
                >
                  {ind.sentiment >= 0 ? "+" : ""}
                  {Number(ind.sentiment).toFixed(2)}
                </td>
                <td className="py-2 pr-3 text-right text-slate-200">
                  {(Number(ind.bullish_ratio) * 100).toFixed(0)}%
                </td>
                <td className="py-2 pr-3 text-right text-slate-300">{ind.news_volume}</td>
                <td className="py-2 text-right text-indigo-300">
                  {(Number(ind.suggested_view) * 100).toFixed(1)}% / {(Number(ind.suggested_confidence) * 100).toFixed(0)}%
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function BacktestResultCard({ data }: { data: Record<string, any> }) {
  const s = data.summary || {};
  return (
    <div className="rounded-2xl bg-slate-900/90 border border-indigo-500/30 p-5 flex flex-col gap-4 shadow-lg">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
        <div>
          <span className="text-[10px] font-mono uppercase tracking-wider text-indigo-300 bg-indigo-950/60 border border-indigo-500/30 px-2 py-0.5 rounded">
            backtest_result
          </span>
          <h4 className="text-sm font-bold text-white mt-1.5 flex items-center gap-2">
            <Compass className="w-4 h-4 text-indigo-400" />
            {data.title || "Strategy Backtest Execution Result"}
          </h4>
        </div>
        <div className="flex flex-wrap items-center gap-1.5 text-[10px] font-mono">
          <span className="px-2 py-0.5 rounded bg-slate-950 border border-slate-700 text-slate-200 uppercase">
            {data.settings?.strategy} • {data.settings?.trading_period}
          </span>
          {s.use_garch && (
            <span className="px-2 py-0.5 rounded bg-indigo-950/80 text-indigo-300 border border-indigo-500/30">
              GARCH
            </span>
          )}
          {s.use_arima && (
            <span className="px-2 py-0.5 rounded bg-amber-950/80 text-amber-300 border border-amber-500/30">
              ARIMA
            </span>
          )}
          {s.use_sentiment && (
            <span className="px-2 py-0.5 rounded bg-emerald-950/80 text-emerald-300 border border-emerald-500/30">
              AI Sentiment
            </span>
          )}
        </div>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
        <div className="p-3 rounded-xl bg-slate-950/80 border border-slate-800">
          <div className="text-[10px] font-mono text-slate-400">FINAL VALUE</div>
          <div className="text-base font-bold font-mono text-white mt-1">
            ${Number(s.final_portfolio_value || 0).toLocaleString()}
          </div>
          <div className="text-[10px] font-mono text-slate-400">
            Invested ${Number(s.total_capital_invested || 0).toLocaleString()}
          </div>
        </div>
        <div className="p-3 rounded-xl bg-slate-950/80 border border-slate-800">
          <div className="text-[10px] font-mono text-slate-400">TOTAL RETURN</div>
          <div
            className={`text-base font-bold font-mono mt-1 ${
              Number(s.total_return_pct) >= 0 ? "text-emerald-400" : "text-rose-400"
            }`}
          >
            {Number(s.total_return_pct) >= 0 ? "+" : ""}
            {s.total_return_pct}%
          </div>
          <div className="text-[10px] font-mono text-slate-400">CAGR {s.cagr_pct}%</div>
        </div>
        <div className="p-3 rounded-xl bg-slate-950/80 border border-slate-800">
          <div className="text-[10px] font-mono text-slate-400">SHARPE RATIO</div>
          <div className="text-base font-bold font-mono text-cyan-300 mt-1">{s.sharpe_ratio}</div>
          <div className="text-[10px] font-mono text-slate-400">Vol {s.annualized_volatility_pct}%</div>
        </div>
        <div className="p-3 rounded-xl bg-slate-950/80 border border-slate-800">
          <div className="text-[10px] font-mono text-slate-400">MAX DRAWDOWN</div>
          <div className="text-base font-bold font-mono text-rose-400 mt-1">-{s.max_drawdown_pct}%</div>
          <div className="text-[10px] font-mono text-slate-400">Win Rate {s.win_rate_pct}%</div>
        </div>
        <div className="p-3 rounded-xl bg-slate-950/80 border border-slate-800">
          <div className="text-[10px] font-mono text-slate-400">SPY BENCHMARK</div>
          <div className="text-base font-bold font-mono text-slate-200 mt-1">
            ${Number(s.benchmark_final_value || 0).toLocaleString()}
          </div>
          <div className="text-[10px] font-mono text-slate-400">Return {s.benchmark_return_pct}%</div>
        </div>
      </div>

      {Array.isArray(data.equity_curve) && data.equity_curve.length > 0 && (
        <div className="h-56 w-full bg-slate-950/60 border border-slate-800/80 rounded-xl p-3">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data.equity_curve}>
              <XAxis dataKey="date" stroke="#64748b" fontSize={10} />
              <YAxis
                stroke="#64748b"
                fontSize={10}
                domain={["auto", "auto"]}
                tickFormatter={(v) => `$${Math.round(Number(v) / 1000)}k`}
              />
              <Tooltip
                contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: 12 }}
                formatter={(val: any) => [`$${Number(val).toLocaleString()}`, undefined]}
              />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Line type="monotone" dataKey="portfolio_value" stroke="#38bdf8" dot={false} strokeWidth={2} name="Strategy" />
              <Line type="monotone" dataKey="benchmark_value" stroke="#94a3b8" dot={false} strokeWidth={1.5} name="SPY Benchmark" />
              <Line type="monotone" dataKey="capital_invested" stroke="#475569" dot={false} strokeDasharray="4 4" name="Capital Invested" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}

function BacktestSetupCard({ data }: { data: Record<string, any> }) {
  const router = useRouter();
  const [executing, setExecuting] = useState(false);
  const [inlineResult, setInlineResult] = useState<Record<string, any> | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  const handleRunInline = async () => {
    setExecuting(true);
    setErrMsg(null);
    try {
      const res = await fetch("/api/backtest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          start_date: data.start_date,
          end_date: data.end_date,
          trading_period: data.trading_period,
          initial_value: data.initial_value,
          budget: data.budget,
          strategy: data.strategy,
          tickers: data.tickers,
          views: data.views,
          confidence: data.confidence,
          min_alloc: data.min_alloc,
          max_alloc: data.max_alloc,
          use_garch: Boolean(data.use_garch),
          use_arima: Boolean(data.use_arima),
          use_sentiment: Boolean(data.use_sentiment),
          sentiment_top_n: data.sentiment_top_n || 5,
          sentiment_categories: data.sentiment_categories || null,
        }),
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Backtest failed");
      }
      const json = await res.json();
      setInlineResult({ output_type: "backtest_result", title: `Executed: ${data.title}`, ...json });
    } catch (err: any) {
      setErrMsg(err.message || "Execution failed");
    } finally {
      setExecuting(false);
    }
  };

  const handleOpenInStudio = () => {
    localStorage.setItem("aq_backtest_prefill", JSON.stringify(data));
    router.push("/backtest?prefill=agent");
  };

  return (
    <div className="flex flex-col gap-3">
      <div className="rounded-2xl bg-slate-900/90 border border-emerald-500/35 p-5 flex flex-col gap-4 shadow-lg">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
          <div>
            <span className="text-[10px] font-mono uppercase tracking-wider text-emerald-300 bg-emerald-950/60 border border-emerald-500/30 px-2 py-0.5 rounded">
              backtest_setup_config
            </span>
            <h4 className="text-sm font-bold text-white mt-1.5 flex items-center gap-2">
              <Sliders className="w-4 h-4 text-emerald-400" />
              {data.title || "Interactive Backtest Configuration Blueprint"}
            </h4>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={handleRunInline}
              disabled={executing}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-bold transition cursor-pointer disabled:opacity-50"
            >
              <Play className={`w-3.5 h-3.5 ${executing ? "animate-spin" : ""}`} />
              {executing ? "Running..." : "Execute Backtest"}
            </button>
            <button
              onClick={handleOpenInStudio}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-indigo-600/20 hover:bg-indigo-600/30 border border-indigo-500/40 text-indigo-300 text-xs font-semibold transition cursor-pointer"
            >
              <ExternalLink className="w-3.5 h-3.5" />
              Open in Studio
            </button>
          </div>
        </div>

        {data.rationale && (
          <p className="text-xs text-slate-300 leading-relaxed bg-slate-950/60 border border-slate-800 rounded-xl p-3">
            {data.rationale}
          </p>
        )}

        <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs font-mono">
          <div className="p-2.5 rounded-xl bg-slate-950/70 border border-slate-800">
            <span className="text-slate-400 block text-[10px]">WINDOW & CADENCE</span>
            <span className="text-white font-bold">
              {data.start_date} → {data.end_date} ({data.trading_period})
            </span>
          </div>
          <div className="p-2.5 rounded-xl bg-slate-950/70 border border-slate-800">
            <span className="text-slate-400 block text-[10px]">CAPITAL PLAN</span>
            <span className="text-white font-bold">
              ${Number(data.initial_value).toLocaleString()} + ${Number(data.budget).toLocaleString()}/period
            </span>
          </div>
          <div className="p-2.5 rounded-xl bg-slate-950/70 border border-slate-800">
            <span className="text-slate-400 block text-[10px]">STRATEGY & MODELS</span>
            <span className="text-cyan-300 font-bold uppercase">{data.strategy}</span>
            <div className="flex flex-wrap gap-1 mt-1">
              {data.use_garch && <span className="px-1.5 py-0.5 text-[10px] rounded bg-indigo-950 text-indigo-300">GARCH</span>}
              {data.use_arima && <span className="px-1.5 py-0.5 text-[10px] rounded bg-amber-950 text-amber-300">ARIMA</span>}
              {data.use_sentiment && (
                <span className="px-1.5 py-0.5 text-[10px] rounded bg-emerald-950 text-emerald-300">
                  Sentiment Top {data.sentiment_top_n}
                </span>
              )}
            </div>
          </div>
        </div>

        <div className="flex flex-wrap gap-2">
          {(data.tickers || []).map((t: string) => (
            <span
              key={t}
              className="text-xs font-mono px-2.5 py-1 rounded-lg bg-slate-950 border border-slate-800 text-slate-200"
            >
              <span className="text-cyan-300 font-bold">{t}</span>
              {data.views?.[t] !== undefined && (
                <span className="text-slate-400 ml-1.5">
                  View {(Number(data.views[t]) * 100).toFixed(0)}% / {(Number(data.confidence?.[t] ?? 0.75) * 100).toFixed(0)}%
                </span>
              )}
            </span>
          ))}
        </div>

        {errMsg && (
          <div className="p-3 rounded-xl bg-rose-950/50 border border-rose-500/40 text-rose-300 text-xs flex items-center gap-2">
            <AlertCircle className="w-4 h-4 shrink-0" />
            {errMsg}
          </div>
        )}
      </div>

      {inlineResult && <BacktestResultCard data={inlineResult} />}
    </div>
  );
}

function EtfNewsProjectionCard({ data }: { data: Record<string, any> }) {
  return (
    <div className="rounded-2xl bg-slate-900/90 border border-sky-500/30 p-5 flex flex-col gap-5 shadow-lg">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
        <div>
          <span className="text-[10px] font-mono uppercase tracking-wider text-sky-300 bg-sky-950/60 border border-sky-500/30 px-2 py-0.5 rounded">
            etf_news_projection
          </span>
          <h4 className="text-sm font-bold text-white mt-1.5 flex items-center gap-2">
            <Newspaper className="w-4 h-4 text-sky-400" />
            {data.title || "ETF & Stock News Sentiment + Historical Return Projection"}
          </h4>
        </div>
        <span className="text-[11px] font-mono text-slate-400">
          History: {String(data.price_range || "6m").toUpperCase()} • News: {data.news_window}
        </span>
      </div>

      <div className="flex flex-col gap-5">
        {(data.assets || []).map((asset: any) => {
          const dir = String(asset.projected_direction || "neutral").toUpperCase();
          const dirBadge =
            dir === "BULLISH"
              ? "bg-emerald-950/80 text-emerald-300 border-emerald-500/40"
              : dir === "BEARISH"
              ? "bg-rose-950/80 text-rose-300 border-rose-500/40"
              : "bg-slate-800 text-slate-300 border-slate-700";

          return (
            <div key={asset.ticker} className="rounded-xl bg-slate-950/75 border border-slate-800 p-4 flex flex-col gap-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="flex items-center gap-2">
                    <Link href={`/etfs/${asset.ticker}`} className="text-base font-bold font-mono text-cyan-300 hover:underline flex items-center gap-1">
                      {asset.ticker}
                      <ArrowUpRight className="w-3.5 h-3.5" />
                    </Link>
                    <span className="text-xs text-slate-300">{asset.name}</span>
                    <span className="text-xs font-mono text-white font-bold">${Number(asset.current_price).toFixed(2)}</span>
                  </div>
                  <p className="text-xs text-slate-400 mt-1">{asset.analysis_summary}</p>
                </div>

                <div className="flex flex-col items-end gap-1 font-mono">
                  <span className={`px-2.5 py-1 rounded-full border text-xs font-bold ${dirBadge}`}>
                    {dir === "BULLISH" ? "▲ " : dir === "BEARISH" ? "▼ " : "• "}
                    {dir} ({Number(asset.projected_return_pct) >= 0 ? "+" : ""}
                    {asset.projected_return_pct}% Proj.)
                  </span>
                  <span className="text-[11px] text-slate-400">
                    Hist: {Number(asset.historical_return_pct) >= 0 ? "+" : ""}
                    {asset.historical_return_pct}% • Sent: {Number(asset.news_sentiment_score) >= 0 ? "+" : ""}
                    {asset.news_sentiment_score}
                  </span>
                </div>
              </div>

              {Array.isArray(asset.historical_prices) && asset.historical_prices.length > 0 && (
                <div className="h-32 w-full bg-slate-900/60 border border-slate-800/80 rounded-lg p-2">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={asset.historical_prices}>
                      <XAxis dataKey="date" hide />
                      <YAxis domain={["auto", "auto"]} hide />
                      <Tooltip
                        contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: 11 }}
                        formatter={(val: any) => [`$${Number(val).toFixed(2)}`, asset.ticker]}
                      />
                      <Area
                        type="monotone"
                        dataKey="price"
                        stroke={dir === "BEARISH" ? "#f43f5e" : "#38bdf8"}
                        fill={dir === "BEARISH" ? "#f43f5e" : "#38bdf8"}
                        fillOpacity={0.18}
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              )}

              {/* Related Articles */}
              <div className="flex flex-col gap-2">
                <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                  Related News Articles Driving Projection ({(asset.related_articles || []).length})
                </div>
                {(asset.related_articles || []).length === 0 ? (
                  <div className="text-xs text-slate-500 font-mono">No recent headlines matched this symbol window.</div>
                ) : (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                    {(asset.related_articles || []).slice(0, 6).map((art: any, idx: number) => (
                      <div key={idx} className="p-3 rounded-xl bg-slate-900/90 border border-slate-800 flex flex-col justify-between gap-2">
                        <div>
                          <div className="flex items-start justify-between gap-2">
                            {art.url ? (
                              <a
                                href={art.url}
                                target="_blank"
                                rel="noreferrer"
                                className="text-xs font-semibold text-slate-100 hover:text-cyan-300 transition leading-snug"
                              >
                                {art.headline}
                              </a>
                            ) : (
                              <span className="text-xs font-semibold text-slate-100 leading-snug">{art.headline}</span>
                            )}
                            <span
                              className={`shrink-0 px-1.5 py-0.5 rounded text-[10px] font-mono font-bold uppercase ${
                                art.projection_impact === "bullish"
                                  ? "bg-emerald-950 text-emerald-300 border border-emerald-500/30"
                                  : art.projection_impact === "bearish"
                                  ? "bg-rose-950 text-rose-300 border border-rose-500/30"
                                  : "bg-slate-800 text-slate-300"
                              }`}
                            >
                              {art.projection_impact} ({art.sentiment_score >= 0 ? "+" : ""}
                              {art.sentiment_score})
                            </span>
                          </div>
                          <p className="text-[11px] text-slate-400 mt-1.5">{art.reason}</p>
                        </div>
                        <div className="flex items-center justify-between text-[10px] font-mono text-slate-500">
                          <span>{art.source}</span>
                          <span>{String(art.published_at || "").slice(0, 10)}</span>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function PortfolioOverviewCard({ data }: { data: Record<string, any> }) {
  return (
    <div className="rounded-2xl bg-slate-900/90 border border-slate-700 p-5 flex flex-col gap-4 shadow-lg">
      <div className="flex items-center justify-between border-b border-slate-800 pb-3">
        <div>
          <span className="text-[10px] font-mono uppercase tracking-wider text-cyan-300 bg-cyan-950/60 border border-cyan-500/30 px-2 py-0.5 rounded">
            portfolio_overview
          </span>
          <h4 className="text-sm font-bold text-white mt-1.5 flex items-center gap-2">
            <Layers className="w-4 h-4 text-cyan-400" />
            {data.title || "Current Tracked Portfolio Overview"}
          </h4>
        </div>
        <div className="text-right font-mono">
          <div className="text-base font-bold text-white">${Number(data.portfolio_value || 0).toLocaleString()}</div>
          <div className="text-[11px] text-emerald-400">
            Exp {(Number(data.expected_annual_return || 0) * 100).toFixed(1)}% • Sharpe {Number(data.sharpe_ratio || 0).toFixed(2)}
          </div>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs font-mono">
          <thead>
            <tr className="border-b border-slate-800 text-[10px] text-slate-400 uppercase">
              <th className="py-2 pr-3">Ticker</th>
              <th className="py-2 pr-3 text-right">Units</th>
              <th className="py-2 pr-3 text-right">Price</th>
              <th className="py-2 pr-3 text-right">Value</th>
              <th className="py-2 pr-3 text-right">P&amp;L</th>
              <th className="py-2 text-right">Weight</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60">
            {(data.holdings || []).map((h: any) => (
              <tr key={h.ticker}>
                <td className="py-2 pr-3 font-bold text-cyan-300">{h.ticker}</td>
                <td className="py-2 pr-3 text-right text-slate-200">{Number(h.units).toFixed(3)}</td>
                <td className="py-2 pr-3 text-right text-slate-200">${Number(h.current_price).toFixed(2)}</td>
                <td className="py-2 pr-3 text-right text-white font-bold">${Number(h.market_value).toLocaleString()}</td>
                <td
                  className={`py-2 pr-3 text-right ${
                    Number(h.unrealized_pnl) >= 0 ? "text-emerald-400" : "text-rose-400"
                  }`}
                >
                  {Number(h.unrealized_pnl) >= 0 ? "+" : ""}${Number(h.unrealized_pnl).toFixed(2)}
                </td>
                <td className="py-2 text-right text-indigo-300">{(Number(h.allocated) * 100).toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function InvestmentAllocationCard({ data }: { data: Record<string, any> }) {
  return (
    <div className="rounded-2xl bg-slate-900/90 border border-emerald-500/30 p-5 flex flex-col gap-4 shadow-lg">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
        <div>
          <span className="text-[10px] font-mono uppercase tracking-wider text-emerald-300 bg-emerald-950/60 border border-emerald-500/30 px-2 py-0.5 rounded">
            investment_allocation
          </span>
          <h4 className="text-sm font-bold text-white mt-1.5 flex items-center gap-2">
            <Wallet className="w-4 h-4 text-emerald-400" />
            {data.title || "Optimal Portfolio Allocation Plan"}
          </h4>
        </div>
        <div className="text-right font-mono text-xs">
          <div className="text-white font-bold">Budget: ${Number(data.budget || 0).toLocaleString()}</div>
          <div className="text-emerald-400">
            Exp {(Number(data.expected_annual_return || 0) * 100).toFixed(1)}% • Sharpe {Number(data.sharpe_ratio || 0).toFixed(2)}
          </div>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs font-mono">
          <thead>
            <tr className="border-b border-slate-800 text-[10px] text-slate-400 uppercase">
              <th className="py-2 pr-3">Ticker</th>
              <th className="py-2 pr-3 text-right">Weight</th>
              <th className="py-2 pr-3 text-right">Amount</th>
              <th className="py-2 pr-3 text-right">Shares</th>
              <th className="py-2 text-right">Exp Return</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60">
            {(data.allocations || []).map((row: any) => (
              <tr key={row.ticker}>
                <td className="py-2 pr-3 font-bold text-cyan-300">
                  {row.ticker}
                  {row.ai_recommended && (
                    <span className="ml-2 px-1.5 py-0.5 text-[9px] rounded bg-amber-950 text-amber-300 border border-amber-500/30">
                      AI PICK
                    </span>
                  )}
                </td>
                <td className="py-2 pr-3 text-right text-indigo-300">{(Number(row.allocated_weight) * 100).toFixed(1)}%</td>
                <td className="py-2 pr-3 text-right text-white font-bold">${Number(row.allocated_dollar).toFixed(2)}</td>
                <td className="py-2 pr-3 text-right text-slate-300">{Number(row.shares_to_buy).toFixed(4)}</td>
                <td className="py-2 text-right text-emerald-400">{(Number(row.projected_return) * 100).toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function StructuredOutputRenderer({ output }: { output: Record<string, any> }) {
  switch (output.output_type) {
    case "monte_carlo_simulation":
      return <MonteCarloCard data={output} />;
    case "sentiment_indicators":
      return <SentimentIndicatorsCard data={output} />;
    case "backtest_result":
      return <BacktestResultCard data={output} />;
    case "backtest_setup_config":
      return <BacktestSetupCard data={output} />;
    case "etf_news_projection":
      return <EtfNewsProjectionCard data={output} />;
    case "portfolio_overview":
      return <PortfolioOverviewCard data={output} />;
    case "investment_allocation":
      return <InvestmentAllocationCard data={output} />;
    default:
      return (
        <pre className="p-3 rounded-xl bg-slate-900 border border-slate-800 text-xs font-mono text-slate-300 overflow-x-auto">
          {JSON.stringify(output, null, 2)}
        </pre>
      );
  }
}

export default function AgentPage() {
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<AgentMessage[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const bottomRef = useRef<HTMLDivElement | null>(null);

  const fetchSessions = async () => {
    try {
      const res = await fetch("/api/agent/sessions");
      if (res.ok) {
        const list: SessionSummary[] = await res.json();
        setSessions(list);
        return list;
      }
    } catch (err) {
      console.error("Failed loading sessions:", err);
    }
    return [];
  };

  const loadSessionHistory = async (sid: string) => {
    setLoadingHistory(true);
    setError(null);
    try {
      const res = await fetch(`/api/agent/sessions/${encodeURIComponent(sid)}`);
      if (!res.ok) {
        setMessages([]);
        setActiveSessionId(null);
        localStorage.removeItem(SESSION_STORAGE_KEY);
        return;
      }
      const data = await res.json();
      setActiveSessionId(data.session_id);
      setMessages(data.messages || []);
      localStorage.setItem(SESSION_STORAGE_KEY, data.session_id);
    } catch (err) {
      console.error("Failed loading history:", err);
    } finally {
      setLoadingHistory(false);
    }
  };

  useEffect(() => {
    (async () => {
      const savedId = localStorage.getItem(SESSION_STORAGE_KEY);
      const list = await fetchSessions();
      if (savedId && list.some((s) => s.session_id === savedId)) {
        await loadSessionHistory(savedId);
      } else if (list.length > 0 && savedId) {
        await loadSessionHistory(list[0].session_id);
      }
    })();
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, sending]);

  const handleNewSession = () => {
    setActiveSessionId(null);
    setMessages([]);
    setError(null);
    localStorage.removeItem(SESSION_STORAGE_KEY);
  };

  const handleDeleteSession = async (sid: string, e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      await fetch(`/api/agent/sessions/${encodeURIComponent(sid)}`, { method: "DELETE" });
      if (activeSessionId === sid) {
        handleNewSession();
      }
      await fetchSessions();
    } catch (err) {
      console.error("Delete session failed:", err);
    }
  };

  const sendMessage = async (textToSend?: string) => {
    const cleanText = (textToSend ?? input).trim();
    if (!cleanText || sending) return;

    setSending(true);
    setError(null);
    if (!textToSend) setInput("");

    const optimisticUser: AgentMessage = {
      message_id: `temp_${Date.now()}`,
      role: "user",
      content: cleanText,
      tool_calls: [],
      structured_outputs: [],
      created_at: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, optimisticUser]);

    try {
      const res = await fetch("/api/agent/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: activeSessionId,
          message: cleanText,
        }),
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Agent request failed");
      }
      const data = await res.json();
      setActiveSessionId(data.session_id);
      localStorage.setItem(SESSION_STORAGE_KEY, data.session_id);
      setMessages((prev) => [...prev, data.message]);
      await fetchSessions();
    } catch (err: any) {
      setError(err.message || "Failed communicating with AI Agent");
    } finally {
      setSending(false);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    sendMessage();
  };

  return (
    <div className="flex flex-col min-h-screen bg-slate-950 text-slate-100 font-sans">
      {/* Top Header */}
      <header className="border-b border-slate-800/80 bg-slate-900/60 backdrop-blur-xl sticky top-0 z-40 px-6 py-4">
        <div className="max-w-7xl mx-auto flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-4">
            <Link
              href="/"
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white text-xs font-medium transition"
            >
              <ArrowLeft className="w-4 h-4" />
              Portfolio Dashboard
            </Link>
            <div className="h-4 w-px bg-slate-800" />
            <div className="flex items-center gap-2">
              <div className="w-8 h-8 rounded-lg bg-gradient-to-tr from-cyan-500 to-indigo-600 flex items-center justify-center">
                <Bot className="w-4 h-4 text-white" />
              </div>
              <div>
                <h1 className="text-base font-bold text-white tracking-tight flex items-center gap-2">
                  AURA QUANT AI AGENT
                  <span className="text-[10px] px-2 py-0.5 rounded-full bg-cyan-950 text-cyan-300 border border-cyan-500/40 font-mono">
                    STRANDS HARNESS
                  </span>
                </h1>
                <p className="text-[11px] text-slate-400 font-mono">
                  Monte Carlo • News Sentiment Indicators • ETF Outlook • Backtesting Setup &amp; Execution
                </p>
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <Link
              href="/backtest"
              className="flex items-center gap-1.5 px-3 py-2 rounded-lg bg-indigo-600/20 hover:bg-indigo-600/30 border border-indigo-500/40 text-indigo-300 text-xs font-semibold transition"
            >
              <Compass className="w-4 h-4" />
              Backtesting Studio
            </Link>
            <button
              onClick={handleNewSession}
              className="flex items-center gap-1.5 px-3 py-2 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-bold transition cursor-pointer"
            >
              <Plus className="w-4 h-4" />
              New Session
            </button>
          </div>
        </div>
      </header>

      {/* Workspace Grid */}
      <div className="max-w-7xl mx-auto w-full flex-1 px-6 py-6 grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Session History Sidebar */}
        <aside className="lg:col-span-3 flex flex-col gap-4">
          <div className="rounded-2xl bg-slate-900/70 border border-slate-800 p-4 flex flex-col gap-3">
            <div className="flex items-center justify-between border-b border-slate-800 pb-2.5">
              <span className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
                <MessageSquare className="w-3.5 h-3.5 text-cyan-400" />
                Session Memory ({sessions.length})
              </span>
              {activeSessionId && (
                <span className="text-[10px] font-mono text-emerald-400">Active</span>
              )}
            </div>

            {sessions.length === 0 ? (
              <p className="text-xs text-slate-500 font-mono py-4 text-center">
                No saved sessions yet. Start a prompt to create persistent memory.
              </p>
            ) : (
              <div className="flex flex-col gap-1.5 max-h-[420px] overflow-y-auto pr-1">
                {sessions.map((sess) => {
                  const isActive = sess.session_id === activeSessionId;
                  return (
                    <div
                      key={sess.session_id}
                      onClick={() => loadSessionHistory(sess.session_id)}
                      className={`group flex items-center justify-between gap-2 p-2.5 rounded-xl border text-left cursor-pointer transition ${
                        isActive
                          ? "bg-cyan-950/50 border-cyan-500/40 text-white"
                          : "bg-slate-950/60 border-slate-800/80 text-slate-300 hover:border-slate-700"
                      }`}
                    >
                      <div className="min-w-0 flex-1">
                        <div className="text-xs font-semibold truncate">{sess.title}</div>
                        <div className="text-[10px] font-mono text-slate-500 mt-0.5">
                          {sess.message_count} msgs • {sess.session_id.slice(0, 10)}
                        </div>
                      </div>
                      <button
                        onClick={(e) => handleDeleteSession(sess.session_id, e)}
                        className="opacity-0 group-hover:opacity-100 p-1 rounded hover:bg-rose-950/70 text-slate-400 hover:text-rose-300 transition cursor-pointer"
                        title="Delete Session"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Preset Prompts */}
          <div className="rounded-2xl bg-slate-900/70 border border-slate-800 p-4 flex flex-col gap-2.5">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-300">
              AI Output Capabilities
            </span>
            <div className="flex flex-col gap-2">
              {PROMPT_PRESETS.map((preset) => (
                <button
                  key={preset.label}
                  onClick={() => sendMessage(preset.prompt)}
                  disabled={sending}
                  className="text-left p-2.5 rounded-xl bg-slate-950/70 hover:bg-slate-800/80 border border-slate-800 hover:border-cyan-500/40 transition cursor-pointer disabled:opacity-50"
                >
                  <div className="text-xs font-semibold text-cyan-300">{preset.label}</div>
                  <div className="text-[11px] text-slate-400 line-clamp-2 mt-0.5">{preset.prompt}</div>
                </button>
              ))}
            </div>
          </div>
        </aside>

        {/* Main Chat & Typed Output Canvas */}
        <section className="lg:col-span-9 flex flex-col rounded-2xl bg-slate-900/60 border border-slate-800 overflow-hidden min-h-[680px]">
          <div className="flex-1 p-5 overflow-y-auto flex flex-col gap-5 max-h-[72vh]">
            {loadingHistory ? (
              <div className="flex items-center justify-center h-64 text-sm font-mono text-slate-400 gap-2">
                <RefreshCw className="w-4 h-4 animate-spin text-cyan-400" />
                Restoring Strands session memory...
              </div>
            ) : messages.length === 0 ? (
              <div className="flex flex-col items-center justify-center text-center my-auto py-12 px-4 max-w-2xl mx-auto gap-4">
                <div className="w-14 h-14 rounded-2xl bg-gradient-to-tr from-cyan-500/20 to-indigo-500/20 border border-cyan-500/30 flex items-center justify-center">
                  <Bot className="w-7 h-7 text-cyan-400" />
                </div>
                <h2 className="text-xl font-bold text-white">Quantitative Strategy Copilot Ready</h2>
                <p className="text-sm text-slate-400">
                  Ask for Monte Carlo simulations on custom stock allocations, news sentiment indicators,
                  specific ETFs with bullish/bearish news projections + stock history, interactive backtest UI blueprints,
                  or full walk-forward backtests. Session context persists automatically across turns.
                </p>
              </div>
            ) : (
              messages.map((msg) => (
                <div
                  key={msg.message_id}
                  className={`flex flex-col gap-3 ${
                    msg.role === "user" ? "items-end" : "items-start"
                  }`}
                >
                  <div
                    className={`max-w-3xl rounded-2xl px-4 py-3 text-sm leading-relaxed whitespace-pre-wrap ${
                      msg.role === "user"
                        ? "bg-indigo-600/30 border border-indigo-500/40 text-white"
                        : "bg-slate-950/85 border border-slate-800 text-slate-200 w-full"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-4 mb-1.5 text-[10px] font-mono uppercase tracking-wider text-slate-400">
                      <span>{msg.role === "user" ? "You" : "Aura Quant Strands Agent"}</span>
                      <span>{msg.created_at ? new Date(msg.created_at).toLocaleTimeString() : ""}</span>
                    </div>

                    {msg.tool_calls && msg.tool_calls.length > 0 && (
                      <div className="flex flex-wrap gap-1.5 mb-3">
                        {msg.tool_calls.map((tc, i) => (
                          <span
                            key={i}
                            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-mono border ${
                              tc.status === "success"
                                ? "bg-emerald-950/60 border-emerald-500/30 text-emerald-300"
                                : "bg-rose-950/60 border-rose-500/30 text-rose-300"
                            }`}
                          >
                            <CheckCircle2 className="w-3 h-3" />
                            {tc.tool_name}: {tc.summary}
                          </span>
                        ))}
                      </div>
                    )}

                    <div>{msg.content}</div>
                  </div>

                  {/* Typed Structured Outputs */}
                  {msg.structured_outputs && msg.structured_outputs.length > 0 && (
                    <div className="w-full flex flex-col gap-4">
                      {msg.structured_outputs.map((out, idx) => (
                        <StructuredOutputRenderer key={idx} output={out} />
                      ))}
                    </div>
                  )}
                </div>
              ))
            )}

            {sending && (
              <div className="flex items-center gap-2 text-xs font-mono text-cyan-300 bg-cyan-950/30 border border-cyan-500/30 rounded-xl px-4 py-3 w-fit">
                <RefreshCw className="w-4 h-4 animate-spin" />
                Strands Agent executing quantitative tools &amp; news pipelines...
              </div>
            )}

            {error && (
              <div className="flex items-center gap-2 text-xs text-rose-300 bg-rose-950/50 border border-rose-500/40 rounded-xl px-4 py-3">
                <AlertCircle className="w-4 h-4 shrink-0" />
                {error}
              </div>
            )}

            <div ref={bottomRef} />
          </div>

          {/* Prompt Input Bar */}
          <form onSubmit={handleSubmit} className="border-t border-slate-800 bg-slate-950/80 p-4 flex gap-3">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              disabled={sending}
              placeholder="Ask for a Monte Carlo simulation, ETF news outlook, sentiment indicators, or backtest setup..."
              className="flex-1 px-4 py-3 rounded-xl bg-slate-900 border border-slate-700 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-cyan-500 focus:ring-1 focus:ring-cyan-500"
            />
            <button
              type="submit"
              disabled={sending || !input.trim()}
              className="flex items-center gap-2 px-5 py-3 rounded-xl bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-white text-sm font-bold shadow-lg shadow-cyan-600/20 transition cursor-pointer"
            >
              <Send className="w-4 h-4" />
              Send
            </button>
          </form>
        </section>
      </div>
    </div>
  );
}
