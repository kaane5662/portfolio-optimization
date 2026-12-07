  The system brings together all developed algorithms into a pure functional pipeline (no classes,       
  immutable data structures, and pure state transitions).
  ──────
  ### Chosen 20-Stock Universe (Covering 8 Major Sectors)

  The 20 assets were selected for continuous liquidity and uninterrupted daily market history from       
  2013 to the present:

   Sector                                           │ Tickers
  ──────────────────────────────────────────────────┼─────────────────────────────────────────────────   
   Technology & Communication                       │ AAPL, MSFT, NVDA, GOOGL, AMZN
   Financials                                       │ JPM, V
   Healthcare                                       │ UNH, JNJ, MRK, ABBV
   Energy                                           │ XOM, CVX
   Consumer Staples                                 │ PG, KO, PEP, COST
   Consumer Discretionary                           │ HD, MCD
   Industrials                                      │ CAT
   Market Benchmark                                 │ SPY (S&P 500 ETF)
  ──────
  ### How the Pipeline Operates Every Month

  Starting in 2015 (using 2013–2015 as the initial baseline window), the simulation steps forward        
  month by month (~21 trading days per step):

    Cumulative Data (2013 -> Month t)
           │
           ├──► 1. VAR(p) Forecasting: Projects next month returns, momentum, and volatility per stock.  
           ├──► 2. Diebold-Yilmaz (GFEVD): Computes Total Spillover (TSI %) and classifies
  Transmitters vs Safe Havens.
           ├──► 3. CAPM Regression: Measures predicted alphas: α_VAR = μ_VAR - μ_CAPM.
           ├──► 4. Black-Litterman Model: Blends market equilibrium prior with VAR views & DY-
  modulated confidences.
           ├──► 5. Monte Carlo Simulation: Simulates 5,000 paths forward, deriving VaR 5%, CVaR 5%,      
  and Directional Bias.
           │
           ▼
       6. Dynamic Bearish Reallocation Rule:
           ├─► BULLISH (Calm DY & Positive Drift): 100% invested in Black-Litterman Max Sharpe
  portfolio.
           ├─► NEUTRAL (Elevated DY): 15% cash buffer; 50/50 blend of Max Sharpe and Minimum Variance.   
           └─► BEARISH (Bearish MC Drift or TSI >= 65%):
                 • 45% Cash preservation buffer.
                 • Sells/eliminates high systemic volatility transmitters.
                 • Reallocates equity into Global Minimum Variance & DY Safe-Haven shock absorbers.      
           │
           ▼
       7. Realized Market Step: Trades with transaction costs (10 bps) and steps forward 21 days
           in actual market prices, verifying Projected Return vs. Actual Realized Return & PnL.
  ──────
  ### Verified Simulation Results (2015 to Present — 142 Monthly Steps)

  Starting with a $10,000 budget:

  #### 1. Bottom Line Financials & Profit

   Metric                   │ Algorithmic Po… │ S&P 500 Benchma… │ Outperformance / Alpha
  ──────────────────────────┼─────────────────┼──────────────────┼────────────────────────────────────   
   Starting Capital         │ $10,000.00      │ $10,000.00       │ —
   Final Portfolio Value    │ $53,325.29      │ $45,091.34       │ +$8,233.95 extra profit
   Total Net Profit Made    │ +$43,325.29     │ +$35,091.34      │ +82.34% net outperformance
                            │ (+433.25%)      │ (+350.91%)       │
   Annualized Return (CAGR) │ 15.29%          │ 13.66%           │ +1.63% annualized alpha
   Annualized Volatility    │ 15.46%          │ 15.82%           │ Lower volatility
   Sharpe Ratio (R_f = 3%)  │ 0.804           │ 0.648            │ +24.1% higher risk-adjusted return    
   Sortino Ratio            │ 0.919           │ 0.761            │ Stronger downside protection
   Maximum Drawdown         │ 33.43%          │ 33.72%           │ Cushioned by dynamic cash buffers     

  #### 2. Projection Accuracy vs. Actual Stock Price Movements

  • Directional Prediction Hit Rate: 65.5% (correctly forecasted whether the month would be positive     
  or negative 65.5% of the time).
  • Monthly Profitable Win Rate: 65.5%.
  • Mean Absolute Forecast Error (MAE): 2.64% per month between projected return and actual realized     
  return.

  #### 3. Recent 12-Month Step Log Sample:

    Step  | Date       | Port. Value  | Mo. Profit  | Projected  | Actual    | Error    | Cash %  |      
  Dir
    ---------------------------------------------------------------------------------------------------- 
    131   | 2025-11-10 | $    46,746 | $     +542 |    +1.80% |   +1.17% |  -0.63% |  15.0% | [OK]       
    132   | 2025-12-10 | $    47,709 | $     +963 |    +2.00% |   +2.06% |  +0.06% |  45.0% | [OK]       
    133   | 2026-01-12 | $    49,926 | $   +2,217 |    +1.53% |   +4.65% |  +3.12% |  15.0% | [OK]       
    134   | 2026-02-11 | $    49,286 | $     -640 |    +2.66% |   -1.28% |  -3.94% |  15.0% | [X]        
    135   | 2026-03-13 | $    50,064 | $     +778 |    +2.24% |   +1.58% |  -0.66% |  15.0% | [OK]       
    136   | 2026-04-14 | $    50,536 | $     +472 |    +1.70% |   +0.94% |  -0.76% |  15.0% | [OK]       
    137   | 2026-05-13 | $    51,073 | $     +537 |    +1.88% |   +1.06% |  -0.81% |  15.0% | [OK]       
    138   | 2026-06-12 | $    51,689 | $     +615 |    +2.44% |   +1.20% |  -1.24% |  15.0% | [OK]       
    139   | 2026-07-15 | $    53,048 | $   +1,359 |    +1.91% |   +2.63% |  +0.72% |  15.0% | [OK]       
    140   | 2026-08-13 | $    52,301 | $     -747 |    +2.07% |   -1.41% |  -3.48% |  15.0% | [X]        
    141   | 2026-09-14 | $    52,400 | $      +99 |    +2.47% |   +0.19% |  -2.28% |  15.0% | [OK]       
    142   | 2026-10-13 | $    53,325 | $     +926 |    +1.81% |   +1.77% |  -0.05% |  15.0% | [OK]       
  ──────
  ### How to Run with Custom Budgets and Horizons

  You can run the simulation with any custom starting capital and start year:

  #### 1. Custom Budget (e.g., $50,000 Budget from 2015 to Present)

    .\.venv\Scripts\python server\test_simulation.py --budget 50000 --start-year 2015

  #### 2. Shorter Recent Horizon (e.g., $25,000 Budget from 2020 COVID Recovery)

    .\.venv\Scripts\python server\test_simulation.py --budget 25000 --start-year 2020

  #### 3. View More Monthly Trade Records in Terminal

    .\.venv\Scripts\python server\test_simulation.py --budget 10000 --recent 24

  A 4-panel visual chart comparing Equity Growth ($), Drawdown Resistance, Projected vs Actual
  Returns, and Dynamic Cash / Contagion Buffers has been saved to master_simulation_results.png.