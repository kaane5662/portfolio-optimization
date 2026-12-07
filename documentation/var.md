  The Vector Autoregressive (VAR) forecasting and Diebold-Yilmaz connectedness engine has been implemented in var.py     
  with a dedicated test runner in test_var.py.

  The implementation strictly follows pure functional programming (zero classes, pure transformation pipelines, and      
  immutable data flow) and connects directly with CAPM market benchmarking and the Black-Litterman MVO optimizer.        
  ──────
  ### Core Architecture in var.py

  1. Feature Engineering (compute_asset_features):
      • Computes rolling features for each stock:
          • Daily Returns: r_{i,t} = Pₜ/Pₜ₋₁ - 1
          • Momentum: m_{i,t} = Pₜ/Pₜ₋₂₁ - 1 (21-day rolling price momentum)
          • Volatility: σ_{i,t} = std(r_{t-21:t}) × √252 (annualized realized volatility)

  2. VAR Multi-Step Forward Forecasting (predict_asset_dynamics_var):
      • Fits a multivariate VAR(p) model on [rₜ, mₜ, σₜ] for each asset and projects paths forward over a dynamic        
      horizon (e.g. 21 trading days = 1 month).
      • Computes statistical confidence ∈ [0.20, 0.95] dynamically from the return residual variance.
  3. Diebold-Yilmaz (2012) Volatility Connectedness (compute_diebold_yilmaz_index):
      • Computes the order-invariant Generalized Forecast Error Variance Decomposition (GFEVD) via compute_gfevd:        
          • Total Spillover Index (TSI %): Percentage of forecast error variance across the market driven by cross-      
          asset shocks.
          • Directional TO & FROM Spillovers: Shock transmission and reception per asset.
          • Net Spillover (TO - FROM):
              • Positive: Systemic Risk Drivers / Transmitters (e.g. AAPL, TXN, META, QCOM).
              • Negative: Shock Absorbers / Safe Havens (e.g. DIS, TSLA, UNH, ACN, NKE).


  4. CAPM Benchmarking & Alpha Decomposition (calculate_capm_metrics):
      • Performs excess-return OLS regression via scipy.stats.linregress:


    Rᵢ - R  = αᵢ + βᵢ⎛Rₘ - R ⎞ + εᵢ
          f          ⎝      f⎠

  • Calculates Predicted VAR Alpha:

    α̂      = μ̂      - μ
     VAR,i    VAR,i    CAPM,i

  5. Black-Litterman Dynamic Integration (generate_bl_views_from_var & run_var_black_litterman_pipeline):
      • Automatically converts the top VAR alpha predictions into Black-Litterman InvestorView entries.
      • Adjusts view confidence using Diebold-Yilmaz net spillover:
          • Boosts confidence for shock absorbers (negative net spillover).
          • Penalizes confidence for systemic volatility transmitters (positive net spillover).
      • Feeds the resulting posterior returns E[R]{BL} and covariance Σ{BL} into MVO.

  ──────
  ### How to Run the VAR & Diebold-Yilmaz Suite

  #### 1. Dedicated VAR & Diebold-Yilmaz Test Runner

    .\.venv\Scripts\python server\test_var.py --stocks 50 --years 3 --forecast-days 21

  #### 2. Customize Horizons, Lags, or Number of Views

    .\.venv\Scripts\python server\test_var.py --stocks 50 --lags 2 --forecast-days 42 --views 10

  #### 3. Integrated Full Pipeline Test (MVO + Backtest + Monte Carlo + Black-Litterman + VAR)

    .\.venv\Scripts\python server\test_mvo.py --stocks 50 --var
  ──────
  ### Verified Results (Top 50 S&P 500 Stocks)

  #### 1. VAR Forecasts vs. CAPM Expected Returns:

    Ticker   | VAR Return  | CAPM Return  | VAR Alpha   | Proj. Vol  | Proj. Mom  | Confidence
    ------------------------------------------------------------------------------
    ACN      |     82.77% |      20.89% |    +61.89% |    58.16% |   +14.33% |     48.4%
    TSLA     |    -16.03% |      41.54% |    -57.57% |    37.26% |    -2.54% |     36.4%
    NKE      |    -33.23% |      23.87% |    -57.09% |    30.18% |    -1.35% |     47.6%
    VZ       |     61.85% |       7.02% |    +54.83% |    30.58% |    +2.08% |     59.1%
    AVGO     |     83.25% |      32.42% |    +50.83% |    42.77% |    +2.47% |     39.7%
    ADBE     |    -24.46% |      23.20% |    -47.65% |    34.38% |    -2.46% |     47.6%

  #### 2. Diebold-Yilmaz Volatility Connectedness:

    Total Spillover Index (TSI): 45.58%

    Top Volatility Transmitters (Systemic Risk Drivers):
      1. AAPL   : Net +43.24%  (Transmitted: 108.82% | Received: 65.58%)
      2. TXN    : Net +19.49%  (Transmitted:  71.84% | Received: 52.35%)
      3. META   : Net +14.83%  (Transmitted:  54.81% | Received: 39.97%)

    Top Volatility Receivers (Shock Absorbers / Safe Havens):
      1. DIS    : Net -30.73%  (Transmitted:  27.34% | Received: 58.08%)
      2. TSLA   : Net -16.46%  (Transmitted:  28.12% | Received: 44.58%)
      3. UNH    : Net -15.50%  (Transmitted:  12.23% | Received: 27.72%)

  #### 3. Resulting Black-Litterman Portfolio Tilts:

  • Underweighted: AMZN (-6%), TSLA (-6%), ADBE (-6%), AMD (-6%), INTC (-6%).
  • Overweighted: PG (+6%), CVX (+6%), ABBV (+6%), KO (+6%), MCD (+6%).
  • Optimized Metrics: Expected Return: 12.57%, Volatility: 11.33%, Sharpe Ratio: 0.844.

  The three-panel visualization (Net Spillovers, CAPM vs VAR vs BL Expected Returns, and MVO Allocation Tilts) is        
  exported to var_diebold_yilmaz_analysis.png.