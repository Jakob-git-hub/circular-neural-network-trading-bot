# Repository Overview

Orientation notes, written 2026-12-28.
For design intent see `ARCHITECTURE.md`; for the roadmap see `PROFITABILITY_REVIEW.md`.

## What it is

A research prototype (PyTorch, CPU) of a recurrent graph network for trading.
Neurons are nodes in one dense `N x N` weight matrix split into "lobes". Market
features are projected onto all neurons, activity diffuses for T steps, and the
last lobe is read out as a next-bar return and a direction logit. Its own code has no
broker access; paper trading lives in `dashboard/`. Despite the file name,
`cnn.py` is not a convolutional network (CNN = Circular Neural Network).

## Layout

| Path | Contents |
|---|---|
| `nn_trading/cnn.py` | `CircularNeuralNetwork`: input projection, dynamics, readout, predictive coding |
| `nn_trading/graph.py` | `CircularGraph`: weights, mask, lobes, excitatory/inhibitory tags, prune/sprout, Dale's law |
| `nn_trading/dynamics.py` | `h = (1-a)h + a*phi(Ah+b)`; fixed or attractor mode; mixed or spline activations |
| `nn_trading/readout.py` | Return and direction heads |
| `nn_trading/predictive_coding.py` | Each lobe predicts the one below; MSE auxiliary loss |
| `nn_trading/hebbian.py` | Three-factor Hebbian rule gated by "dopamine" |
| `nn_trading/trading_reward.py` | Dopamine = rolling Sharpe-like ratio of PnL |
| `nn_trading/data.py` | Synthetic OHLCV, 10-feature builder, CSV and yfinance loaders |
| `nn_trading/features.py` | Expanded 22-feature builder |
| `nn_trading/backtest.py` | `CircularBacktest`: online bar-by-bar loop with costs |
| `nn_trading/ppo.py` | `PPOAgent`: policy and value heads on the network |
| `scripts/ablation_profitability.py` | Ablations and baselines on synthetic data |
| `scripts/evaluate_architecture.py` | Out-of-sample comparison of architecture variants |
| `scripts/evaluate_memory.py` | Memory-across-bars comparison against a GRU |
| `scripts/fetch_real_data.py`, `evaluate_real.py` | Walk-forward test on real prices |
| `scripts/reduce_turnover.py` | Slower trading rules on saved signals |
| `scripts/*cross_section.py`, `fetch_etf_panel.py` | Ranking ETFs against each other |
| `scripts/research_strategy.py`, `final_check.py` | Research-based strategies and their out-of-sample check |
| `scripts/improved_portfolio.py` | Rule-based portfolio with trend filter |
| `scripts/paper_trade.py` | Forward log of the trend-filter portfolio |
| `scripts/research_portfolio.py` | Multi-speed trend and class balancing, tested on old funds |
| `scripts/simple_portfolio.py` | Trend portfolio with 10 ETFs, monthly |
| `scripts/fast_strategies.py` | Short-horizon rules and their break-even costs |
| `scripts/fast_executable.py` | Daily reversal as it could be traded |
| `scripts/paper_reversal.py` | Daily forward log of the reversal |
| `scripts/fetch_massive.py`, `massive_reversal.py` | Second data source and cross-check |
| `scripts/alpaca_spreads.py`, `alpaca_reversal.py` | Real spreads and the ten-year reversal test |
| `scripts/transformer.py`, `transformer_big.py` | Transformer models for the 15:30 trade |
| `dashboard/` | Local web dashboard and Alpaca paper trading |
| `notebooks/` | Test lab notebooks; `_start.ipynb` is the starting point |
| `trading_models/` | Models the dashboard can trade, one file each |
| `experiments/sweep_all.py` | Walk-forward grid: MLP and four circular-net training methods on real assets |
| `experiments/optimize_best.py` | MLP hyperparameter grid |
| `tests/` | 123 smoke and regression tests |
| `docs/` | Architecture, profitability review, this overview |

### Large files in the root

| File | What it actually is |
|---|---|
| `Circular_Neural_Net_Trading copy.ipynb` | Main notebook, 39 cells. Later cells (cost sensitivity, walk-forward, sweeps, PPO) have no saved outputs |
| `Circular_Neural_Net_Trading.txt` | An older notebook (27 cells) saved as `.txt` |
| `Circular_Neural_Net_Trading_executed copy.md` | Notebook JSON saved as `.md` |

The saved backtest outputs in the notebook (cells 17 and 23) show
`pred_return = 0`, which comes from the disconnected-readout bug that has since
been fixed. Do not read them as results of the current code.

## The backtest loop

1. Build 10 features from the bars seen so far, z-scored online.
2. Forward pass.
3. Position = `tanh(5 * predicted_return)`, with optional smoothing and trade band.
4. PnL = position x next return - turnover x (commission + slippage).
5. Adam step on readout, input projection and predictive coding
   (graph weights too if `bptt=True`).
6. Hebbian update of the graph weights, gated by dopamine.

The direction head is trained but never used to size trades.

## Running it

```bash
pip install -r requirements.txt pytest matplotlib
```

```bash
python -m pytest tests -q
```

```bash
python scripts/ablation_profitability.py --seeds 42 7 2024
```

`matplotlib` is needed by `sweep_all.py` and the notebook, and `yfinance` for
real data. Neither is listed as a requirement. The experiment scripts write to
`/tmp/`, so results do not persist in the repo.

## State

- All 76 tests pass (run 2026-12-28). The other docs still say 11.
- No demonstrated edge. The default synthetic data is essentially noise, and the
  review reports that the network does not beat simple baselines on the
  stronger-signal data. Those figures were not re-run for this overview.
- `prune()` and `sprout()` are never called by the backtest, and
  `dale_penalty()` is never added to a loss.

## Open issues

Items 1-3 were confirmed by running a small probe.

1. **Dale's law is applied to the wrong axis.** Dynamics computes `h @ A.T`, so
   row `i` of `W` holds neuron `i`'s *incoming* weights. `enforce_dale()` and
   `dale_penalty()` constrain rows, not outgoing weights as documented.
   `connection_stats()` likewise has `in_deg` and `out_deg` swapped.
2. **Early features can be enormous.** With one past sample the z-score divides
   by `1e-8`; values around `2e5` and `6e5` appeared in the first six bars. The
   network trains on these during warmup.
3. **`PPOAgent()` without a network or `n_nodes` crashes** with a `TypeError`.
4. **PPO and A2C ignore the `mode` setting**, so their "fixed" and "attractor"
   sweep rows do not differ by design (found by reading the code).

## Fixed: graph weights now train by backprop (2026-12-28)

`CircularNeuralNetwork` registers `W` and `b` as `graph_W` and `graph_b`, so
`bptt=True`, PPO, A2C and the supervised sweep model now learn the graph. After
each Adam step `constrain_weights()` keeps `W` in [-1, 1] and pruned edges at 0.
With `bptt=False` (the default) the graph is still changed only by the Hebbian
rule. Covered by `tests/test_graph_training.py`.

The notebook's own `CircularNetModel` also trains the graph now but does not call
`constrain_weights()`. Its earlier results, and the ablation and sweep results
that used `bptt` or these models, predate the change.

## Fixed sweep bugs (2026-12-28)

Covered by `tests/test_sweep.py`.

- A2C computed the network output under `torch.no_grad()`, so only the heads
  learned. The advantage is now detached from the policy loss as well.
- The Hebbian wrapper truncated 22 features to 10. `CircularBacktest` now takes
  `n_features` (default 10).
- PPO applied `tanh` twice to actions, which no longer matched their
  log-probability.

Sweep results produced before these fixes are not comparable. `sweep_all.py`
appends to `/tmp/sweep_all_results.csv`, so delete that file before re-running.

## Architecture experiments (2026-12-28)

`scripts/evaluate_architecture.py` trains on the first two thirds of a synthetic
series with a known lag-1 signal and scores the information coefficient (IC) on
the rest. Seeds 10-17 were not used to choose anything.

| Variant (128 nodes) | IC, mean of 8 seeds |
|---|---|
| Baseline | 0.015 |
| `spectral_radius=0.9` | 0.041 |
| Expanded features | 0.036 |
| Both | **0.090** |
| Ridge regression, expanded features | 0.109 |

- The 10 basic features lack the last bar's return, which carries the synthetic
  signal.
- The default initial weights have a spectral radius above 1.5, so the
  recurrence amplifies differences at every step. Values 0.3-0.9 scored alike.
- With no signal (`--predictability 0`, 5 seeds) both stayed near zero.
- Also tried and dropped after 3 seeds: holding the input on at every step, and a
  direct input-to-output path. Neither beat features plus rescaling.
- On this linear signal the network does not beat ridge.

### Nonlinear signals

Same protocol, seeds 10-17, with `--task square` (next return depends on the
squared last return) and `--task interaction` (on last return times volume).
All networks use the expanded features and 15 epochs.

| Model | square | interaction |
|---|---|---|
| Ridge regression | 0.078 | 0.015 |
| MLP (64-32) | 0.143 | 0.166 |
| Circular network, default weights | 0.094 | 0.119 |
| Circular network, `spectral_radius=0.9` | 0.150 | 0.169 |

The rescaled network clearly beats ridge and **ties the MLP**: the differences
of 0.007 and 0.003 are smaller than the seed-to-seed variation. It uses several
times as many parameters, so these tests show no advantage for the graph. Neither
model was tuned beyond choosing 15 or 45 epochs on two other seeds. These tasks
need no memory across bars.

In the online backtest (`features="expanded", spectral_radius=0.9`, 2000 bars,
5 seeds) IC rose from 0.005 to 0.029 and mean net PnL from -0.44 to +0.05, mostly
through lower costs. That is far weaker than offline training, and no real market
data was tested. Both options are off by default.

### Memory across bars

`forward_sequence()` carries the network state from one bar to the next.
`scripts/evaluate_memory.py` uses a signal on the volume three bars ago, which no
feature contains. Its signal is twice as strong as in the tests above (best IC
about 0.5).

`gate="multiply"` scales the remembered state by `1 + W x`, a learned function
of the current bar, initialised at zero. It was added after the ungated network
failed `recall_interaction` on seeds 10-17, so it is scored on new seeds 20-27:

| Model | Parameters | `recall` | `recall_interaction` |
|---|---|---|---|
| Circular network, no memory | 23k | 0.014 | 0.001 |
| Circular network, carried state | 23k | 0.431 | 0.065 |
| Circular network, gated state | 26k | 0.427 | 0.226 |
| GRU, hidden 128 | 58k | 0.393 | 0.273 |

- The gate raises `recall_interaction` on all 8 seeds and costs nothing on
  `recall`.
- The GRU is still ahead on `recall_interaction` (7 of 8 seeds); the gated
  network is ahead on `recall` (7 of 8).
- `gate="keep"` (input decides how much old state survives) did worse on the
  tuning seeds and was not evaluated further.
- Settings were chosen per model and task on seeds 0 and 1; see `SETTINGS` in the
  script. The gated network needs 30 epochs for `recall_interaction`, the GRU 10.
- Carried state and gates are off by default and not wired into
  `CircularBacktest`.

## Real market data (2026-12-28)

`scripts/fetch_real_data.py` then `scripts/evaluate_real.py`. Walk-forward over
the last 60% of each series in four blocks, expanded features, 3 seeds, settings
taken from the synthetic work, 15 bp cost per unit of position changed.

Markets: S&P 500 and Nasdaq (daily, 1999-2018), Google (daily, 2004-2013),
BTC and ETH (daily, 2018-2025), EUR/USD (hourly, 2017-2018).

IC is averaged over all six. Sharpe ratios are annualized and averaged over the
five daily markets.

| Model | IC | Sharpe before costs | Sharpe after costs |
|---|---|---|---|
| Buy and hold | - | 0.47 | **0.47** |
| Ridge regression | 0.039 | 0.35 | -0.40 |
| MLP | 0.050 | 0.49 | -0.30 |
| GRU | 0.055 | 0.58 | -0.14 |
| Circular network | 0.050 | 0.54 | -0.17 |
| Circular network, carried state | 0.044 | 0.43 | -0.35 |
| Circular network, gated state | 0.050 | 0.57 | -0.23 |
| Online backtest, default | 0.000 | 0.04 | -0.50 |
| Online backtest, expanded + radius 0.9 | -0.010 | -0.13 | -0.51 |

- **Nothing beats buy and hold after costs.** Offline models change their position
  by about 0.4 per bar, and costs swamp a weak signal.
- The circular network is level with the MLP and GRU. Single-market IC has a
  noise band of about +/-0.04 to 0.06, far wider than these gaps.
- Memory and gating, which helped on synthetic tasks, add nothing here.
- The online backtest shows no signal. The settings that helped it on synthetic
  data did not transfer.
- EUR/USD is left out of the Sharpe columns: 15 bp per trade is far too high for
  hourly currency trading and gives Sharpe ratios near -60.
- Not tested: tuning on real data, lower cost levels, turnover control for the
  offline models, or a portfolio across markets.

### Second run: Yahoo Finance, ten years to December 2026

Same protocol on SPY, QQQ, IWM, GLD, TLT, BTC-USD and ETH-USD (daily).

| Model | IC | Sharpe before costs | Sharpe after costs |
|---|---|---|---|
| Buy and hold | - | 0.38 | **0.38** |
| Ridge regression | 0.043 | 0.30 | -0.80 |
| MLP | 0.059 | 0.44 | -0.58 |
| GRU | 0.065 | 0.74 | -0.27 |
| Circular network | 0.068 | 0.53 | -0.40 |
| Circular network, carried state | 0.062 | 0.61 | -0.50 |
| Circular network, gated state | 0.059 | 0.62 | -0.51 |
| Online backtest, default | -0.003 | 0.04 | -1.06 |
| Online backtest, expanded + radius 0.9 | 0.014 | 0.29 | -0.53 |

The conclusion matches the first run: nothing beats buy and hold after costs, and
the circular network is level with the standard networks. The improved online
settings lose less than the default here, unlike in the first run.

**Warning: do not use Yahoo's daily `EURUSD=X`.** Its close is practically the
same as its open (median gap 0.6% of the day's range), while high and low cover
later prices. Features built from high and low therefore leak the next close:
every model, ridge included, scored an IC of 0.69-0.79. It is excluded above.
`experiments/sweep_all.py` and `optimize_best.py` still include it, so their
EUR/USD results are not valid.

### Trading less often

`scripts/reduce_turnover.py` tries 60 rules (position smoothing, a no-trade band,
trading every k-th bar) on the saved offline signals. Each model's rule is chosen
on the first half of the test period and scored on the second. Net Sharpe on that
second half:

| | Yahoo, 7 markets | | | First set, 5 markets | | |
|---|---|---|---|---|---|---|
| Model | 15 bp, every bar | 15 bp, slowed | 2 bp, slowed | 15 bp, every bar | 15 bp, slowed | 2 bp, slowed |
| Ridge | -1.00 | 0.08 | 0.00 | -0.81 | -0.27 | 0.18 |
| MLP | -0.81 | 0.04 | 0.13 | -0.53 | 0.15 | 0.46 |
| GRU | -0.47 | 0.10 | 0.50 | -0.40 | -0.28 | 0.55 |
| Circular | -0.63 | -0.14 | 0.12 | -0.46 | 0.22 | 0.57 |
| Circular, carried state | -0.82 | -0.06 | 0.25 | -0.77 | -0.19 | 0.23 |
| Circular, gated state | -0.66 | -0.02 | 0.36 | -0.70 | -0.37 | 0.36 |
| Buy and hold | 0.55 | 0.55 | 0.55 | 0.93 | 0.93 | 0.93 |

- At 15 bp, slowing mostly removes the losses by nearly stopping trading
  (positions move 0.000-0.03 per bar). What is left is around zero.
- At 2 bp the signals are mostly positive but none beats buy and hold.
- Positions average close to zero, so these results are not hidden buy and hold.
- No model is consistently best.

## Ranking many assets, with other markets as inputs (2026-12-29)

`scripts/fetch_etf_panel.py`, `evaluate_cross_section.py`,
`report_cross_section.py`. 49 ETFs (sectors, countries, bonds, commodities,
currencies). Models rank them by expected return over 5 or 20 days; the
portfolio is long the top and short the bottom. Refit every two years, test
2013-2026, 3 seeds averaged, settings not tuned on this data.

Sharpe ratios, annualized. "Own" uses only each asset's history; "+ markets"
adds recent moves in SPY, TLT, gold, dollar, oil, high yield and emerging
markets.

| Strategy | Days | IC | Before costs | After 5 bp |
|---|---|---|---|---|
| Circular, own | 20 | 0.053 | 0.35 | 0.29 |
| Circular, + markets | 20 | 0.027 | 0.03 | -0.07 |
| MLP, own | 20 | 0.040 | 0.18 | 0.10 |
| MLP, + markets | 20 | 0.026 | 0.03 | -0.08 |
| Ridge | 20 | 0.031 | 0.03 | -0.02 |
| Circular, own | 5 | 0.043 | 0.33 | 0.09 |
| Circular, + markets | 5 | 0.034 | 0.26 | -0.02 |
| MLP, own | 5 | 0.045 | 0.34 | 0.06 |
| MLP, + markets | 5 | 0.040 | 0.38 | 0.07 |
| Ridge | 5 | 0.036 | 0.21 | -0.01 |
| 12-month momentum rule (no model) | 5 | 0.039 | 0.30 | 0.24 |
| SPY buy and hold | - | - | - | 0.87 |

- **Ranking finds a signal.** IC is positive, with t-statistics of 3-5 at 5 days
  and for the circular network at 20 days. This is the most consistent evidence
  of predictability in any experiment here.
- **It is too weak to matter.** No portfolio is clearly above zero after costs: a
  Sharpe ratio over 14 years has a standard error of about 0.27.
- **Other markets as inputs did not help**, and mostly hurt at 20 days.
- The best model is about level with a one-line momentum rule. It is also the
  best of 12 combinations, and fell from 0.59 (first half) to 0.17 (second).
- The portfolios correlate 0.25-0.6 with SPY, so they would not have improved a
  plain SPY holding.
- Not modelled: borrow fees for short positions. The ETF list was chosen today
  from funds that still exist.

## Research-based indicators and objectives (2026-12-29)

**Added:** volatility-scaled returns, MACD, 52-week high, seasonality, long-run
reversal, illiquidity, market sensitivities and VIX/rate state
(`nn_trading/indicators.py`); learning-to-rank and Sharpe-ratio objectives, early
stopping and inverse-volatility sizing (`scripts/research_strategy.py`); 28 extra
ETFs to learn from and 28 held back.

Sources, known from search summaries and background knowledge (the papers could
not be opened from this environment): Lim, Zohren and Roberts (arXiv
1904.04912), Poh et al. (arXiv 2012.07149), Gu, Kelly and Xiu (NBER w25398),
McLean and Pontiff (2016).

**Protocol:** about 90 variations were compared on 2013-2019. Five recipes and
one combination were then fixed and committed (`scripts/final_check.py`) before
a single run on 2020-2026 and on the held-back ETFs. Sharpe after 5 bp:

| Recipe | 2013-2019 (chosen on) | 2020-2026 | Held-back ETFs |
|---|---|---|---|
| Hold everything, equal risk | 0.68 | **0.58** | **0.54** |
| Trend: MLP, Sharpe objective | 1.18 | 0.26 | 0.36 |
| Trend: circular network | 0.77 | 0.22 | 0.42 |
| Rank: decision trees | 0.65 | 0.41 | 0.36 |
| Rank: circular network | 0.50 | 0.37 | 0.29 |
| Rank: circular, previous features | 0.19 | 0.06 | -0.34 |
| Combined (trend MLP + rank trees) | - | 0.36 | 0.41 |

- **Nothing beat holding everything.** After removing what moves with that
  benchmark, the remaining Sharpe ratios are between -0.44 and +0.15, all within
  noise (standard error about 0.3-0.4).
- The development lead was mostly selection luck or did not persist.
- **The new indicators did help:** the same circular ranking model scored higher
  with them than with the previous features in all three periods.
- The circular network was not the best model in any development comparison.
- Both checks are now used up. Further tuning needs new data to judge it.

## Rule-based improvements to holding everything (2026-12-29)

`scripts/improved_portfolio.py`: nothing is fitted, and the textbook settings
were committed before any results were computed. After 5 bp costs, **in excess
of the T-bill rate**. 2000-2006 had not been used by any earlier experiment.

| | Sharpe | | | Worst fall (%) | | |
|---|---|---|---|---|---|---|
| | 2000-06 | 2007-12 | 2013-26 | 2000-06 | 2007-12 | 2013-26 |
| Hold everything, equal risk | 0.36 | 0.35 | 0.39 | -22 | -16 | -15 |
| + 12-month trend filter | 0.45 | 0.30 | 0.38 | -14 | -8 | -11 |
| + volatility targeting | 0.16 | 0.34 | 0.24 | -42 | -25 | -24 |
| + both | -0.07 | 0.31 | 0.22 | -50 | -25 | -28 |
| SPY only | -0.01 | 0.17 | 0.78 | -52 | -56 | -34 |

- **The trend filter is the one useful change:** the worst fall shrank by about a
  quarter to a half in all three periods, with a similar Sharpe ratio. Return
  was lower, because volatility was lower too.
- Volatility targeting did not help.
- SPY alone was far ahead in 2013-2026 and far behind before that.
- Sharpe ratios earlier in this file do **not** subtract the T-bill rate, so they
  are higher than these, most of all for 2023-2026.
- The ETF list was chosen today, and few funds existed in 2000 (28 of 105).

## Attempted improvements to the best ranking model (2026-12-29)

Tried on 2013-2019 only, against the decision-tree ranker (Sharpe 0.65 after
5 bp): volatility-adjusted targets (`--target risk`, 0.13), several horizons at
once (`--target multi`, 0.29 trees, 0.32 circular, 0.02 ridge) and averaging
models (trees + circular 0.65, adding ridge 0.63, multi-horizon averages
0.29-0.35). **Nothing improved on it**, so the model is unchanged and no further
ETFs were spent on testing.

## Research-based portfolio rules (2026-12-29)

`scripts/research_portfolio.py`: trend over 1, 3 and 12 months (`blend`, after
Hurst, Ooi and Pedersen) and equal risk per asset class (`classes`, after Asness,
Frazzini and Pedersen). Rules were committed before a single run on 1988-1999
mutual funds, which no experiment had used. Sharpe ratio / worst fall:

| | 1988-99 funds (fresh) | 2000-06 | 2007-12 | 2013-26 |
|---|---|---|---|---|
| Hold everything | 1.08 / -15% | 0.36 / -22% | 0.35 / -16% | 0.39 / -15% |
| 12-month trend | 1.13 / -11% | 0.45 / -14% | 0.30 / -8% | 0.38 / -11% |
| Blend | 1.23 / -9% | 0.32 / -15% | 0.29 / -8% | 0.30 / -9% |
| Classes | 1.06 / -15% | 0.13 / -22% | 0.86 / -11% | -0.03 / -15% |
| Classes + blend | 1.18 / -10% | -0.01 / -15% | 0.81 / -5% | -0.15 / -10% |

- **No rule reliably raises the Sharpe ratio.** On the fresh test every 95%
  interval for the difference from holding everything includes zero.
- **Trend rules do cut the worst fall** in all four periods, at some cost in
  return. The blend is not clearly better than the plain 12-month rule.
- **Equal risk per class is not robust:** good in 2007-2012, significantly worse
  in 2013-2026.
- 1988-1999 was a strong market, and the funds were picked because they have long
  histories, so their levels are flattered.
- The paper-trading rule is unchanged (12-month trend).

## Feature engineering on the ranking model (2026-12-29)

Added to the decision-tree ranker, one group at a time (`--groups`), 2013-2019,
Sharpe after 5 bp:

| Features | Sharpe |
|---|---|
| Current set | 0.59 |
| + similar assets' recent moves (`peers`) | 0.60 |
| + daily high-low range (`range`) | 0.57 |
| + overnight and intraday returns (`overnight`) | 0.53 |
| + market-adjusted momentum (`residual`) | 0.39 |
| + all four | 0.26 |

- **No group helped.** Adding all of them hurt most.
- The current model scored 0.65 on an earlier download of the same prices. The
  inputs are almost identical and the two sets of scores correlate 0.994, so
  differences of about 0.06 here are noise.
- The 30 `fresh` ETFs (`scripts/fetch_etf_panel.py`) were fetched to test a
  winner, have not been scored, and remain unused.

## A tradeable version: 10 ETFs, monthly (2026-12-29)

`scripts/simple_portfolio.py` applies the trend rule to SPY, IWM, EFA, EEM, IEF,
TLT, LQD, GLD, DBC and VNQ, rebalanced monthly. The list was committed before
running. After 5 bp, above cash:

| | 2007-12 Sharpe / worst fall | 2013-26 Sharpe / worst fall |
|---|---|---|
| 105 ETFs, daily, trend | 0.30 / -8% | 0.38 / -11% |
| 10 ETFs, monthly, trend | 0.91 / -5% | 0.39 / -12% |
| 10 ETFs, monthly, no filter | 0.87 / -11% | 0.37 / -16% |

- It matches the large version in 2013-2026 with far fewer positions and about a
  third of the trading.
- Its 2007-2012 lead appears without the filter too, so it comes from the asset
  mix (more government bonds and gold), and is not expected to repeat.
- The trend filter again lowers the worst fall (by about half, then a quarter).
- Both periods have been seen before in other experiments.

## Fast trading (2026-12-29)

`scripts/fast_strategies.py`, published short-horizon effects with fixed
settings. Sharpe ratio before costs and after costs per unit traded:

| 2017-2026 | 0 bp | 1 bp | 2 bp | 5 bp | Break-even |
|---|---|---|---|---|---|
| Daily reversal, 77 ETFs, trade at the signal's close | 1.14 | 0.78 | 0.42 | -0.67 | 3.2 bp |
| Same, trade at the next open | 0.87 | 0.50 | 0.12 | -1.01 | 2.3 bp |
| Same, trade at the next close | 0.10 | -0.28 | -0.65 | -1.78 | 0.3 bp |
| Overnight hold, 7 liquid ETFs | 0.89 | 0.38 | -0.13 | -1.65 | 1.8 bp |
| Intraday momentum, 7 liquid ETFs (2024-02 on) | 0.21 | -2.29 | -4.79 | -12.30 | 0.1 bp |

- Reversal is the only candidate. It needs all-in costs (spread, fees, impact)
  well under 2-3 bp per trade, and it trades about its full book daily.
- 2007-2016 was a little stronger (break-even 4.2 bp at the signal's close,
  2.7 bp at the next open).
- Short borrowing costs are not included. Part of the gross reversal may be
  noise in closing prices that cannot actually be traded.
- On the 7 most liquid ETFs, next-open reversal broke even at 0.7 bp
  (2007-2016) and 2.0 bp (2017-2026).
- The circular network was not re-run at this horizon.

### Executable version (costs under 1 bp)

`scripts/fast_executable.py`: daily reversal on the 30 ETFs with the most dollar
volume the year before. Sharpe ratio:

| | 0 bp | 1 bp | 2 bp | Break-even |
|---|---|---|---|---|
| 2024-02 on: signal 15:30, trade in closing auction | 0.86 | 0.54 | 0.21 | 2.7 bp |
| 2008-2016: signal close, trade next open | 0.89 | 0.59 | 0.30 | 3.0 bp |
| 2017-2026: signal close, trade next open | 1.14 | 0.82 | 0.50 | 3.6 bp |

- The 15:30 version is the realistic one, but has only 720 days: its standard
  error is about 0.7, so it is **not distinguishable from zero**.
- At 1 bp it made about 6% a year (15:30 version) to 9% (2017-2026) on a book
  of 1 (half long, half short), before short borrowing fees and market impact.
- Half of a one-cent spread is a median 0.5 bp on these ETFs, under 1 bp for 25
  of 30. Spreads at the time may have been wider than one cent.
- The ETF list was chosen today.

### Changes tried on the reversal

`scripts/reversal_improvements.py`; settings and pass rule committed before the
run. Next-open trading, break-even cost in bp (Sharpe at 1 bp):

| | 30 liquid, 2008-16 | 30 liquid, 2017-26 | 58 new, 2008-16 | 58 new, 2017-26 |
|---|---|---|---|---|
| Current rule | 3.0 (0.59) | 3.6 (0.82) | 1.3 (0.14) | 2.3 (0.50) |
| Residual reversal | 2.0 (0.32) | 2.5 (0.49) | 1.0 (-0.03) | 1.1 (0.04) |
| Sized by VIX | 3.7 (0.61) | 3.9 (0.73) | 1.9 (0.28) | 2.4 (0.45) |

- Residual reversal is worse everywhere.
- VIX sizing passes the pre-set rule (higher break-even in all four), but its
  Sharpe at 1 bp is **lower in 2017-2026**; the gain is from taking more risk on
  high-return days. `paper_reversal.py score` reports it next to the current
  rule, which is unchanged.

### Second data source: Massive

`scripts/massive_reversal.py` reruns the 15:30 reversal on Massive (formerly
Polygon.io) bars. 491 shared days, 2025-01 to 2026-12, Sharpe ratio:

| Prices | 0 bp | 1 bp | 2 bp | Break-even |
|---|---|---|---|---|
| Massive | 0.72 | 0.42 | 0.13 | 2.5 bp |
| Yahoo | 0.75 | 0.45 | 0.16 | 2.6 bp |

The result is not a quirk of one vendor. It does not make it significant: two
years is too short, and both show the same market days. The free Massive plan
has two years of bars and no bid/ask quotes. Its daily bars must be dated by UTC
date (`fetch_massive.trading_date`).

### Ten years on Alpaca data, with measured spreads

`scripts/alpaca_reversal.py`: the 15:30 rule, filled at the close, on
consolidated (SIP) bars 2016-01 to 2026-12. The method was committed before
downloading; 2016-2023 had not been used for this rule.

| Sharpe ratio | 0 bp | 1 bp | Measured half spread | Break-even |
|---|---|---|---|---|
| 2016-2023 | 0.84 | 0.51 | 0.52 | 2.55 bp |
| 2024-2026 | 0.66 | 0.33 | 0.44 | 2.0 bp |
| 2016-2026 | 0.79 | 0.46 | 0.50 (about 5% a year) | 2.4 bp |

- It held up on the unused years, but it is weak and uneven: negative before
  costs in 2020, 2022 and 2026. At 0.50 over 11 years it is only about 1.7
  standard errors from zero.
- Half spread at 15:59 averaged 0.94-1.14 bp in 2016-2017 and 0.57-0.66 bp
  since 2023 (mean of ETF medians, sampled quarterly). Orders in the closing
  auction do not cross this spread.
- Charging measured spreads was added after the first results.
- Not included: short borrowing fees, price impact. The ETF list was chosen
  today.

## Time-series transformer (15:30 trade)

`scripts/transformer.py`: a small transformer (2 layers, 20-day window, 23
features known at 15:30) trained on 135 ETFs from Alpaca, tested walk-forward on
2019-2026 and traded on the 30 liquid ETFs. Sharpe after measured half spreads:

| | First run | Cash-like funds removed from target |
|---|---|---|
| Reversal rule, same days | 0.31 | 0.31 |
| Transformer | 0.14 | 0.05 |
| Half of each | 0.37 | 0.32 |

- **No improvement** over the reversal rule by the rule fixed before training
  (95% intervals of the differences include zero).
- In the first run SHV and SHY, whose interest divided by near-zero volatility
  looked like predictability, inflated the stopping score to 0.13 in one fold.
  The second run fixes that; it was changed after seeing the first result.
- `scripts/transformer_big.py` (many stocks, more indicators) is not done yet.

## Local dashboard

`start.command` on a Mac, or `pip install -r dashboard/requirements.txt` and
`python -m dashboard.app`, then http://127.0.0.1:8050. It listens on your
computer only.

**Trade** connects models to an Alpaca paper account.

- `trading_models/*.py` holds the models: one file, one `predict(data)` that
  returns a prediction per symbol. `_template.py` explains the inputs. Files are run
  in a separate process each time, so edits need no restart.
- A model only predicts; `dashboard/positions.py`, the built-in trader, decides
  the positions. The standard test is meant to call the same function. `OUTPUT`
  (in a notebook: `output` in the class) names the kind of prediction:
  `"up_down"`, `"probability"`, `"expected_return"`, `"scores"` or `"weights"`.
  The rule for each is in the docstring of `positions()`. All "up" means fully
  bought; `falls = "cash"` holds cash instead of selling short. A wrong or
  unclear prediction, such as 0 for up or down, stops with an error.
- A preview shows every order. Sending is refused if the market is closed, the
  preview is over 10 minutes old, orders are still open or positions changed.
- Orders are whole-share market orders, now or in the closing auction (accepted
  until 15:50 New York). Alpaca refuses an order that crosses from long to short,
  so a flip first closes at the market price, also in closing-auction mode.
- Only symbols the dashboard traded, or the model names, are touched.
- Automatic trading is off by default. It trades once a day, a chosen number of
  minutes before the close, and needs the computer awake.
- Current prices come from IEX, the free real-time feed, so a rarely traded ETF
  can have an old price; history is consolidated (SIP).
- Prices, keys, settings and the full record of each run (scores included) are in
  `data/trading/`, which is not committed. The live-account address is not in the
  code.
- `reversal_1530.py` reproduces `paper_reversal.py`: for 2026-12-29 it chose the
  same 30 ETFs with weights correlated 0.99995 (Alpaca instead of Yahoo closes).

Paper fills ignore price impact, and there are no borrowing fees or dividends.

**Test lab** opens Jupyter with a ready-made notebook (`notebooks/`). The data and
the standard test come from the `trading_lab` package. "Set up the lab" installs
Jupyter, PyTorch and scikit-learn in `.venv` once.

- "Use for paper trading" copies the notebook's `# MODEL` cell to
  `trading_models/`. It then trades what the test scores: the 30 most traded ETFs,
  long and short in proportion to the score, in the closing auction.
- Only models with `predict(self, data)` can be exported so far. If they have
  `fit(self, data)`, they are trained on first use and again every two years.
- The paper keys are passed to Jupyter, so notebooks can download prices.

**Model tests** shows `model_tests/results.jsonl`, one JSON line per tested model,
failures included. The fields are listed in `dashboard/model_tests.py`.

**Backtests** compares the rule-based strategies on Yahoo prices, downloaded from
that tab. **Signal log** shows the records described next.

## Paper trading

`scripts/paper_trade.py log` records the trend-filter and benchmark holdings in
`paper_trading/log.jsonl`; `score` compares them on days after each record.
Run `log` about once a month and commit the file, so the dates can be checked.
Holdings stay fixed between records, and no orders are placed. First record:
2026-12-29. The difference is mainly in drawdowns, so expect to need a falling
market, and probably years, before the two can be told apart.

`scripts/paper_reversal.py log` does the same for the daily reversal. It runs
on weekdays between 15:30 and 15:50 New York time, refuses at any other time,
and appends to `paper_trading/reversal.jsonl`; `score` marks finished records at
0, 1 and 2 bp. It assumes fills at the closing price, so it tests the signal
forward in time but **not** real spreads, slippage or borrowing fees; those need
a broker's paper account or real orders. First record: 2026-12-29.

## Suggested reading order

`backtest.py` → `cnn.py` → `dynamics.py` / `graph.py` → `PROFITABILITY_REVIEW.md`
→ `experiments/sweep_all.py`.
