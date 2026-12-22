# Profitability Review — How This Model Could Become Profitable

A code-level review of the trading pipeline plus controlled experiments
(`scripts/ablation_profitability.py`) run on the notebook's baseline
configuration (synthetic OHLCV, `n_bars=500`, `n_nodes=256`, `steps=8`,
seeds 42 / 7 / 2024, commission+slippage = 15 bp per unit turnover).

## Executive summary

Four findings, in order of importance:

1. **The model was disconnected from the market.** The default
   `output_lobe=-1` matched no lobe, so `ReadoutHead` built a `Linear(0, 1)`.
   Predictions were a learned constant (≈ the running mean of returns),
   gradients never reached `input_proj`, and the model could not trade on
   features at all. This fully explains the notebook result
   (`ret_loss = 0.0001 = (0 − 0.01)²`, `pred_return ≡ 0`). **Fixed.**
2. **The default synthetic benchmark contains no detectable signal.**
   Theoretical best lag-1 R² at `predictability=0.05` is **9 × 10⁻⁹**;
   measured lag-1 autocorrelation over 100 seeds is −0.001 ± 0.040
   (exactly white noise, std = 1/√n). **No model — not this one, not any —
   can be profitable on it.** Profitability cannot be demonstrated, or
   tuned for, until the benchmark has a detectable edge.
3. **Turnover destroys the (now-connected) model.** Once the readout works,
   the position jumps every bar: total turnover ≈ 250 over 500 bars →
   **costs ≈ 0.35–0.40, i.e. ~35 % of notional**, dwarfing any gross edge.
   EMA position smoothing (`pos_smooth=0.1`) cuts turnover and costs by
   **92 %**, and on a detectable signal it is the only configuration that is
   net-positive in all/most seeds (mean +0.32 vs −1.1 … −1.3 unsmoothed).
4. **Even with a detectable signal, predictions barely correlate with
   outcomes** (IC ≈ 0.01–0.09 vs ~0.13 achievable). The learning setup —
   per-bar Adam at `lr=1e-3`, loss terms imbalanced by 3–4 orders of
   magnitude, no horizon beyond 1 bar — is not extracting the available edge.

The rest of this document is the prioritized roadmap.

---

## Tier 0 — Fixed in this branch (verified)

| Change | Where | Evidence |
|---|---|---|
| Readout selection: negative index counts from the end (`-1` → last lobe), empty selection raises `ValueError` | `nn_trading/readout.py` | Reproduces notebook baseline exactly when broken (`−0.00154` seed 42); predictions now depend on inputs; grad reaches `input_proj` |
| `warmup` argument wired into `run()` — first N bars learn but stay flat | `nn_trading/backtest.py` | Was accepted and silently ignored |
| Optional `trade_band` (skip moves smaller than costs), `pos_smooth` (EMA), `pnl_loss_weight` (differentiable net-PnL term) — all default-off | `nn_trading/backtest.py` | Ablation results below |
| Evaluation metrics: `ic`, `gross_pnl`, `total_costs`, `mean_abs_position` in `summary()` | `nn_trading/backtest.py` | Net/gross split shows costs as the dominant term |
| Regression tests for the readout bug | `tests/test_forward.py` | 11/11 tests pass |

Reproduce: `python scripts/ablation_profitability.py --seeds 42 7 2024`.

### Ablation, weak signal (default `predictability=0.05`, 500 bars)

mean total PnL across 3 seeds (buy-and-hold ≈ −0.06, momentum ≈ −0.29, all ≈ noise):

| config | mean PnL | mean costs | turnover | note |
|---|---|---|---|---|
| 0 broken readout (old) | −0.002 | 0.0007 | 0.5 | constant predictor, "safe" because it never trades |
| 1 readout fixed | −0.43 | 0.35 | ~240 | gross ≈ 0, costs dominate |
| 2 + warmup | −0.32 | 0.31 | ~205 | |
| 4 + band 0.05 | −0.36 | 0.35 | ~230 | band too small vs. jump size — barely binds |
| 7 + smoothing (EMA 0.1) + band 0.02 | **−0.025** | **0.032** | **~21** | costs −92 %; PnL ≈ 0 = correct for signal-free data |

### Ablation, detectable signal (`predictability=5.0` → theoretical lag-1 R² ≈ 1.7 %, 2000 bars)

| config | seed 42 | seed 7 | seed 2024 | mean | mean costs |
|---|---|---|---|---|---|
| 1 readout fixed | −1.33 | +1.02 | −1.18 | −0.50 | 1.03 |
| 2 + warmup | −0.46 | −0.80 | +1.54 | +0.09 | 1.33 |
| 6 lr+band+pnl-loss | −1.61 | −1.99 | −1.16 | −1.59 | 1.59 |
| **7 smoothing** | **+0.30** | **−0.13** | **+0.78** | **+0.32** | **0.13** |
| buy & hold (ref.) | +2.27 | +0.76 | +2.92 | +1.98 | — |
| momentum (ref.) | −1.06 | +2.87 | +0.51 | +0.77 | — |
| online ridge (ref.) | +0.01 | +0.09 | +0.02 | +0.04 | — |

Take-aways: costs are the single largest PnL term for the NN configs;
smoothing converts −0.50 → +0.32; the NN does not yet beat simple
baselines, and `pnl_loss_weight=100` (untuned) *increased* churn — the
weight must be calibrated against the MSE terms.

---

## Tier 1 — Make the evaluation able to tell skill from luck (do this first)

You cannot tune for profitability on a benchmark that has none.

1. **Fix the synthetic generator's SNR.** `synthetic_ohlcv(predictability=…)`
   needs `~5.0` (R² ≈ 1.7 %) for pipeline tests to be meaningful; keep a
   `predictability≈ 0` setting as a *null test* — a correct pipeline must
   show PnL ≈ 0 there, not profit.
2. **Raise sample sizes.** 500 bars gives a PnL standard deviation of
   ~0.1 — results of ±0.3 are indistinguishable from luck. Use ≥ 5 000
   bars for synthetic runs; report mean ± std over ≥ 10 seeds
   (`torch.manual_seed` too — weight init was unseeded before).
3. **Always report the full metric set**: IC (pred vs realized), gross and
   net PnL, turnover, costs, win rate, max drawdown, annualized Sharpe —
   now in `summary()`. A strategy that is gross-positive and net-negative
   is a cost problem, not a model problem (this was exactly the case here).
4. **Baseline gate**: a config only "wins" if it beats buy-and-hold,
   sign-momentum, and online ridge *net of the same costs*
   (`baseline_strategies()` in the ablation script).
5. **Walk-forward on real data**: fit on years 1–2, validate year 3, test
   year 4+; never select hyperparameters on the test window. Use block
   bootstrap for confidence intervals on Sharpe/IC.

## Tier 2 — Cost and turnover control (the dominant real PnL lever)

With a working readout, costs were ~35 % of notional over 500 bars.

1. **Position smoothing is now implemented** (`pos_smooth=0.1`): −92 %
   turnover/costs in our runs. This should be the default posture for any
   high-frequency update loop.
2. **Trade band** (`trade_band`) — set it from the cost model, not
   arbitrarily: only trade when the expected edge of the move exceeds
   `cost_rate × turnover`, i.e. band ≳ 2 × (commission+slippage) adjusted
   for position size. Our 0.05 band barely bound because raw `tanh`
   outputs jump by > 0.05 per bar — smooth *first*, then apply the band.
3. **Calibrate the sizing map.** `tanh(pred × 5)` was tuned by guesswork;
   at calibrated predictions (|pred| ~ 1 %) it yields positions ~5 % and
   near-zero turnover; at the current uncalibrated scale it saturates. Size
   from the prediction relative to its own rolling std (a z-scored signal),
   and vol-target: `position ∝ edge / rolling_vol`.
4. **Cost-aware objective**: `pnl_loss_weight` adds a differentiable
   net-PnL term — directionally right (gross PnL improved) but the weight
   must be tuned against `ret_loss` scale; a sensible starting point is
   `weight ≈ Var(return)⁻¹` so both terms are O(1).
5. **Realistic cost model**: constant 15 bp is either too generous (large
   caps) or too harsh (crypto taker fees). Model spread + slippage as a
   function of participation, and validate the ranking of configs across
   at least three fee tiers.

## Tier 3 — Learning signal and optimization

1. **Rebalance the loss terms.** Measured magnitudes: `ret_loss ≈ 1e-4`,
   `dir_loss ≈ 0.69`, `pc_loss ≈ 0.91`. The features are shaped almost
   entirely by the auxiliary tasks; the return objective is a rounding
   error. Normalize each term by its scale (e.g. divide `ret_loss` by
   `Var(return)`, keep `pc_weight` after normalization).
2. **Better targets than raw 1-bar return:**
   - **Multi-bar horizon** (5–20 bars): SNR grows ~√h against noise that
     does not, and turnover falls mechanically.
   - **Vol-normalized returns** (`r / σ_rolling`): makes the regression
     target stationarity across regimes.
   - **Thresholded direction**: classify `sign(r)` only when `|r| > cost`,
     else a "no trade" class — aligns the head with what trading needs.
3. **Per-bar Adam at 1e-3 is too hot**: predictions jump bar-to-bar, which
   is what drives the churn. Options: lower `lr` (1e-4…1e-5), update every
   k bars on a mini-batch, or freeze `input_proj` after warm-up and train
   only the readout. Our single-shot `lr` sweep was inconclusive — needs the
   longer-series protocol from Tier 1 to tune properly.
4. **Dopamine as reward-prediction error.** `hebbian_loss_dopamine()`
   (reward − baseline) exists but is unused; the current signal is a raw
   20-bar Sharpe whose sign flips ~half the time, making the Hebbian term
   mostly noise. Use clipped RPE with a longer baseline window, and log how
   much variance in `W` the Hebbian term explains vs. the Adam terms.
5. **Decide the BPTT question.** Today `bptt=False` means graph weights
   evolve only through the noisy Hebbian channel while Adam trains
   readout/input_proj. Ablate: (a) Hebbian-only, (b) Adam-only on `W`,
   (c) hybrid — measure IC and edge-count drift for each.
6. **Predictive-coding weight** (`pc_weight=0.1`) is currently a hidden
   regularizer whose loss dwarfs the trading loss; treat it as a tuned
   hyperparameter, and verify that removing it does not collapse the
   dynamics (attractor settling may need it).

## Tier 4 — Information (features and breadth)

10 hand-rolled features are thin even for the weak-signal synthetic case:

1. **Multi-timeframe features**: returns/vol at 1 h, 1 d, 1 w; ATR,
   MACD/histogram, drawdown from running max, distance from MA, realized
   vol-of-vol, volume delta (not just z-score), overnight vs. intraday
   return split.
2. **Regime labels**: volatility regime (high/low vol), trend vs. chop,
   correlation-to-market — let lobes specialize (this is what the lobe
   structure is for) and gate trading on regime ("only trade when the edge
   exceeds costs" — regimes where it doesn't → flat).
3. **Cross-sectional / panel training**: one symbol at a time throws away
   the largest free source of samples. Train on many instruments jointly
   (asset embedding as input), predict *relative* returns — this is the
   standard route from "noisy 1-bar prediction" to something learnable.
4. **Feature hygiene**: the online z-score reuses all history (fine), but
   the first ~50 bars are degenerate — the new warm-up handles that;
   also winsorize features before z-scoring (a single volume spike
   otherwise zeroes everything for a window).

## Tier 5 — Graph/dynamics housekeeping (dead code that the architecture promises)

1. **Structural plasticity never runs in the backtest.** `ARCHITECTURE.md`
   promises "periodic prune (weak edges die) / sprout (new random edges)",
   but `CircularBacktest.step()` only calls `refresh_mask()`; `prune()`'s
   `threshold=0.05` is never applied and `sprout()` is never called (edge
   counts in the notebook are flat: 26 178 → 26 178). Either wire
   `net.prune()/net.sprout()` on a period, or delete the claim.
2. **Dale's law is off by default and the soft penalty is never added to
   any loss** (`dale_penalty()` unused; `hard_dale=False`). Pick one and
   use it — hard clamping each bar is a no-op cost if the Hebbian term
   respects tags anyway.
3. **Untested readout/dynamics modes**: `time_average=True` and
   `mode="attractor"` are implemented but never ablated; time-averaged
   readout should reduce bar-to-bar prediction jitter (i.e. churn) — a
   cheap test given the harness above.
4. **Monitoring**: `unconnected_neurons()` exists but nothing tracks
   degree distribution / dead lobes over a run; add these to `summary()`
   — a collapsing graph is a leading indicator of a dying strategy.

## Tier 6 — Realism before capital

1. Run the whole grid on real data (yfinance CSV loaders exist) under
   walk-forward splits; expect far weaker results than synthetic — that is
   information, not failure.
2. Stress the cost model (2× fees, 3× slippage, gap fills at the open
   rather than the close) and require the config ranking to stay stable.
3. Paper-trade the frozen config for weeks before any live capital;
   monitor live IC vs. backtest IC — divergence is the earliest warning
   that the edge was fit, not found.

---

## Honest baseline expectation

Next-bar prediction at daily frequency is among the hardest, lowest-SNR
targets in finance; even a true lag-1 autocorrelation of 0.13 (our strong
synthetic case) yields a raw IC of ~0.13 *before* costs. The realistic
path to profitability for this architecture is therefore:

**many small, partially-canceling edges + long horizons + cross-sectional
breadth + turnover low enough that costs are a fraction of the edge** —
not a single heroic 1-bar forecast. The code now reports every quantity
needed to measure progress toward that (IC, gross vs. net, turnover,
costs); Tier 1 (evaluation) is the prerequisite for every other tier.

## Reproducing

```bash
python -m venv .venv && .venv/bin/pip install torch numpy pandas pytest
.venv/bin/python -m pytest tests/ -q                    # 11 pass
.venv/bin/python scripts/ablation_profitability.py \
    --seeds 42 7 2024 --n-bars 500                      # weak signal
.venv/bin/python scripts/ablation_profitability.py \
    --seeds 42 7 2024 --n-bars 2000 --predictability 5.0 \
    --configs 1_fixed 2_warmup 6_combo 7_smooth         # detectable signal
```
