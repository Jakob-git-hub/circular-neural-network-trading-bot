# Circular Neural Network — Architecture

## Goals
Research-first graph neural architecture oriented at the human brain, applied to market data. Target: predict next-bar return (regression) + direction (auxiliary classification) from OHLCV + indicators. Scale: 1k–10k nodes, starting with a few-hundred-node CPU prototype in PyTorch.

## Core concepts

### Graph
- Neurons = nodes in an adjacency matrix `W ∈ [-1, 1]^{N×N}`.
- A connection exists only while `|w_ij| ≥ ε`; otherwise it's pruned (treated as zero adjacency).
- Modular layout: lobes (modules) with dense intra-lobe connectivity and sparse inter-lobe connectivity.
- Each neuron is tagged excitatory (E) or inhibitory (I). Dale's law as a soft penalty early, optionally hard later.
- Structural plasticity: prune weak edges, randomly sprout new ones periodically.

### Dynamics (iterative message passing, random-walk-like)
```
h^(t+1) = (1 - α) * h^(t) + α * φ( A(t) · h^(t) + b )
```
where `A(t)` is the masked adjacency (`A = W · mask`, mask = `|W| ≥ ε`), `φ` is a per-neuron learnable activation (KAN-style b-spline or mixed library: relu, sin, arctan), `α` is the leak/integration rate.
- Runs for T steps per forward pass.
- Settling into attractor states is an emergent property; attractor matching can be used as an auxiliary loss / memory readout.

### Readout (proposal)
Designated output lobe. Prediction = linear projection of the final (or time-averaged) activation of output nodes → scalar return + direction logit.

### Learning (brain-like, local)
Primary: three-factor Hebbian rule:
```
Δw_ij = η * dopamine * eligibility_ij
eligibility_ij = f(h_i, h_j)  # local co-activation trace (e.g. h_i * h_j, or a short trace)
```
- `dopamine` = global scalar reward signal (risk-adjusted PnL / Sharpe-like over rolling window).
- Dopamine sign gates plasticity: positive reward strengthens co-active edges, negative weakens (prunes toward -ε or zero).
- Auxiliary predictive coding loss between lobes (top-down predictions vs bottom-up residuals).
- Optional hybrid: backprop-through-time (BPTT) on top of Hebbian for the readout head.

### Online trading loop (backtest)
Bar-by-bar:
1. Build OHLCV technical features (rolling return, vol, momentum, RSI, volume z-score, high-low spread), z-scored online.
2. Forward pass → predicted return + direction logit.
3. Trade: position = tanh(pred_return × 5) × scale → in [-1, 1].
4. Next bar's return known → PnL = position × actual_return.
5. Dopamine = Sharpe-like risk-adjusted reward over rolling PnL window.
6. Supervised loss on return + direction (backprop) + Hebbian update gated by dopamine.
7. Periodic prune (weak edges die) / sprout (new random edges born).

## Files
- `nn_trading/graph.py` — adjacency matrix, masks, lobe assignment, Dale tags, structural plasticity (prune/sprout), `unconnected_neurons()` / `display_unconnected()`
- `nn_trading/dynamics.py` — iterative diffusion forward pass, activations (b-spline / mixed)
- `nn_trading/hebbian.py` — three-factor Hebbian learning rule, eligibility traces
- `nn_trading/readout.py` — output head, return + direction prediction
- `nn_trading/predictive_coding.py` — top-down lobe-to-lobe prediction + residual loss
- `nn_trading/trading_reward.py` — risk-adjusted PnL / dopamine signal from PnL history
- `nn_trading/data.py` — OHLCV → features pipeline; `load_csv_ohlcv()` / `load_yfinance()` for real data
- `nn_trading/backtest.py` — online bar-by-bar backtest tying prediction → trade → PnL → dopamine → plasticity
- `nn_trading/cnn.py` — top-level CircularNeuralNetwork module tying graph, dynamics, readout, predictive coding
- `tests/` — smoke tests for forward pass, plasticity, data pipeline, backtest

## Semantics finalized
- `-1` = valid strong inhibitory weight (existence by `W != 0`, not threshold)
- `0` = no connection (weight zeroed exactly on prune/refresh)

## Real data usage
```python
from nn_trading.backtest import CircularBacktest

# From CSV (columns: date, open, high, low, close, volume — case-insensitive)
bt, rows = CircularBacktest.run_csv("AAPL.csv", n_nodes=256, n_lobes=4, steps=8)

# From Yahoo Finance (pip install yfinance)
from nn_trading.data import load_yfinance
ohlcv = load_yfinance("SPY", period="2y")
bt = CircularBacktest(n_nodes=256, n_lobes=4, steps=8)
rows = bt.run(ohlcv)
print(bt.summary())
```

## Open decisions to revisit
- Weight semantics: `-1` is a valid strong inhibitory weight; exactly `0` means "no connection". Existence is decided by nonzero mask (`W != 0`), not a threshold.
- Readout: final-state vs time-averaged activation vs attractor settling.
- BPTT hybrid: how much gradient flow vs pure Hebbian?

## Verified behavior (prototype, CPU)
- 128-node, 4-lobe network runs T=8 diffusion steps per forward pass.
- End-to-end backtest on synthetic OHLCV (1500 bars): total PnL +0.0077 vs buy-and-hold −0.152, win rate ~51%, dopamine signal active, edges pruned 5,842 → 5,428 (monotonic structural plasticity).
- 4 smoke tests pass.
