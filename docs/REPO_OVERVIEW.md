# Repository Overview

Orientation notes, written 2026-12-28 against commit `0b51fa7`.
For design intent see `ARCHITECTURE.md`; for the roadmap see `PROFITABILITY_REVIEW.md`.

## What it is

A research prototype (PyTorch, CPU) of a recurrent graph network for trading.
Neurons are nodes in one dense `N x N` weight matrix split into "lobes". Market
features are projected onto all neurons, activity diffuses for T steps, and the
last lobe is read out as a next-bar return and a direction logit. There is no
broker or live-trading code; everything is backtesting. Despite the file name,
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
| `experiments/sweep_all.py` | Walk-forward grid: MLP and four circular-net training methods on real assets |
| `experiments/optimize_best.py` | MLP hyperparameter grid |
| `tests/` | 20 smoke and regression tests |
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

- All 20 tests pass (run 2026-12-28). The other docs still say 11.
- No demonstrated edge. The default synthetic data is essentially noise, and the
  review reports that the network does not beat simple baselines on the
  stronger-signal data. Those figures were not re-run for this overview.
- `prune()` and `sprout()` are never called by the backtest, and
  `dale_penalty()` is never added to a loss.

## Issues found while writing this

Not fixed. Items 1-5 were confirmed by running a small probe; item 6 is from
reading the code.

1. **Dale's law is applied to the wrong axis.** Dynamics computes `h @ A.T`, so
   row `i` of `W` holds neuron `i`'s *incoming* weights. `enforce_dale()` and
   `dale_penalty()` constrain rows, not outgoing weights as documented.
   `connection_stats()` likewise has `in_deg` and `out_deg` swapped.
2. **A2C never trains the network.** `CircularNetA2C._update` computes `h` under
   `torch.no_grad()`, so only the two heads learn (`experiments/sweep_all.py`).
3. **The Hebbian sweep wrapper ignores extra features.** `CircularNetHebbian`
   keeps 10 inputs, so the 22-feature runs are silently truncated to 10.
4. **Early features can be enormous.** With one past sample the z-score divides
   by `1e-8`; values around `2e5` and `6e5` appeared in the first six bars. The
   network trains on these during warmup.
5. **`PPOAgent()` without a network or `n_nodes` crashes** with a `TypeError`.
6. **PPO sweep squashes actions twice.** `CircularNetPPO.select` applies `tanh`
   to an already-squashed action and stores it with the original log-probability.

Items 2, 3 and 6 mean the sweep's comparison between training methods should not
be trusted until they are fixed.

## Suggested reading order

`backtest.py` → `cnn.py` → `dynamics.py` / `graph.py` → `PROFITABILITY_REVIEW.md`
→ `experiments/sweep_all.py`.
