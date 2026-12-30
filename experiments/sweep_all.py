"""Comprehensive sweep: all models × features × assets × hyperparameters.

Models:     MLP, CircularNet+BPTT(supervised), CircularNet+PPO, CircularNet+A2C, CircularNet+Hebbian
Features:   basic(10), expanded(22)
Assets:     stocks, crypto, forex
Hyper:      nodes(256/500/1000), position_scale(0.3/0.5), cost_rate(0.001/0.002)
Dynamics:   fixed, attractor

Walk-forward (expanding window, 4 folds). Results saved to CSV incrementally.
"""

from __future__ import annotations

import json, sys, os, time, warnings, csv
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO); sys.path.insert(0, REPO)

from nn_trading.data import FeatureBuilder as BasicFB, load_yfinance
from nn_trading.features import FeatureBuilder as ExpandedFB
from nn_trading.cnn import CircularNeuralNetwork
from nn_trading.ppo import PPOAgent

RESULTS_CSV = "/tmp/sweep_all_results.csv"
RESULTS_JSON = "/tmp/sweep_all_results.json"

# ------------------------------------------------------------------ config
ASSETS = {
    "stocks":  ["SPY", "QQQ", "IWM", "GLD", "TLT"],
    "crypto":  ["BTC-USD", "ETH-USD"],
    "forex":   ["EURUSD=X"],
}
PERIOD = "5y"

NODES_LIST   = [256, 500, 1000]
POS_SCALE    = [0.3, 0.5]
COST_RATE    = [0.001, 0.002]
FEATURE_TYPES = ["basic", "expanded"]
MODES        = ["fixed", "attractor"]
N_SPLITS     = 4
MODELS       = ["MLP", "CircularNetSup", "CircularNetPPO", "CircularNetA2C", "CircularNetHebbian"]

# Skip expensive combos on CPU
SKIP = {
    ("CircularNetPPO", 1000),
    ("CircularNetA2C", 1000),
    ("CircularNetHebbian", 1000),
}

# ------------------------------------------------------------------ data
def fetch(symbol):
    return load_yfinance(symbol, period=PERIOD, interval="1d")

def build_features(ohlcv, ftype):
    fb = ExpandedFB() if ftype == "expanded" else BasicFB(windows=(5, 10, 20))
    close = ohlcv["close"]
    n = len(close)
    X_list, y_list, closes = [], [], []
    for i in range(n - 1):
        row = {
            "open": float(ohlcv["open"][i]), "high": float(ohlcv["high"][i]),
            "low": float(ohlcv["low"][i]), "close": float(ohlcv["close"][i]),
            "volume": float(ohlcv["volume"][i]),
        }
        x = fb.update(row)
        # features at bar i predict return from bar i to bar i+1
        # (no look-ahead: features only use data up to bar i)
        X_list.append(x)
        y_list.append(np.log(close[i + 1] / close[i]))
        closes.append(close[i + 1])
    X = np.array(X_list).astype(np.float32)
    y = np.array(y_list).astype(np.float32)
    closes = np.array(closes).astype(np.float64)
    return X, y, closes, fb.n_features

# ------------------------------------------------------------------ models
class MLPSup:
    def __init__(self, n_features, hidden=128, lr=1e-3, epochs=200):
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_features, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden // 2), torch.nn.ReLU(),
            torch.nn.Linear(hidden // 2, 1),
        )
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.loss_fn = torch.nn.MSELoss()
        self.epochs = epochs

    def fit(self, X, y):
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        self.net.train()
        for _ in range(self.epochs):
            self.opt.zero_grad()
            loss = self.loss_fn(self.net(Xt), yt)
            loss.backward(); self.opt.step()

    def predict(self, X):
        self.net.eval()
        with torch.no_grad():
            return self.net(torch.tensor(X, dtype=torch.float32)).squeeze().numpy()


class CircularNetSup:
    def __init__(self, n_features, n_nodes=256, n_lobes=8, steps=8,
                 mode="fixed", lr=1e-3, epochs=200):
        self.net = CircularNeuralNetwork(
            n_nodes=n_nodes, n_lobes=n_lobes, n_features=n_features,
            steps=steps, device="cpu",
        )
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.loss_fn = torch.nn.MSELoss()
        self.epochs = epochs
        self.mode = mode

    def fit(self, X, y):
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        self.net.train()
        for _ in range(self.epochs):
            self.opt.zero_grad()
            out = self.net(Xt, mode=self.mode)
            loss = self.loss_fn(out["return"].squeeze(), yt)
            loss.backward(); self.opt.step()
            self.net.constrain_weights()

    def predict(self, X):
        self.net.eval()
        with torch.no_grad():
            out = self.net(torch.tensor(X, dtype=torch.float32), mode=self.mode)
            return out["return"].squeeze().numpy()


class CircularNetPPO:
    def __init__(self, n_features, n_nodes=256, n_lobes=8, steps=8,
                 mode="fixed", action_std=0.2, lr=3e-4, ppo_epochs=4,
                 update_every=50):
        self.net = CircularNeuralNetwork(
            n_nodes=n_nodes, n_lobes=n_lobes, n_features=n_features,
            steps=steps, device="cpu",
        )
        self.agent = PPOAgent(net=self.net, n_features=n_features,
                              action_std=action_std, lr=lr, device="cpu")
        self.ppo_epochs = ppo_epochs
        self.update_every = update_every
        self.pos = 0.0

    def select(self, x):
        # already squashed to [-1, 1]; must match the action log_prob refers to
        return self.agent.select_action(x)

    def train_episode(self, X, y, position_scale, cost_rate):
        self.pos = 0.0
        for t in range(len(X)):
            action, log_prob, value = self.select(X[t])
            desired = action * position_scale
            turnover = abs(desired - self.pos)
            cost = turnover * cost_rate
            reward = desired * y[t] - cost
            self.agent.store_transition(X[t], action, log_prob, float(value), reward, done=False)
            self.pos = desired
            if (t + 1) % self.update_every == 0:
                self.agent.update(epochs=self.ppo_epochs, clip_eps=0.2)
        self.agent.update(epochs=self.ppo_epochs, clip_eps=0.2)

    def predict_position(self, x, position_scale, cost_rate):
        action, _, _ = self.select(x)
        return action * position_scale


class CircularNetA2C:
    def __init__(self, n_features, n_nodes=256, n_lobes=8, steps=8,
                 mode="fixed", action_std=0.2, lr=3e-4, gamma=0.99):
        self.net = CircularNeuralNetwork(
            n_nodes=n_nodes, n_lobes=n_lobes, n_features=n_features,
            steps=steps, device="cpu",
        )
        self.position_head = torch.nn.Linear(n_nodes, 1)
        self.value_head = torch.nn.Linear(n_nodes, 1)
        self.action_std = action_std
        self.gamma = gamma
        params = (list(self.net.parameters()) + list(self.position_head.parameters())
                  + list(self.value_head.parameters()))
        self.opt = torch.optim.Adam(params, lr=lr)
        self.pos = 0.0

    def _evaluate(self, h, actions=None):
        raw = self.position_head(h).squeeze(-1)
        mean = torch.tanh(raw)
        value = self.value_head(h).squeeze(-1)
        dist = torch.distributions.Normal(mean, self.action_std)
        if actions is None:
            pre = mean + self.action_std * torch.randn_like(mean)
            action = torch.tanh(pre)
        else:
            action = actions
            pre = 0.5 * torch.log((1.0 + action.clamp(-1+1e-5, 1-1e-5))
                                  / (1.0 - action.clamp(-1+1e-5, 1-1e-5)))
        logp = dist.log_prob(pre) - torch.log(1.0 - action.pow(2) + 1e-6)
        logp = logp.sum(-1)
        return mean, logp, value, action

    def select(self, x):
        self.net.eval()
        x_t = torch.tensor(x, dtype=torch.float32)
        if x_t.dim() == 1:
            x_t = x_t.unsqueeze(0)
        with torch.no_grad():
            h = self.net(x_t, mode="fixed")["h_final"]
        _, logp, value, action = self._evaluate(h)
        return float(action), float(logp), float(value)

    def train_episode(self, X, y, position_scale, cost_rate, batch=32):
        self.pos = 0.0
        obs, acts, old_logp, rets = [], [], [], []
        for t in range(len(X)):
            action, logp, value = self.select(X[t])
            desired = action * position_scale
            turnover = abs(desired - self.pos)
            cost = turnover * cost_rate
            reward = desired * y[t] - cost
            obs.append(X[t]); acts.append(action); old_logp.append(logp); rets.append(reward)
            self.pos = desired
            if len(obs) >= batch:
                self._update(obs, acts, old_logp, rets)
                obs, acts, old_logp, rets = [], [], [], []
        if obs:
            self._update(obs, acts, old_logp, rets)

    def _update(self, obs, acts, old_logp, rets):
        obs_t = torch.tensor(np.stack(obs), dtype=torch.float32)
        acts_t = torch.tensor(acts, dtype=torch.float32)
        old_lp_t = torch.tensor(old_logp, dtype=torch.float32)
        rets_t = torch.tensor(rets, dtype=torch.float32)
        h = self.net(obs_t, mode="fixed")["h_final"]
        _, logp, values, _ = self._evaluate(h, actions=acts_t)
        # advantage is a constant for the policy loss; the critic learns via vf_loss
        adv = (rets_t - values).detach()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ratio = torch.exp(logp - old_lp_t)
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 0.8, 1.2) * adv
        pol_loss = -torch.min(surr1, surr2).mean()
        vf_loss = torch.nn.functional.mse_loss(values, rets_t)
        loss = pol_loss + 0.5 * vf_loss
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self.net.constrain_weights()

    def predict_position(self, x, position_scale, cost_rate):
        action, _, _ = self.select(x)
        return action * position_scale


class CircularNetHebbian:
    def __init__(self, n_features, n_nodes=256, n_lobes=8, steps=8,
                 mode="fixed", lr=1e-3, hebbian_eta=1e-3,
                 position_scale=0.3, cost_rate=0.001, hard_dale=False, bptt=False):
        from nn_trading.backtest import CircularBacktest
        self.bt = CircularBacktest(
            n_nodes=n_nodes, n_lobes=n_lobes, steps=steps,
            position_scale=position_scale, lr=lr, hebbian_eta=hebbian_eta,
            commission=cost_rate / 2, slippage=cost_rate / 2,
            hard_dale=hard_dale, bptt=bptt, mode=mode, device="cpu",
            n_features=n_features,
        )
        self.n_features = self.bt.n_features

    def fit_walkforward(self, X_tr, y_tr, X_te, y_te):
        self.bt.feature_builder.history = []
        self.bt.feature_builder.feature_history = []
        for t in range(len(X_tr)):
            row = {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}
            orig_update = self.bt.feature_builder.update
            self.bt.feature_builder.update = lambda r: X_tr[t]
            self.bt.step(row, y_tr[t], allow_trade=True)
            self.bt.feature_builder.update = orig_update
        pnls = []
        prev_pos = 0.0
        for t in range(len(X_te)):
            row = {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}
            orig_update = self.bt.feature_builder.update
            self.bt.feature_builder.update = lambda r: X_te[t]
            res = self.bt.step(row, y_te[t], allow_trade=True)
            self.bt.feature_builder.update = orig_update
            pnls.append(res["pnl"])
            prev_pos = res["position"]
        return np.array(pnls)

# ------------------------------------------------------------------ walk-forward runner
def run_walk_forward(model_name, X, y, n_features, n_nodes, pos_scale, cost_rate, mode):
    n = len(X)
    fold_size = n // N_SPLITS
    all_strat, all_bh = [], []
    for fold in range(1, N_SPLITS):
        tr_end = fold * fold_size
        te_end = min((fold + 1) * fold_size, n)
        if tr_end < 100:
            continue
        X_tr, y_tr = X[:tr_end], y[:tr_end]
        X_te, y_te = X[tr_end:te_end], y[tr_end:te_end]
        mu = X_tr.mean(0); sigma = X_tr.std(0) + 1e-8
        X_tr_n = (X_tr - mu) / sigma
        X_te_n = (X_te - mu) / sigma

        strat_returns = []
        if model_name == "MLP":
            m = MLPSup(n_features, epochs=200, lr=1e-3)
            m.fit(X_tr_n, y_tr)
            prev_pos = 0.0
            for t in range(len(X_te_n)):
                pred = float(np.asarray(m.predict(X_te_n[t:t+1])).reshape(-1)[0])
                pos = np.sign(pred) * pos_scale
                turnover = abs(pos - prev_pos)
                strat_returns.append(pos * y_te[t] - turnover * cost_rate)
                prev_pos = pos
        elif model_name == "CircularNetSup":
            m = CircularNetSup(n_features, n_nodes=n_nodes, mode=mode,
                               epochs=200, lr=1e-3)
            m.fit(X_tr_n, y_tr)
            prev_pos = 0.0
            for t in range(len(X_te_n)):
                pred = float(np.asarray(m.predict(X_te_n[t:t+1])).reshape(-1)[0])
                pos = np.tanh(pred * 5.0) * pos_scale
                turnover = abs(pos - prev_pos)
                strat_returns.append(pos * y_te[t] - turnover * cost_rate)
                prev_pos = pos
        elif model_name == "CircularNetPPO":
            agent = CircularNetPPO(n_features, n_nodes=n_nodes, mode=mode)
            agent.train_episode(X_tr_n, y_tr, pos_scale, cost_rate)
            prev_pos = 0.0
            for t in range(len(X_te_n)):
                pos = agent.predict_position(X_te_n[t:t+1], pos_scale, cost_rate)
                turnover = abs(pos - prev_pos)
                strat_returns.append(pos * y_te[t] - turnover * cost_rate)
                prev_pos = pos
        elif model_name == "CircularNetA2C":
            agent = CircularNetA2C(n_features, n_nodes=n_nodes, mode=mode)
            agent.train_episode(X_tr_n, y_tr, pos_scale, cost_rate)
            prev_pos = 0.0
            for t in range(len(X_te_n)):
                pos = agent.predict_position(X_te_n[t:t+1], pos_scale, cost_rate)
                turnover = abs(pos - prev_pos)
                strat_returns.append(pos * y_te[t] - turnover * cost_rate)
                prev_pos = pos
        elif model_name == "CircularNetHebbian":
            agent = CircularNetHebbian(n_features, n_nodes=n_nodes, mode=mode,
                                       position_scale=pos_scale, cost_rate=cost_rate)
            strat_returns = agent.fit_walkforward(X_tr_n, y_tr, X_te_n, y_te)

        all_strat.extend(strat_returns)
        all_bh.extend(y_te.tolist())

    all_strat = np.array(all_strat)
    all_bh = np.array(all_bh)
    return {
        "strategy_return": float(np.exp(np.sum(all_strat)) - 1) if len(all_strat) else 0.0,
        "buyhold_return": float(np.exp(np.sum(all_bh)) - 1) if len(all_bh) else 0.0,
        "sharpe": float(np.mean(all_strat) / (np.std(all_strat) + 1e-8)) if len(all_strat) else 0.0,
        "win_rate": float((all_strat > 0).mean()) if len(all_strat) else 0.0,
        "n_bars": len(all_strat),
    }

def save_result(row, first=False):
    mode = "w" if first else "a"
    with open(RESULTS_CSV, mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if first:
            w.writeheader()
        w.writerow(row)

# ------------------------------------------------------------------ main
def main():
    # Count combos
    total = 0
    for symbols in ASSETS.values():
        for _ in symbols:
            for _ in FEATURE_TYPES:
                for model in MODELS:
                    for nodes in NODES_LIST:
                        if (model, nodes) in SKIP:
                            continue
                        for _ in POS_SCALE:
                            for _ in COST_RATE:
                                for _ in MODES:
                                    total += 1
    print(f"Total combinations: {total}")
    print("Running on CPU — this will take a while. Results saved incrementally.\n")
    t0 = time.time()
    count = 0
    first = not os.path.exists(RESULTS_CSV)

    for asset_class, symbols in ASSETS.items():
        for symbol in symbols:
            print(f"\n{'='*70}\nAsset: {symbol} ({asset_class})")
            try:
                ohlcv = fetch(symbol)
                print(f"  {len(ohlcv['close'])} bars loaded", flush=True)
            except Exception as e:
                print(f"  FAILED to load: {e}", flush=True)
                continue

            feature_cache = {}
            for ftype in FEATURE_TYPES:
                try:
                    X, y, closes, n_feat = build_features(ohlcv, ftype)
                    feature_cache[ftype] = (X, y, n_feat)
                    print(f"  Features ({ftype}): {n_feat} dims, {len(X)} samples", flush=True)
                except Exception as e:
                    print(f"  Feature build failed ({ftype}): {e}", flush=True)

            for ftype, (X, y, n_feat) in feature_cache.items():
                for model_name in MODELS:
                    for n_nodes in NODES_LIST:
                        if (model_name, n_nodes) in SKIP:
                            continue
                        for pos_scale in POS_SCALE:
                            for cost_rate in COST_RATE:
                                for mode in MODES:
                                    count += 1
                                    try:
                                        r = run_walk_forward(
                                            model_name, X, y, n_feat, n_nodes,
                                            pos_scale, cost_rate, mode)
                                        row = {
                                            "asset_class": asset_class, "symbol": symbol,
                                            "feature_type": ftype, "model": model_name,
                                            "nodes": n_nodes, "pos_scale": pos_scale,
                                            "cost_rate": cost_rate, "mode": mode,
                                            **r,
                                        }
                                        save_result(row, first=first and count == 1)
                                        first = False
                                        print(f"  [{count}/{total}] {model_name:18s} n={n_nodes:4d} "
                                              f"ps={pos_scale} cr={cost_rate} mode={mode:8s} "
                                              f"feat={ftype:8s} | strat={r['strategy_return']:+.2%} "
                                              f"bh={r['buyhold_return']:+.2%} "
                                              f"sharpe={r['sharpe']:+.3f}", flush=True)
                                    except Exception as e:
                                        print(f"  [{count}] {model_name} n={n_nodes} ERROR: {e}",
                                              flush=True)

    # Load all results for summary
    if os.path.exists(RESULTS_CSV):
        df = pd.read_csv(RESULTS_CSV)
        print(f"\n{'='*70}")
        print(f"Done in {time.time()-t0:.0f}s. {len(df)} results saved to {RESULTS_CSV}")
        if len(df) > 0:
            top = df.nlargest(15, "strategy_return")
            print("\nTOP 15 by strategy return:")
            print(top[["symbol", "model", "nodes", "feature_type", "mode",
                       "strategy_return", "buyhold_return", "sharpe", "win_rate"]]
                  .round(4).to_string(index=False))
            print("\nBOTTOM 5 by strategy return:")
            bot = df.nsmallest(5, "strategy_return")
            print(bot[["symbol", "model", "nodes", "feature_type", "mode",
                       "strategy_return", "buyhold_return", "sharpe"]]
                  .round(4).to_string(index=False))

    # Save JSON
    if os.path.exists(RESULTS_CSV):
        df = pd.read_csv(RESULTS_CSV)
        df.to_json(RESULTS_JSON, orient="records", indent=2)
        print(f"\nJSON saved to {RESULTS_JSON}")

    return df if os.path.exists(RESULTS_CSV) else pd.DataFrame()


if __name__ == "__main__":
    df = main()