"""Fine-tune the best sweep configs: learning rate, epochs, hidden size,
position scale, cost rate, node count — across multiple assets for robustness.

Writes results to /tmp/optimize_best_results.csv incrementally.
"""

from __future__ import annotations

import json, os, sys, time, warnings, csv
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO); sys.path.insert(0, REPO)

from nn_trading.data import FeatureBuilder as BasicFB, load_yfinance
from nn_trading.features import FeatureBuilder as ExpandedFB

RESULTS_CSV = "/tmp/optimize_best_results.csv"
RESULTS_JSON = "/tmp/optimize_best_results.json"

ASSETS = ["SPY", "QQQ", "IWM", "BTC-USD", "ETH-USD", "EURUSD=X"]
PERIOD = "5y"

# Fine-tuning grid around the best sweep performers (MLP + expanded features)
LEARNING_RATES = [1e-4, 3e-4, 1e-3, 3e-3]
EPOCHS_LIST    = [100, 300, 500, 1000]
HIDDEN_SIZES   = [64, 128, 256, 512]
POS_SCALES     = [0.2, 0.3, 0.5, 0.8]
COST_RATES     = [0.0005, 0.001, 0.002, 0.005]
N_SPLITS       = 4
FEATURE_TYPE   = "expanded"   # best sweep feature type

# ------------------------------------------------------------------ data
def fetch(symbol):
    return load_yfinance(symbol, period=PERIOD, interval="1d")

def build_features(ohlcv):
    fb = ExpandedFB()
    close = ohlcv["close"]; n = len(close)
    X_list, y_list, closes = [], [], []
    for i in range(n - 1):
        row = {"open": float(ohlcv["open"][i]), "high": float(ohlcv["high"][i]),
               "low": float(ohlcv["low"][i]), "close": float(ohlcv["close"][i]),
               "volume": float(ohlcv["volume"][i])}
        x = fb.update(row)
        # features at bar i predict return from bar i to bar i+1
        X_list.append(x)
        y_list.append(np.log(close[i + 1] / close[i]))
        closes.append(close[i + 1])
    X = np.array(X_list).astype(np.float32)
    y = np.array(y_list).astype(np.float32)
    closes = np.array(closes).astype(np.float64)
    return X, y, closes, fb.n_features

# ------------------------------------------------------------------ model
class MLPSup:
    def __init__(self, n_features, hidden=128, lr=1e-3, epochs=200):
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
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


def run_walk_forward_mlp(X, y, n_features, hidden, lr, epochs,
                         pos_scale, cost_rate):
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

        m = MLPSup(n_features, hidden=hidden, lr=lr, epochs=epochs)
        m.fit(X_tr_n, y_tr)
        prev_pos = 0.0
        for t in range(len(X_te_n)):
            pred = float(np.asarray(m.predict(X_te_n[t:t+1])).reshape(-1)[0])
            pos = np.sign(pred) * pos_scale
            turnover = abs(pos - prev_pos)
            all_strat.append(pos * y_te[t] - turnover * cost_rate)
            all_bh.append(y_te[t])
            prev_pos = pos

    all_strat = np.array(all_strat); all_bh = np.array(all_bh)
    return {
        "strategy_return": float(np.exp(np.sum(all_strat)) - 1),
        "buyhold_return": float(np.exp(np.sum(all_bh)) - 1),
        "sharpe": float(np.mean(all_strat) / (np.std(all_strat) + 1e-8)),
        "win_rate": float((all_strat > 0).mean()),
        "n_bars": len(all_strat),
    }


def save_result(row, first=False):
    mode = "w" if first else "a"
    with open(RESULTS_CSV, mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if first:
            w.writeheader()
        w.writerow(row)


def main():
    total = len(ASSETS) * len(LEARNING_RATES) * len(EPOCHS_LIST) * \
            len(HIDDEN_SIZES) * len(POS_SCALES) * len(COST_RATES)
    print(f"Total combinations: {total}")
    print(f"Assets: {ASSETS}")
    print("Fine-tuning MLP on expanded features. Results saved incrementally.\n")
    t0 = time.time()
    count = 0
    first = not os.path.exists(RESULTS_CSV)

    for symbol in ASSETS:
        print(f"\n{'='*70}\nAsset: {symbol}")
        try:
            ohlcv = fetch(symbol)
            print(f"  {len(ohlcv['close'])} bars loaded", flush=True)
        except Exception as e:
            print(f"  FAILED to load: {e}", flush=True)
            continue

        try:
            X, y, closes, n_feat = build_features(ohlcv)
            print(f"  Features: {n_feat} dims, {len(X)} samples", flush=True)
        except Exception as e:
            print(f"  Feature build failed: {e}", flush=True)
            continue

        for lr in LEARNING_RATES:
            for epochs in EPOCHS_LIST:
                for hidden in HIDDEN_SIZES:
                    for pos_scale in POS_SCALES:
                        for cost_rate in COST_RATES:
                            count += 1
                            try:
                                r = run_walk_forward_mlp(
                                    X, y, n_feat, hidden, lr, epochs,
                                    pos_scale, cost_rate)
                                beat_bh = r["strategy_return"] > r["buyhold_return"]
                                row = {
                                    "symbol": symbol, "lr": lr, "epochs": epochs,
                                    "hidden": hidden, "pos_scale": pos_scale,
                                    "cost_rate": cost_rate, **r, "beat_bh": beat_bh,
                                }
                                save_result(row, first=first and count == 1)
                                first = False
                                print(f"  [{count}/{total}] lr={lr} ep={epochs} "
                                      f"hid={hidden} ps={pos_scale} cr={cost_rate} | "
                                      f"strat={r['strategy_return']:+.2%} bh={r['buyhold_return']:+.2%} "
                                      f"sharpe={r['sharpe']:+.3f} win={r['win_rate']:.2%} "
                                      f"{'BEATS_BH' if beat_bh else ''}", flush=True)
                            except Exception as e:
                                print(f"  [{count}] ERROR: {e}", flush=True)

    if os.path.exists(RESULTS_CSV):
        df = pd.read_csv(RESULTS_CSV)
        print(f"\n{'='*70}")
        print(f"Done in {time.time()-t0:.0f}s. {len(df)} results saved to {RESULTS_CSV}")
        if len(df) > 0:
            top = df.nlargest(15, "strategy_return")
            print("\nTOP 15 by strategy return:")
            print(top[["symbol","lr","epochs","hidden","pos_scale","cost_rate",
                       "strategy_return","buyhold_return","sharpe","win_rate","beat_bh"]]
                  .round(4).to_string(index=False))
            print("\nCombinations beating Buy&Hold:", df["beat_bh"].sum(), "/", len(df))
        df.to_json(RESULTS_JSON, orient="records", indent=2)
        print(f"\nJSON saved to {RESULTS_JSON}")

    return df if os.path.exists(RESULTS_CSV) else pd.DataFrame()


if __name__ == "__main__":
    df = main()
