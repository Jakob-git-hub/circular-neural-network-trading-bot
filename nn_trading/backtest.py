"""Bar-by-bar backtest: prediction -> trade -> PnL -> dopamine -> Hebbian plasticity."""

from __future__ import annotations

import numpy as np
import torch

from .cnn import CircularNeuralNetwork
from .data import FeatureBuilder, synthetic_ohlcv
from .hebbian import ThreeFactorHebbian
from .trading_reward import RiskAdjustedReward


class CircularBacktest:
    """Online learning loop over a stream of bars.

    Each bar:
        1. features = feature_builder.update(row)
        2. pred = network(features)  -> return + direction
        3. trade: position = sign(direction) * clip(|pred_return|, ...)
        4. actual return of next bar known -> pnl = position * actual_ret
        5. dopamine = reward_tracker.observe(pnl)
        6. Hebbian update gated by dopamine + supervised readout loss
        7. periodic prune / sprout
    """

    def __init__(
        self,
        n_nodes: int = 128,
        n_lobes: int = 4,
        steps: int = 8,
        position_scale: float = 1.0,
        lr: float = 1e-3,
        hebbian_eta: float = 1e-3,
        commission: float = 0.001,
        slippage: float = 0.0005,
        hard_dale: bool = False,
        bptt: bool = False,
        mode: str = "fixed",
        device: str = "cpu",
    ):
        self.device = device
        self.net = CircularNeuralNetwork(
            n_nodes=n_nodes, n_lobes=n_lobes, steps=steps, device=device
        )
        n_features = self.net.input_proj.in_features
        self.feature_builder = FeatureBuilder()
        self.n_features = n_features

        self.hebbian = ThreeFactorHebbian(self.net.graph, eta=hebbian_eta)
        self.reward = RiskAdjustedReward(window=20)
        if bptt:
            # Hybrid: Adam updates graph weights (W, b) via backprop through
            # the diffusion dynamics, alongside Hebbian plasticity.
            opt_params = list(self.net.parameters())
        else:
            # Supervised only: Adam touches readout/input_proj/pc head;
            # graph weights evolve solely via Hebbian.
            opt_params = (
                list(self.net.readout.parameters())
                + list(self.net.input_proj.parameters())
                + list(self.net.predictive_coding.parameters())
            )
        self.opt = torch.optim.Adam(opt_params, lr=lr)
        self.bptt = bptt
        self.position_scale = position_scale
        self.commission = commission
        self.slippage = slippage
        self.cost_rate = commission + slippage
        self.hard_dale = hard_dale
        self.mode = mode
        self._prev_position: float = 0.0

        # history
        self.returns: list[float] = []
        self.pnls: list[float] = []
        self.dopamines: list[float] = []
        self.losses: list[float] = []
        self.costs: list[float] = []

    def _features_to_tensor(self, x: list[float]) -> torch.Tensor:
        # pad/truncate to n_features
        if len(x) < self.n_features:
            x = x + [0.0] * (self.n_features - len(x))
        return torch.tensor(x[: self.n_features], dtype=torch.float32)

    def step(self, row: dict[str, float], next_return: float) -> dict[str, float]:
        """Process one bar: trade on current features, settle on next_return."""
        x_np = self.feature_builder.update(row)
        x = self._features_to_tensor(x_np).unsqueeze(0)

        self.net.train()
        out = self.net(x, mode=self.mode)
        pred_return = out["return"]      # [1]
        direction = out["direction"]     # [1]

        # ---- trade: position sized by predicted return (tanh -> [-1,1]) ----
        with torch.no_grad():
            pos = float(torch.tanh(pred_return * 5.0).item() * self.position_scale)

        # ---- transaction costs: turnover * (commission + slippage) ----
        turnover = abs(pos - self._prev_position)
        cost = turnover * self.cost_rate

        # ---- settle PnL on next bar return, net of costs ----
        pnl = pos * next_return - cost
        self._prev_position = pos

        # ---- dopamine from PnL ----
        dopamine = self.reward.observe(pnl)

        # ---- supervised loss: predict next_return ----
        target = torch.tensor([next_return], dtype=torch.float32)
        ret_loss = ((pred_return - target) ** 2).mean()
        # auxiliary direction target: sign of next_return
        dir_target = torch.tensor([1.0 if next_return > 0 else 0.0], dtype=torch.float32)
        dir_loss = torch.nn.functional.binary_cross_entropy_with_logits(direction, dir_target)
        loss = ret_loss + 0.5 * dir_loss + self.net.pc_weight * out["pc_loss"]

        # ---- gradient step on readout + input_proj + predictive coding ----
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        # ---- Hebbian update (local, gated by dopamine) ----
        with torch.no_grad():
            h = out["h_final"].detach().mean(0)
        self.hebbian.update_trace(h)
        hb_stats = self.hebbian.step(dopamine)
        self.net.refresh_mask()

        # ---- hard Dale's law constraint (optional) ----
        if self.hard_dale:
            self.net.enforce_dale()

        # ---- record ----
        self.returns.append(next_return)
        self.pnls.append(pnl)
        self.dopamines.append(dopamine)
        self.losses.append(float(loss.item()))
        self.costs.append(cost)

        return {
            "pred_return": float(pred_return.item()),
            "direction": float(direction.item()),
            "position": pos,
            "turnover": turnover,
            "cost": cost,
            "pnl": pnl,
            "dopamine": dopamine,
            "loss": float(loss.item()),
            "ret_loss": float(ret_loss.item()),
            "dir_loss": float(dir_loss.item()),
            "pc_loss": float(out["pc_loss"].item()),
            "n_edges": hb_stats["n_edges"],
        }

    def run(self, ohlcv: dict, warmup: int = 50, skip_nan: bool = True) -> list[dict[str, float]]:
        close = ohlcv["close"]
        n = len(close)
        rows = []
        for t in range(n - 1):
            row = {k: float(v[t]) for k, v in ohlcv.items()}
            if skip_nan and any(
                np.isnan(row[k]) for k in ("open", "high", "low", "close", "volume")
            ):
                continue
            c0, c1 = float(close[t]), float(close[t + 1])
            if skip_nan and (np.isnan(c0) or np.isnan(c1) or c0 == 0.0):
                continue
            next_ret = c1 / c0 - 1.0
            res = self.step(row, next_ret)
            res["bar"] = t
            rows.append(res)
        return rows

    @classmethod
    def run_csv(cls, csv_path, run_kwargs=None, **bt_kwargs):
        """Load OHLCV from CSV and run the full backtest.

        Parameters
        ----------
        csv_path : str
            Path to OHLCV CSV (columns: date, open, high, low, close[, volume]).
        run_kwargs : dict, optional
            Keyword args passed to ``bt.run()`` (e.g. warmup, skip_nan).
        **bt_kwargs
            Keyword args passed to the ``CircularBacktest`` constructor.

        Returns
        -------
        bt : CircularBacktest
        rows : list[dict]
        """
        from .data import load_csv_ohlcv
        ohlcv = load_csv_ohlcv(csv_path)
        bt = cls(**bt_kwargs)
        rows = bt.run(ohlcv, **(run_kwargs or {}))
        return bt, rows

    def summary(self) -> dict[str, float]:
        import numpy as np

        pnls = np.array(self.pnls)
        costs = np.array(self.costs)
        return {
            "total_pnl": float(pnls.sum()),
            "mean_pnl": float(pnls.mean()),
            "sharpe": float(pnls.mean() / (pnls.std() + 1e-8)),
            "win_rate": float((pnls > 0).mean()),
            "total_costs": float(costs.sum()),
            "final_dopamine": float(self.dopamines[-1]) if self.dopamines else 0.0,
            "final_edges": int((self.net.graph.mask > 0).sum().item()),
            "avg_loss": float(np.mean(self.losses)) if self.losses else 0.0,
        }
