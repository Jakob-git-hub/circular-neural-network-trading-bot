"""Bar-by-bar backtest: prediction -> trade -> PnL -> dopamine -> Hebbian plasticity."""

from __future__ import annotations

import numpy as np
import torch

from .cnn import CircularNeuralNetwork
from .data import FeatureBuilder, synthetic_ohlcv
from .features import FeatureBuilder as ExpandedFeatureBuilder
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
        output_lobe: int | None = -1,
        trade_band: float = 0.0,
        pnl_loss_weight: float = 0.0,
        pos_smooth: float = 0.0,
        n_features: int | None = None,
        features: str = "basic",
        spectral_radius: float | None = None,
    ):
        self.device = device
        builders = {"basic": FeatureBuilder, "expanded": ExpandedFeatureBuilder}
        self.feature_builder = builders[features]()
        if n_features is None:
            n_features = self.feature_builder.n_features
        self.net = CircularNeuralNetwork(
            n_nodes=n_nodes, n_lobes=n_lobes, n_features=n_features, steps=steps,
            output_lobe=output_lobe, device=device,
            spectral_radius=spectral_radius,
        )
        n_features = self.net.input_proj.in_features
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
        # Only trade when the desired position moves by at least `trade_band`
        # (0 disables): avoids paying costs for changes too small to clear them.
        self.trade_band = trade_band
        # Weight of the differentiable net-PnL term in the supervised loss
        # (0 disables): aligns gradient updates with the trading objective.
        self.pnl_loss_weight = pnl_loss_weight
        # EMA smoothing of the desired position (0 disables): pos_t =
        # (1 - a) * pos_{t-1} + a * tanh(...). Cuts turnover when predictions
        # jump bar-to-bar.
        self.pos_smooth = pos_smooth
        self._prev_position: float = 0.0

        # history
        self.returns: list[float] = []
        self.pnls: list[float] = []
        self.predictions: list[float] = []
        self.positions: list[float] = []
        self.dopamines: list[float] = []
        self.losses: list[float] = []
        self.costs: list[float] = []

    def _features_to_tensor(self, x: list[float]) -> torch.Tensor:
        # pad/truncate to n_features
        if len(x) < self.n_features:
            x = x + [0.0] * (self.n_features - len(x))
        return torch.tensor(x[: self.n_features], dtype=torch.float32)

    def step(
        self, row: dict[str, float], next_return: float, allow_trade: bool = True
    ) -> dict[str, float]:
        """Process one bar: trade on current features, settle on next_return.

        ``allow_trade=False`` (used during warmup) keeps the position flat at 0
        while features and learning still update.
        """
        x_np = self.feature_builder.update(row)
        x = self._features_to_tensor(x_np).unsqueeze(0)

        self.net.train()
        out = self.net(x, mode=self.mode)
        pred_return = out["return"]      # [1]
        direction = out["direction"]     # [1]

        # ---- trade: position sized by predicted return (tanh -> [-1,1]) ----
        with torch.no_grad():
            if not allow_trade:
                pos = 0.0
            else:
                desired = float(
                    torch.tanh(pred_return * 5.0).item() * self.position_scale
                )
                if self.pos_smooth > 0.0:
                    a = self.pos_smooth
                    desired = (1.0 - a) * self._prev_position + a * desired
                if (
                    self.trade_band > 0.0
                    and abs(desired - self._prev_position) < self.trade_band
                ):
                    pos = self._prev_position  # not worth the costs to trade
                else:
                    pos = desired

        # ---- transaction costs: turnover * (commission + slippage) ----
        prev_position = self._prev_position
        turnover = abs(pos - prev_position)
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

        if self.pnl_loss_weight > 0.0:
            # Differentiable net PnL through the sizing function: maximize
            # E[pos * return - |Δpos| * cost_rate] (gradient-step estimate).
            with torch.no_grad():
                prev_pos = torch.tensor(prev_position, dtype=torch.float32)
            pos_diff = torch.tanh(pred_return * 5.0) * self.position_scale
            cost_est = (pos_diff - prev_pos).abs() * self.cost_rate
            pnl_term = -(pos_diff * next_return - cost_est).mean()
            loss = loss + self.pnl_loss_weight * pnl_term

        # ---- gradient step on readout + input_proj + predictive coding ----
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.net.constrain_weights()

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
        self.predictions.append(float(pred_return.item()))
        self.positions.append(pos)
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
        """Run the online loop. The first ``warmup`` bars learn but stay flat
        (early rolling features are built from too little history to trust)."""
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
            allow_trade = len(self.pnls) >= warmup
            res = self.step(row, next_ret, allow_trade=allow_trade)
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
        preds = np.array(self.predictions)
        gross = pnls + costs
        # Information coefficient: correlation between prediction and realized
        # next-bar return (0 if either side is constant).
        ic = 0.0
        if len(preds) >= 2 and preds.std() > 0 and np.std(self.returns) > 0:
            ic = float(np.corrcoef(preds, np.array(self.returns))[0, 1])
        return {
            "total_pnl": float(pnls.sum()),
            "gross_pnl": float(gross.sum()),
            "mean_pnl": float(pnls.mean()),
            "sharpe": float(pnls.mean() / (pnls.std() + 1e-8)),
            "win_rate": float((pnls > 0).mean()),
            "ic": ic,
            "total_costs": float(costs.sum()),
            "mean_abs_position": float(np.abs(np.array(self.positions)).mean())
            if self.positions
            else 0.0,
            "final_dopamine": float(self.dopamines[-1]) if self.dopamines else 0.0,
            "final_edges": int((self.net.graph.mask > 0).sum().item()),
            "avg_loss": float(np.mean(self.losses)) if self.losses else 0.0,
        }
