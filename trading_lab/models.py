"""The ways to write a model for the lab, and the four standard contenders.

``adapt`` turns whatever the user wrote into an object with
``fit(train, stop, seed)`` and ``predict(part)``; see trading_lab/__init__.py.
"""

from __future__ import annotations

import inspect
import time

import numpy as np

SEQ = 20                                   # days in a network's window


class Network:
    """Trains a PyTorch module on 20-day windows, stopping on the stop year.

    ``build(n_inputs)`` returns a module that maps (batch, 20, n_inputs) to one
    score per row. A module with ``after_step()`` has it called after each step.
    """

    def __init__(self, build, lr=1e-3, epochs=30, patience=5, per_epoch=200_000, batch=512):
        self.build, self.lr, self.epochs = build, lr, epochs
        self.patience, self.per_epoch, self.batch = patience, per_epoch, batch

    def fit(self, train, stop, seed, say=print):
        import torch

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.net = self.build(len(train.names))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-2)
        loss_fn = torch.nn.HuberLoss()
        best, best_score, waited = None, -np.inf, 0
        for epoch in range(self.epochs):
            started, total = time.time(), 0.0
            self.net.train()
            order = rng.permutation(len(train))[:self.per_epoch]
            for i in range(0, len(order), self.batch):
                rows = order[i:i + self.batch]
                out = self.net(torch.from_numpy(train.windows(rows))).reshape(len(rows))
                loss = loss_fn(out, torch.from_numpy(train.y[rows]))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                if hasattr(self.net, "after_step"):
                    self.net.after_step()
                total += loss.item() * len(rows)
            score = stop.daily_corr(self.predict(stop))
            say(f"epoch {epoch:2d} loss {total / len(order):.4f} stop-year corr {score:+.4f} "
                f"{time.time() - started:.0f}s")
            if score > best_score:
                best = {k: v.clone() for k, v in self.net.state_dict().items()}
                best_score, waited = score, 0
            else:
                waited += 1
                if waited >= self.patience:
                    break
        if best is None:
            raise RuntimeError("the network never gave a finite score")
        self.net.load_state_dict(best)

    def predict(self, part):
        import torch

        self.net.eval()
        with torch.no_grad():
            return np.concatenate([
                self.net(torch.from_numpy(part.windows(np.arange(i, min(i + 2048, len(part))))))
                .reshape(-1).numpy() for i in range(0, len(part), 2048)])


class Sklearn:
    """Any scikit-learn regressor, on the newest day's inputs only.

    Boosted trees keep the number of trees that did best on the stop year.
    """

    def __init__(self, model, max_rows=600_000):
        self.model, self.max_rows = model, max_rows

    def fit(self, train, stop, seed, say=print):
        from sklearn.base import clone

        self.fitted, self.best = clone(self.model), None
        if "random_state" in self.fitted.get_params():
            self.fitted.set_params(random_state=seed)
        rows = np.random.default_rng(seed).permutation(len(train))[:self.max_rows]
        self.fitted.fit(train.last(rows), train.y[rows])
        if hasattr(self.fitted, "staged_predict"):
            scores = [stop.daily_corr(p) if i % 10 == 9 else -np.inf
                      for i, p in enumerate(self.fitted.staged_predict(stop.last()))]
            if np.isfinite(scores).any():
                self.best = int(np.argmax(scores))
                say(f"best with {self.best + 1} trees")
        say(f"stop-year corr {stop.daily_corr(self.predict(stop)):+.4f}")

    def predict(self, part):
        if self.best is None:
            return self.fitted.predict(part.last())
        for i, p in enumerate(self.fitted.staged_predict(part.last())):
            if i == self.best:
                return p


def is_rule(model) -> bool:
    """A model with predict(data), and fit(data) if it has one, called day by day."""
    if hasattr(model, "get_params") or not callable(getattr(model, "predict", None)):
        return False
    if not hasattr(model, "fit"):
        return True
    names = [n for n in inspect.signature(model.fit).parameters if n != "self"]
    return len(names) == 1


def adapt(model):
    """A new, untrained trainer for one fold and seed."""
    if hasattr(model, "get_params"):
        return Sklearn(model)
    if inspect.isclass(model) and hasattr(model, "fit") and hasattr(model, "predict"):
        return model()
    if isinstance(model, Network):
        return Network(model.build, model.lr, model.epochs, model.patience,
                       model.per_epoch, model.batch)
    if callable(model):
        return Network(model)
    raise TypeError("a model is a function returning a PyTorch module, a scikit-learn "
                    "regressor, a class with fit(train, stop, seed) and predict(part), "
                    "or an object with predict(data)")


# ---------------------------------------------------------------- contenders

def gru(n_inputs):
    from torch import nn

    class Gru(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(n_inputs, 64, batch_first=True)
            self.out = nn.Sequential(nn.LayerNorm(64), nn.Dropout(0.2), nn.Linear(64, 1))

        def forward(self, x):
            return self.out(self.gru(x)[0][:, -1]).squeeze(-1)
    return Gru()


def transformer(n_inputs):
    from transformer import build_model            # as scripts/transformer_big.py
    return build_model(n_inputs, 48)


def circular(n_inputs):
    """The best variant of scripts/evaluate_memory.py: state carried and gated."""
    from torch import nn

    from nn_trading.cnn import CircularNeuralNetwork

    class Circular(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = CircularNeuralNetwork(n_nodes=128, n_lobes=4, steps=8, n_features=n_inputs,
                                             spectral_radius=0.9, gate="multiply")

        def forward(self, x):
            return self.net.forward_sequence(x)[0][:, -1]

        def after_step(self):
            self.net.constrain_weights()
    return Circular()


def trees():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(
        learning_rate=0.03, max_iter=300, max_leaf_nodes=31, min_samples_leaf=500,
        l2_regularization=1.0, max_features=0.5, early_stopping=False)


STANDARD = {"trees": ("Decision trees", trees), "gru": ("GRU", lambda: gru),
            "transformer": ("Transformer", lambda: transformer),
            "circular": ("Circular network", lambda: circular)}
