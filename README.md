# Circular Neural Network Trading Bot

A Python-based trading bot built around circular neural networks and machine learning.

## Getting started

```bash
pip install -r requirements.txt
```

## Dashboard and paper trading

On a Mac, double-click `start.command`. The first start installs what it needs in
`.venv`; then your browser opens http://127.0.0.1:8050. Anywhere else:

```bash
pip install -r dashboard/requirements.txt
python -m dashboard.app
```

Paste your Alpaca **paper** key and secret once. To trade a model, put one Python
file with a `predict(data)` function in `trading_models/` (copy `_template.py`),
pick it in the Trade tab, preview the orders and send them.

## Docs

- `docs/ARCHITECTURE.md` — system design and semantics
- `docs/PROFITABILITY_REVIEW.md` — validated findings + prioritized roadmap to profitability
- `scripts/ablation_profitability.py` — reproduction of the experiments

## License

Private repository.
