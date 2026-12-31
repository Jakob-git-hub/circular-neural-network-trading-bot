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
file with a `predict(data)` function in `trading_models/` (copy `_template.py`).
It only has to predict, for example up or down; the built-in trader decides the
trades. Then pick it in the Trade tab, preview the orders and send them.

## Docker (Windows with WSL, or Linux)

Needs Docker Desktop with WSL integration turned on, or Docker Engine inside WSL.
Keep the project in your Linux home, not under `/mnt/c`, which is much slower.
In the project folder:

```bash
docker compose up --build
```

Then open http://127.0.0.1:8050. TensorFlow, PyTorch, scikit-learn and Jupyter are
in the image; the first build downloads several GB. The project folder is mounted
into the container, so keys and prices (`data/`), notebooks, models and test
results stay on your computer when the container is rebuilt. Packages installed
inside a notebook are lost then; add them to `dashboard/requirements-lab.txt`.
If `id -u` does not print 1000, start with
`DOCKER_UID=$(id -u) DOCKER_GID=$(id -g) docker compose up --build`.

With an NVIDIA graphics card (not tested; about 20 GB):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

## Test lab

Write a model; the data and the test are the same for every model and ready made.

```python
from trading_lab import Lab
from trading_lab.models import gru

lab = Lab()                     # downloads ten years of prices once
lab.check(gru)                  # quick try, does not touch the test years
lab.test(gru, name="My GRU")    # the full test; the result shows in the dashboard
```

For TensorFlow, install it with `pip install tensorflow "numpy<2.5"`. Then
`rolling_dataset(data)` gives a `tf.data.Dataset` of rolling windows (20 daily moves
and the next one), and `train, stop = lab.parts()` with `train.dataset()` one with
all of the lab's inputs. `trading_lab/tf_data.py` has an example model.

`trading_lab/__init__.py` explains the kinds of model it takes, the test and the
pass rule. It reads Alpaca keys from `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY`.
Every full test is added to `model_tests/results.jsonl`, whether it passes or not.

## Docs

- `docs/ARCHITECTURE.md` — system design and semantics
- `docs/PROFITABILITY_REVIEW.md` — validated findings + prioritized roadmap to profitability
- `scripts/ablation_profitability.py` — reproduction of the experiments

## License

Private repository.
