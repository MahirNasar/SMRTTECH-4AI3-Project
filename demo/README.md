# Project demo: CNN vs KNN player comparison

Pick any of the 1,207 players and see, side by side, the 5 most similar players according to the **frozen CNN** and
the **KNN**, plus BPM hidden-clue metrics: how close each model's matches are to the player's own BPM career, compared
with a random player and a same-position player.

## Start it (Docker)

Needs [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Apple silicon build on the M2). From the repository root:

```bash
docker compose up --build        # first build takes a few minutes; later starts take seconds
```

Open **http://localhost:8080**. Stop with `Ctrl+C`, then `docker compose down`.

- Port 8080 taken? Change `"8080:80"` in `docker-compose.yml` to e.g. `"8090:80"`.
- The web container waits until the API's health check passes (the API embeds all players at start-up, ~1-2 s).
- Check the API directly: `docker compose exec api python -c "import urllib.request; print(urllib.request.urlopen('http://localhost:8000/api/health').read())"`.

## What runs where

| Service | Image | What it does |
|---|---|---|
| `api` | `python:3.11-slim` + FastAPI, NumPy, pandas (no PyTorch) | Loads the data (mounted read-only from `data/processed`), runs the frozen CNN on all players at start-up and checks it against the PyTorch reference, then for each request runs **both models live** on the chosen player |
| `web` | `nginx` serving the React app from `project/` | The user interface; forwards `/api/*` to the `api` service |

API endpoints: `GET /api/health`, `GET /api/players`, `GET /api/compare/{player_id}?cnn=ensemble|seed0..seed4`, `GET /api/about`.

## The frozen CNN

`cnn/scripts/freeze_model.py` exports the 5 final checkpoints (`cnn/results/final/last_seed*.pt`, M8) into
`demo/api/model/`:

| File | What it is |
|---|---|
| `cnn_frozen.npz` | The fixed weights of the 5 seeds: the inference path only (16,496 weights each; no projection head, dropout off) |
| `bank_reference.npz` | The PyTorch embeddings of all 1,207 players, used by the API's start-up self-check |
| `manifest.json` | Source checkpoint SHA-256s, config, and the freeze checks |
| `test_results.json` | The M9 test result, shown on the page |

The frozen model runs with NumPy only (`cnn/src/nbacnn/frozen.py`). The freeze script checked it, and the API re-checks
it at every start-up:

- the largest difference from PyTorch over all players and seeds is 2.4 × 10⁻⁷;
- it reproduces the committed final embeddings and the same top-5 players as `results/final/neighbours_*.csv` for every
  player. In seed 3, 2 players have two matches whose order swaps because their similarities tie at about 10⁻⁷.

The **CNN model** selector shows the 5-seed ensemble (default) or any single seed. Single seeds give noticeably different
lists, as the seed-stability study found. For the ensemble, each match also shows how many single seeds picked it.

The **KNN** is computed live from its 32 features (cosine similarity, all players pooled) and reproduces
`knn/results/neighbours.csv` exactly.

## BPM in the demo

Neither model ever reads BPM. The API's `app/bpm.py` reads `hidden_clue_bpm.csv` **only to display** the hidden-clue
metrics. They use the same definition as the M9 evaluation (`cnn/src/nbacnn/evaluate.py`): mean |BPM difference| at the
ages both players had a qualified season. The demo was built after the one-time test evaluation (tag `v1.0`), so showing
BPM here can't influence any result.

The random and same-position numbers are exact averages for the chosen player: the BPM gap to every other player
(or every other player at his position) who shared at least one age with him.

## Run without Docker (development)

```bash
# 1. API (any Python 3.11 env with demo/api/requirements.txt installed)
cd demo/api
PYTHONPATH=../../cnn/src DATA_DIR=../../data/processed MODEL_DIR=model uvicorn app.main:app --port 8000

# 2. Front end (second terminal; Vite forwards /api to port 8000)
cd project && npm ci && npm run dev        # http://localhost:5173
```

Tests: `cd demo/api && pytest tests` (with `requirements-dev.txt`), and `cd cnn && pytest` (includes `tests/test_frozen.py`).
After retraining, re-freeze with `cd cnn && python scripts/freeze_model.py`.
