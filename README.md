# GeoChess — geometry-masked transformers for value-optimal chess

GeoChess treats chess as next-move prediction over a 64-square board graph. A GPT-style
transformer reads 64 square tokens plus a state token, and its attention heads are **masked to
rook, bishop, knight and king movement** (in `hard_ray` mode, rook and bishop rays stop at the
first piece). It learns from **Stockfish 15.1's score of every legal move**, not from the move a
human played. A value head estimates who is winning, so the policy can be combined with **PUCT
Monte Carlo tree search**.

## Headline results

| | v5 (start) | v6 (Chunk 1) | v7 (Chunk 2) | Final evaluation (Chunk 3) |
| --- | --- | --- | --- | --- |
| T1 cp lost / move (10,378 held-out positions, 800 games) | 101.7 | **49.2** (`scale_L_1M`) | 67.9 for the 0.3M distilled S model | 49.0 on CPU; −52.7 vs v5 [−56.2, −49.2] |
| T1 blunders (≥ 200 cp) | 15.3 % | 5.8 % | — | 5.8 % |
| Search on T1 | — | 2-ply makes it worse (+8.5 cp) | MCTS N=64: −12.6 cp (300 dev positions, 3 games) | **MCTS beats the policy at every budget, −4.2 to −8.4 cp** (519 positions, 517 games); 2-ply still +4.4 |
| Value calibration (ECE vs Stockfish) | — | 0.0308 (S) | **0.0036** (S, pure Stockfish target) | 0.0041 on T1; L halved by AlphaZero fine-tune |
| Elo pool (Random = 0) | +680 / +345 * | +1032 / +704 * | — | **+958 with MCTS, between Stockfish 1600 and 1800** |

\* Elo is relative to each tournament's pool: Chunk 1's pool / Chunk 3's pool. Differences carry
over between pools, absolute numbers do not. In both, v6 is about **+350 Elo above v5** (head to
head +13 =3 −0), and in Chunk 3, **MCTS adds about +254 Elo** to the same model (head to head
+12 =2 −2).

What made the difference on T1 (first three rows: 3 seeds each, paired over 800 games):

| Change | Δ cp lost / move | 95% CI |
| --- | --- | --- |
| Geometry masks, rays stop at pieces (`hard_ray`) vs no masks | **−10.0** | [−11.9, −8.2] |
| Stockfish's score of every move vs copying the played move | −6.8 | [−8.4, −5.0] |
| Plain attention with no geometry at all | +19.6 | [+17.0, +22.2] |
| ~3.5× more data and a 38× bigger model (S 279K → L ~1M) | −23.4 | — |

Full numbers: [`CHUNK3_README.md`](CHUNK3_README.md) and `results/v8/`.

## Project history

### Chunk 1 — v6: value-optimal targets, geometry masks, scaling → [`HANDOFF.md`](HANDOFF.md)

- New model `V6Policy` in `src/chess_policy/v6_model.py`, with attention modes `plain`,
  `soft` (v5's learned biases), `hard`, `hard_ray` and `hard_only`, and an optional tanh value
  head. Sizes: S 0.3M, M 2.9M, L 11.6M parameters.
- ~1M training positions labelled by Stockfish 15.1 (depth 10), plus T1 (10,378 positions,
  depth 14) as the held-out test set.
- Objectives A (behavioural cloning), B (soft Stockfish targets), C (B + value head), 3 seeds
  each; attention ablation; scaling curve over 70K → ~1M positions and S/M/L sizes.
- Result: the best model halves v5's loss, and plays level with Stockfish at UCI_Elo 1350.
  2-ply search with the value head made every model worse.

### Chunk 2 — v7: calibrated value head, MCTS, self-play, distillation → [`CHUNK2_HANDOFF.md`](CHUNK2_HANDOFF.md)

- **Value calibration** (`scripts/v7_value_calibration.py`): dropping the noisy game-result
  target cut the S model's calibration error 8.5× on dev (0.0308 → 0.0036).
- **Batched PUCT MCTS** (`src/chess_policy/mcts.py`): first-play urgency, virtual loss, exact
  terminal detection, AlphaZero visit distributions. Defaults: 64 simulations, c_puct 1.5,
  batch 4, virtual loss 0.1.
- **Self-play**: 80 MCTS games, 6,664 positions, every legal move labelled by Stockfish.
- **AlphaZero visit targets** (`scripts/v7_train_alphazero.py`): with 80% replay, no
  forgetting; fine-tuning L halved its value error.
- **Distillation** (`scripts/v7_distill.py`): an S student of `scale_L_1M` reaches 67.9 cp on
  T1, −3.8 cp better than a same-size model trained on Stockfish labels.

### Chunk 3 — final evaluation, demo, report and slides → [`CHUNK3_README.md`](CHUNK3_README.md)

- **Demo adapter**: v6/v7 checkpoints now run as a UCI engine, an HTTP API and a playable web
  board, with an optional MCTS mode (`src/chess_policy/v6_inference.py`, `demo_page.py`).
- **Full T1 pass** of all 52 checkpoints (v3, v4, v5, the 39 Chunk 1 runs and the 10 Chunk 2
  runs): `results/v8/t1_all.json`.
- **Search-scaling curve**: raw policy vs 2-ply vs MCTS at 32–400 simulations, on positions
  spread over hundreds of games (`scripts/v8_search_scaling.py`). Chunk 2's −12.6 cp came from
  3 games; across many games the gain is about half that, and it levels off after 32–128
  simulations.
- **Elo pool**: 15 players, 1,680 games, Stockfish 15.1 at UCI_Elo 1350/1600/1800/2000.
- **Calibration and attention figures**: `results/v8/figures/` (`scripts/v8_figures.py`).
- Final report and slide deck.

## Quick start

Python 3.10–3.12. From the repo root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev,serve]"      # CPU torch is enough for the demo
```

### Get the trained models and data

`runs/`, `data/v6/`, `data/v7/` and `tools/` are too big for git. Download the zips from the
team Drive folder (https://drive.google.com/drive/folders/1Cjq4l4tPoTfZXwlZTNJubaNhhkj3J7ep)
and unzip each one **inside the repo folder**:

| Zip | Gives | Needed for |
| --- | --- | --- |
| `GeoChess_v6_checkpoints.zip` | `runs/v6/` (39 runs) | the demo, every v6 evaluation |
| `GeoChess_v7_checkpoints.zip` | `runs/v7/` (10 runs) | v7 models |
| `GeoChess_v6_data.zip` | `data/v6/` positions and labels | T1/dev evaluation, training |
| `GeoChess_v7_data.zip` | `data/v7/` self-play data | Chunk 2 training |
| Stockfish zip | `tools/stockfish/` | tests that call Stockfish, the tournament |

The demo needs only `runs/v6/scale_L_1M/best.pt`.

### Play against it (demo)

```bash
export PYTHONPATH=src              # Windows PowerShell: $env:PYTHONPATH = "src"

# playable board at http://127.0.0.1:8000, with the engine's top moves and evaluation
python -m chess_policy.cli serve --checkpoint runs/v6/scale_L_1M/best.pt --search mcts

# UCI engine for Arena, Cute Chess or any chess GUI
python -m chess_policy.cli uci --checkpoint runs/v6/scale_L_1M/best.pt --search mcts

# one position, JSON out
python -m chess_policy.cli predict --checkpoint runs/v7/v7_L_az_s0/best.pt --fen "<FEN>" --top-k 5
```

| Option | Meaning |
| --- | --- |
| `--search policy` (default) | one forward pass: about 35 ms per move, plays at about Stockfish 1350 |
| `--search mcts` | PUCT MCTS: about 1 s per move on a laptop CPU, plays between Stockfish 1600 and 1800 |
| `--simulations N` | MCTS budget, default 64 |
| `--c-puct C` | MCTS exploration, default 1.5 |

The HTTP app serves `GET /` (the board), `GET /health`, `POST /predict` and `POST /play`.
v5 checkpoints (`checkpoints/policy_v5.pt`) still load exactly as before in policy mode.

### Tests and CI

```bash
ruff check src scripts tests
pytest -q                          # 64 tests; set STOCKFISH=<path to stockfish> to run all
```

GitHub Actions (`.github/workflows/tests.yml`) runs `ruff` and `pytest` on CPU for every push
and pull request. Tests that need Stockfish or the big data files are skipped there.

### Reproduce the evaluations

With the data and checkpoints unzipped and `PYTHONPATH=src`:

```bash
# T1 score for any checkpoints, paired against v5
python -m chess_policy.v6_eval --data data/v6/t1_d14 --model v5=checkpoints/policy_v5.pt \
    --model best=runs/v6/scale_L_1M/best.pt --reference v5 --out results/v8/t1.json

# search-scaling curve
python scripts/v8_search_scaling.py --data data/v6/t1_d14 --stride 20 \
    --model runs/v6/scale_L_1M/best.pt --sims 32 64 128 200 400 --out results/v8/search.json

# Elo pool (from its folder)
cd geochesszero/prototypes/03_method_comparison
python tournament.py --config tournament_v8.json --openings 16 --workers 8 \
    --out ../../../results/v8/tournament.json
```

`data/v6/dev_d10` and `t1_d14` are rebuilt from the zipped positions and labels with
`python -m chess_policy.v6_data assemble ...` (exact commands in [`HANDOFF.md`](HANDOFF.md),
section 4). `tournament_v8.json` points at the Linux build `tools/stockfish/stockfish`; on Windows,
change it to `stockfish.exe`. The Chunk 3 tournament used 8 openings on a 2-core CPU; 16–32 openings on a faster
machine will tighten the Elo intervals.

## Repository layout

| Path | What |
| --- | --- |
| `src/chess_policy/` | encoding, v5 model and inference, `v6_model.py`, `v6_train.py`, `v6_eval.py`, `mcts.py`, demo adapters (`v6_inference.py`, `uci.py`, `api.py`, `demo_page.py`), `cli.py` |
| `scripts/` | Chunk 1 (`v6_*`), Chunk 2 (`v7_*`) and Chunk 3 (`v8_*`) experiment scripts |
| `geochesszero/prototypes/03_method_comparison/` | tournament runner, players (policy, 2-ply, MCTS, UCI, random, LLM) and pool configs |
| `tests/` | unit and integration tests |
| `benchmarks/t2_p2_1312/` | T2: 1,312 positions from 24 games, Stockfish depth 12 |
| `checkpoints/` | v3, v4 and v5 checkpoints (small, in git) |
| `results/v6/`, `results/v7/`, `results/v8/` | Chunk 1, 2 and 3 results (JSON, logs, figures) |
| `docs/` | architecture, operations, the full Chunk 1 context, and the v5 documentation |

## Documentation

| Document | Contents |
| --- | --- |
| [`HANDOFF.md`](HANDOFF.md) | Chunk 1: every decision, result and command |
| [`CHUNK2_HANDOFF.md`](CHUNK2_HANDOFF.md) | Chunk 2 summary |
| [`CHUNK3_README.md`](CHUNK3_README.md) | Chunk 3 summary and files |
| [`docs/FULL_CONTEXT_FOR_AI.md`](docs/FULL_CONTEXT_FOR_AI.md) | detailed Chunk 1 context |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/OPERATIONS.md`](docs/OPERATIONS.md) | model architecture, deployment notes |
| [`CLAUDE.md`](CLAUDE.md) | setup instructions and conventions for contributors' coding assistants |
| [`THIRD_PARTY.md`](THIRD_PARTY.md), `DATASET_*.txt` | third-party code and dataset licences |

## Before v6: v3, v4 and v5

v5 ("Geometric Chess Policy System v0.5") is the base v6 builds on: learned Q/K/V attention
with geometric and attack relations, SwiGLU feed-forward layers and top-two mixture-of-experts
routing, choosing a move in one forward pass with no search. It improved mate-in-one accuracy
from 34.9% to 79.7%, but stayed around 100 cp lost per move on T1 and scored +0 =2 −14 against
Stockfish 1600. Its full README is kept in [`docs/README_v5.md`](docs/README_v5.md); results
are in [`RESULTS.md`](RESULTS.md), [`RESULTS_V4.md`](RESULTS_V4.md) and
[`RESULTS_V3.md`](RESULTS_V3.md), and v3/v4 notes in [`README_V3.md`](README_V3.md) and
[`README_V4.md`](README_V4.md).
