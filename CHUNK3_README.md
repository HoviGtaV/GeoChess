# GeoChess Chunk 3 — what is in this zip

Chunk 3 (teammate 2): demo adapter, full Phase 5 evaluation, figures, report and slides.
Built on top of the `chunk2-search` branch (commit `cb17bdd`). Nothing in `runs/v6`, `runs/v7`,
`results/v6` or `results/v7` was changed. All new results are in `results/v8/`.

## How to apply

Either unzip at the repo root (the files keep their repo paths), or apply the four commits:

```bash
git checkout chunk2-search
git am patches/*.patch
```

Then `ruff check src tests scripts` and `STOCKFISH=<path> pytest tests -q` → 64 passed.

## Headline results

| | Result |
| --- | --- |
| T1 cp lost / move, scale_L_1M vs v5 | 49.0 vs 101.7 (paired −52.7 [−56.2, −49.2]) |
| Geometry masks (hard_ray − C, 3 seeds, T1) | −10.0 cp [−11.9, −8.2] |
| MCTS vs raw policy on T1 (519 positions, 517 games) | −4.2 to −8.4 cp at N = 32…400; 2-ply +4.4 |
| Elo pool (15 players, 1,680 games, Random = 0) | L + MCTS +958, between Stockfish 1600 (+829) and 1800 (+1007); L policy +704; v5 +345 |
| MCTS vs same model's policy, head to head | +12 =2 −2 (≈ +254 Elo) |
| Value calibration ECE on T1, S model | 0.0306 → 0.0041 (v7 pure Stockfish value) |

## New files

* `src/chess_policy/v6_inference.py`, `demo_page.py` — `V6Engine` (policy or PUCT MCTS) and a playable board.
* `src/chess_policy/uci.py`, `api.py`, `cli.py` — now load v6/v7 checkpoints; `--search mcts --simulations 64 --c-puct 1.5`.
* `tests/test_v6_demo.py` — 12 tests.
* `scripts/v8_search_scaling.py`, `scripts/v8_figures.py`, `scripts/v8_run_chain.sh`.
* `geochesszero/prototypes/03_method_comparison/players.py` (MCTS player: `v6:<ckpt>:mcts:n=64:c=1.5`), `tournament_v8.json`.
* `results/v8/` — `t1_all.json` (52 checkpoints), `calibration_{dev,t1}.json`, `search_scaling_{t1,dev}_L.json`, `tournament_v8.json`, `figures/`.

## Demo

```bash
export PYTHONPATH=src     # PowerShell: $env:PYTHONPATH = "src"
python -m chess_policy.cli serve --checkpoint runs/v6/scale_L_1M/best.pt --search mcts --simulations 64
# open http://127.0.0.1:8000
```

## Notes

* Ran on a 2-core CPU, no GPU: the tournament used 8 openings and the search curve ~500 positions.
  With more cores, rerun the tournament with `--openings 16` or `32`.
* `tournament_v8.json` points at `tools/stockfish/stockfish` (Linux). On Windows use `stockfish.exe`.
* The 2-ply player was left out of the tournament (≈3 s/move on CPU; already shown weaker).
* No LLM baseline (Ollama not available).
* Chunk 2's MCTS benchmark used the first 300 dev rows = 3 games; the Chunk 3 curve spans hundreds of games and finds about half the gain.
