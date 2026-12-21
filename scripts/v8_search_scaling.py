"""Chunk 3: search-scaling curve (cp loss vs search budget) on positions spread over many games.

Budgets: raw policy, 2-ply search (v6_eval.search_choices, top-6), and PUCT MCTS at several
simulation counts with chunk 2's settings (c_puct 1.5, batch 4, virtual loss 0.1). Positions
are every ``--stride``-th row from ``--offset``, so they come from hundreds of games (chunk 2's
benchmark used the first 300 dev rows = 3 games). Every budget is scored paired against the raw
policy on the same positions, with bootstrap intervals over whole games. Nothing is tuned here:
c_puct and the other settings are chunk 2's dev choices. Resumable: finished budgets are kept.

  PYTHONPATH=src python scripts/v8_search_scaling.py --data data/v6/t1_d14 --stride 20 \
      --model runs/v6/scale_L_1M/best.pt --sims 32 64 128 200 400 --out results/v8/x.json
"""

import argparse
import json
from pathlib import Path
import time

import chess
import numpy as np
import torch

from chess_policy.encoding import move_id
from chess_policy.mcts import MCTS, MCTSConfig
from chess_policy.v6_data import V6Dataset
from chess_policy.v6_eval import bootstrap, search_choices
from chess_policy.v6_model import load_any
from chess_policy.v6_train import choice_metrics, to_device


@torch.no_grad()
def orders_for(model, dataset, rows, device, batch_size=256):
    out = []
    for s in range(0, len(rows), batch_size):
        idx = rows[s:s + batch_size]  # already sorted
        b = to_device(dataset.batch(idx), device)
        logits = model(b["pieces"], b["geometry"], b["attacks"], b["legal"])["logits"]
        order = logits.float().argsort(-1, descending=True).cpu().numpy()
        out.extend(row[: dataset.lengths[i]] for row, i in zip(order, idx))
    return out


def mcts_choices(model, fens, device, config, log_every=50):
    mcts = MCTS(model, device, config)
    choice, seconds = [], []
    for i, fen in enumerate(fens):
        board = chess.Board(fen)
        legal = sorted(board.legal_moves, key=move_id)
        t0 = time.perf_counter()
        best = mcts.search(board)["best_move"]
        seconds.append(time.perf_counter() - t0)
        choice.append(legal.index(best) if best in legal else 0)
        if log_every and (i + 1) % log_every == 0:
            print(f"  {i + 1}/{len(fens)}  {np.mean(seconds):.2f} s/move", flush=True)
    return np.array(choice), float(np.mean(seconds))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--sims", type=int, nargs="*", default=[32, 64, 128, 200, 400])
    ap.add_argument("--c-puct", type=float, default=1.5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--vl-weight", type=float, default=0.1)
    ap.add_argument("--no-two-ply", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    device = torch.device("cpu")
    dataset = V6Dataset(a.data)
    rows = np.arange(a.offset, len(dataset), a.stride)
    fens_all = (dataset.dir / "fen.txt").read_text().split("\n")
    fens = [fens_all[i] for i in rows]
    games = dataset.game[rows]
    cp_rows = [np.asarray(dataset.cp[dataset.offsets[i]:dataset.offsets[i + 1]]) for i in rows]
    lengths = dataset.lengths[rows]
    model = load_any(a.model, device)

    out_path = Path(a.out)
    report = json.loads(out_path.read_text()) if out_path.exists() else {}
    report.update(data=a.data, model=a.model, name=a.name or Path(a.model).parent.name,
                  rows=len(rows), games=int(len(np.unique(games))), stride=a.stride,
                  offset=a.offset, c_puct=a.c_puct, batch_size=a.batch_size,
                  vl_weight=a.vl_weight)
    report.setdefault("budgets", {})
    choices = {k: np.array(v["choice"]) for k, v in report["budgets"].items()}

    def save():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=1) + "\n")

    def record(key, choice, seconds, **extra):
        per = choice_metrics(cp_rows, lengths, choice)
        entry = dict(extra, sec_per_move=round(seconds, 4), choice=[int(c) for c in choice],
                     **bootstrap(per, games))
        if "policy" in choices and key != "policy":
            ref = choice_metrics(cp_rows, lengths, choices["policy"])
            entry["paired_vs_policy"] = bootstrap(
                {k: per[k] - ref[k] for k in ("cp_loss", "best_rate", "blunder_rate")}, games)
        choices[key] = choice
        report["budgets"][key] = entry
        save()
        line = f"{key:10s} cp lost {entry['cp_loss']['mean']:6.1f} " \
               f"[{entry['cp_loss']['lo']:.1f}, {entry['cp_loss']['hi']:.1f}]" \
               f"  blunders {100 * entry['blunder_rate']['mean']:4.1f}%  {seconds:.3f} s/move"
        if "paired_vs_policy" in entry:
            d = entry["paired_vs_policy"]["cp_loss"]
            line += f"  vs policy {d['mean']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}]"
        print(line, flush=True)

    print(f"{len(rows)} positions from {report['games']} games", flush=True)
    t0 = time.perf_counter()
    orders = orders_for(model, dataset, rows, device)
    t_policy = (time.perf_counter() - t0) / len(rows)
    if "policy" not in report["budgets"]:
        record("policy", np.array([o[0] for o in orders]), t_policy, kind="policy", nodes=0)
    if not a.no_two_ply and "2ply" not in report["budgets"] and model.config.value_head:
        t0 = time.perf_counter()
        choice = search_choices(model, fens, orders, device, k=6)
        record("2ply", choice, (time.perf_counter() - t0) / len(rows), kind="2ply", nodes=None)
    for n in a.sims:
        key = f"mcts{n}"
        if key in report["budgets"]:
            continue
        config = MCTSConfig(simulations=n, c_puct=a.c_puct, batch_size=a.batch_size,
                            virtual_loss_weight=a.vl_weight, temperature=0.0)
        choice, seconds = mcts_choices(model, fens, device, config)
        record(key, choice, seconds, kind="mcts", nodes=n)
    return report


if __name__ == "__main__":
    main()
