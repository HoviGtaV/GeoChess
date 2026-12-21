"""Chunk 3 figures for the report and slides (static PNGs in results/v8/figures/).

  PYTHONPATH=src python scripts/v8_figures.py attention
  PYTHONPATH=src python scripts/v8_figures.py calibration
  PYTHONPATH=src python scripts/v8_figures.py scaling | ablation | search | elo | all

Colours follow the reference data-viz palette (light mode): categorical slots in fixed order,
one-hue blue ramp for magnitude, text in neutral inks.
"""

import json
import sys
from pathlib import Path

import chess
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "v8" / "figures"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
GLYPH = {"K": "\u265A", "Q": "\u265B", "R": "\u265C", "B": "\u265D", "N": "\u265E", "P": "\u265F"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 11,
    "axes.titlelocation": "left", "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})


SLIDE = "--slide" in sys.argv  # bigger type, saved as *_slide.png for the deck
if SLIDE:
    plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "xtick.labelsize": 12,
                         "ytick.labelsize": 12, "axes.labelsize": 12.5})


def _save(fig, name):
    if SLIDE:
        name = name.replace(".png", "_slide.png")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def _json(path):
    return json.loads((ROOT / path).read_text())


# --------------------------------------------------------------------------------------
# Attention maps
# --------------------------------------------------------------------------------------

ATT_FEN = "2r2rk1/pp1bqppp/2n1pn2/3p4/3P1B2/2PB1N2/PP1Q1PPP/R4RK1 w - - 4 13"
# one query piece per geometry: rook a1, bishop d3, knight f3, king g1
ATT_QUERIES = [("Rook head", "a1"), ("Bishop head", "d3"), ("Knight head", "f3"),
               ("King head", "g1")]


def _draw_board(ax, board, values, query, cmap, vmax, title):
    grid = np.zeros((8, 8))
    for sq in range(64):
        grid[7 - sq // 8, sq % 8] = values[sq]
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=vmax, extent=(0, 8, 0, 8))
    for x in range(9):
        ax.plot([x, x], [0, 8], color="#d0d0d0", lw=0.4)
        ax.plot([0, 8], [x, x], color="#d0d0d0", lw=0.4)
    for sq, piece in board.piece_map().items():
        f, r = sq % 8, sq // 8
        white = piece.color == chess.WHITE
        ax.text(f + 0.5, r + 0.45, GLYPH[piece.symbol().upper()], ha="center", va="center",
                fontsize=15, color="#ffffff" if white else "#111111",
                path_effects=_outline(white))
    q = chess.parse_square(query)
    ax.add_patch(plt.Rectangle((q % 8, q // 8), 1, 1, fill=False, ec=SERIES[1], lw=2.4))
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 8)
    ax.set_xticks(np.arange(8) + 0.5, list("abcdefgh"), fontsize=7)
    ax.set_yticks(np.arange(8) + 0.5, list("12345678"), fontsize=7)
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=10, loc="left")


def _outline(white):
    from matplotlib import patheffects

    return [patheffects.withStroke(linewidth=1.4, foreground="#111111" if white else "#ffffff")]


def attention(ckpt="runs/v6/scale_L_1M/best.pt", layer=0):
    import torch

    from chess_policy.encoding import collate, encode
    from chess_policy.v6_model import load_any

    model = load_any(ROOT / ckpt)
    board = chess.Board(ATT_FEN)
    b = collate([encode(board)])
    args = (b["pieces"], b["geometry"], b["attacks"], b["legal"])
    with torch.no_grad():
        weights = model.attention_maps(*args, layer=layer)[0]  # (H, 65, 65)
        mask = model.head_mask(b["pieces"])[0]  # (H, 65, 65), 0 or -inf
    heads = weights.shape[0]
    fig, axes = plt.subplots(2, 4, figsize=(12.4, 7.6), gridspec_kw={"hspace": 0.32})
    for g, (label, sq) in enumerate(ATT_QUERIES):
        q = chess.parse_square(sq)
        allowed = torch.isfinite(mask[g, q, :64]).float().numpy()
        # heads g, g+4, ... share geometry g: average them
        att = weights[g::4, q, :64].mean(0).numpy()
        _draw_board(axes[0, g], board, allowed, sq, BLUES, 1.6,
                    f"{label}: allowed from {sq}")
        _draw_board(axes[1, g], board, att, sq, BLUES, max(att.max(), 1e-6),
                    f"{label}: learned attention")
    fig.suptitle("Geometry-masked attention (hard_ray): each head can only look along its "
                 "piece's moves, and rook/bishop rays stop at the first piece",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.text(0.01, 0.005, f"Model {Path(ckpt).parent.name}, layer {layer}, {heads} heads "
             f"(heads sharing a geometry averaged). Orange square = the querying piece. Top: "
             "squares the mask lets it see. Bottom: where it actually looks (darker = more).",
             fontsize=8.5, color=INK2)
    fig.subplots_adjust(left=0.03, right=0.99, top=0.88, bottom=0.07, wspace=0.12)
    _save(fig, f"attention_hard_ray_layer{layer}.png")


# --------------------------------------------------------------------------------------
# Value calibration (reliability diagrams, small multiples)
# --------------------------------------------------------------------------------------

CAL_MODELS = [("C_value_s0", "C: soft + value (S)"), ("att_hard_ray_s0", "hard_ray (S)"),
              ("v7_S_pure_sf", "v7 S, pure Stockfish value"), ("v7_S_distill_L", "v7 S distilled"),
              ("scale_L_1M", "L 1M (v6 best)"), ("v7_L_az_s0", "v7 L AlphaZero fine-tune")]


def calibration(path="results/v8/calibration_dev.json", tag="dev"):
    data = _json(path)
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.6), sharex=True, sharey=True)
    for ax, (key, label) in zip(axes.flat, CAL_MODELS):
        m = data[key]
        bins = [b for b in m["bins"] if b["count"] > 0]
        x = [b["mean_pred_prob"] for b in bins]
        y = [b["mean_sf_prob"] for b in bins]
        size = np.array([b["count"] for b in bins], float)
        ax.plot([0, 1], [0, 1], color="#9c9c9c", lw=1, ls=(0, (4, 3)), zorder=1)
        for xi, yi in zip(x, y):
            ax.plot([xi, xi], [xi, yi], color=SERIES[7], lw=1.2, alpha=0.6, zorder=2)
        ax.plot(x, y, color=SERIES[0], lw=2, zorder=3)
        ax.scatter(x, y, s=18 + 160 * size / size.max(), color=SERIES[0], ec=SURFACE, lw=2,
                   zorder=4)
        ax.set_title(label, fontsize=10)
        ax.text(0.04, 0.93, f"ECE {m['ece_sf']:.4f}\nMSE {m['mse_sf']:.4f}",
                transform=ax.transAxes, va="top", fontsize=9, color=INK)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
    for ax in axes[1]:
        ax.set_xlabel("predicted expected score (value head)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Stockfish expected score")
    fig.suptitle(f"Value-head calibration on {'dev (22,341 positions)' if tag == 'dev' else 'T1 (10,378 positions)'}"
                 ": closer to the diagonal is better", x=0.01, ha="left", fontsize=12,
                 fontweight="bold")
    fig.text(0.01, 0.005, "10 equal-width bins; dot size = positions in the bin; red ticks = gap "
             "to perfect calibration. ECE = expected calibration error vs Stockfish 15.1.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    _save(fig, f"calibration_{tag}.png")


# --------------------------------------------------------------------------------------
# T1 scaling and ablation
# --------------------------------------------------------------------------------------

def _t1():
    return _json("results/v8/t1_all.json")["models"]


def _cp(models, key):
    return models[key]["cp_loss"]


def scaling():
    models = _t1()
    sizes = [("70K", 70_000), ("140K", 140_000), ("279K", 279_365), ("1M", 987_261)]
    fig, ax = plt.subplots(figsize=(8, 5))
    for color, (size, label) in zip(SERIES, [("S", "S  0.3M params"), ("M", "M  2.9M params"),
                                             ("L", "L  11.6M params")]):
        xs, ys, lo, hi = [], [], [], []
        for tag, n in sizes:
            c = _cp(models, f"scale_{size}_{tag}")
            xs.append(n)
            ys.append(c["mean"])
            lo.append(c["lo"])
            hi.append(c["hi"])
        ax.fill_between(xs, lo, hi, color=color, alpha=0.12, lw=0)
        ax.plot(xs, ys, color=color, lw=2, marker="o", ms=7, mec=SURFACE, mew=2)
        nudge = {"M": 7, "L": -7}.get(size, 0)
        ax.annotate(label, (xs[-1], ys[-1]), xytext=(10, nudge), textcoords="offset points",
                    va="center", fontsize=9.5, color=INK)
    d = _cp(models, "v7_S_distill_L")
    ax.errorbar([279_365], [d["mean"]], yerr=[[d["mean"] - d["lo"]], [d["hi"] - d["mean"]]],
                fmt="D", color=SERIES[6], ms=7, mec=SURFACE, mew=1.5, capsize=3, lw=1.2)
    ax.annotate("S distilled from L (v7)", (279_365, d["mean"]), xytext=(-12, -4),
                textcoords="offset points", ha="right", va="top", fontsize=9, color=INK)
    v5 = _cp(models, "v5")["mean"]
    ax.axhline(v5, color="#9c9c9c", lw=1, ls=(0, (4, 3)))
    ax.text(72_000, v5 - 1.5, f"v5 checkpoint {v5:.1f}", va="top", fontsize=9, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks([n for _, n in sizes], ["70K", "140K", "279K", "~1M"])
    ax.minorticks_off()
    ax.set_xlim(60_000, 2_000_000)
    ax.set_xlabel("training positions (log scale)")
    ax.set_ylabel("centipawns lost per move on T1 (lower is better)")
    ax.set_title("More data and bigger models both cut the loss (T1, hard_ray, seed 0)")
    _save(fig, "scaling_t1.png")


ABLATION = [("A_played", "A: behavioural cloning"), ("B_soft", "B: soft Stockfish targets"),
            ("C_value", "C: soft targets + value head"), ("moe_off", "C without experts"),
            ("att_plain", "plain attention (no geometry)"),
            ("att_hard_only", "hard masks, no learned biases"), ("att_hard", "hard masks"),
            ("att_hard_ray", "hard masks, rays stop at pieces")]


def ablation():
    models = _t1()
    rows = []
    for key, label in ABLATION:
        seeds = [_cp(models, f"{key}_s{i}")["mean"] for i in range(3)]
        rows.append((label, np.mean(seeds), seeds, key))
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    y = np.arange(len(rows))[::-1]
    for yi, (label, mean, seeds, key) in zip(y, rows):
        color = SERIES[0] if key == "att_hard_ray" else "#b5c7dd"
        ax.barh(yi, mean, height=0.62, color=color, zorder=2)
        ax.scatter(seeds, [yi] * 3, s=14, color=INK, zorder=3)
        ax.text(max(max(seeds), mean) + 2, yi, f"{mean:.1f}", va="center", fontsize=9.5,
                color=INK)
    v5 = _cp(models, "v5")["mean"]
    ax.axvline(v5, color="#9c9c9c", lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(v5 + 0.8, y[-1] - 0.55, f"v5 {v5:.1f}", fontsize=8.5, color=INK2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, max(v5, max(r[1] for r in rows)) * 1.12)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("centipawns lost per move on T1 (mean of 3 seeds; dots = seeds)")
    ax.set_title("Training objective and attention ablation (S models, 279K positions)")
    _save(fig, "ablation_t1.png")


# --------------------------------------------------------------------------------------
# Search scaling
# --------------------------------------------------------------------------------------

def search(path="results/v8/search_scaling_t1_L.json", tag="t1"):
    data = _json(path)
    b = data["budgets"]
    mcts = sorted((v["nodes"], v) for k, v in b.items() if k.startswith("mcts"))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"wspace": 0.28})
    xs = [n for n, _ in mcts]
    ys = [v["cp_loss"]["mean"] for _, v in mcts]
    ax.fill_between(xs, [v["cp_loss"]["lo"] for _, v in mcts],
                    [v["cp_loss"]["hi"] for _, v in mcts], color=SERIES[0], alpha=0.12, lw=0)
    ax.plot(xs, ys, color=SERIES[0], lw=2, marker="o", ms=7, mec=SURFACE, mew=2)
    for n, v in mcts:
        ax.annotate(f"{1000 * v['sec_per_move']:.0f} ms", (n, v["cp_loss"]["mean"]),
                    xytext=(0, -15), textcoords="offset points", ha="center", fontsize=8,
                    color=INK2)
    ax.annotate("PUCT MCTS", (xs[-1], ys[-1]), xytext=(10, 0), textcoords="offset points",
                va="center", fontsize=9.5, color=INK)
    pol = b["policy"]["cp_loss"]["mean"]
    ax.axhline(pol, color=SERIES[1], lw=2)
    ax.text(xs[0], pol + 0.6, f"raw policy {pol:.1f}", fontsize=9, color=INK, va="bottom")
    if "2ply" in b:
        tp = b["2ply"]["cp_loss"]["mean"]
        ax.axhline(tp, color=SERIES[7], lw=2, ls=(0, (5, 3)))
        ax.text(xs[0], tp + 0.6, f"2-ply search {tp:.1f}", fontsize=9, color=INK, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(xs, [str(n) for n in xs])
    ax.minorticks_off()
    ax.set_xlim(xs[0] / 1.25, xs[-1] * 1.9)
    ax.set_xlabel("MCTS simulations per move (log scale; labels = CPU time per move)")
    ax.set_ylabel("centipawns lost per move")
    ax.set_title("Search budget vs move quality")
    lo_y, hi_y = ax.get_ylim()
    ax.set_ylim(lo_y, hi_y + 0.12 * (hi_y - lo_y))
    keys = ["2ply"] * ("2ply" in b) + [f"mcts{n}" for n in xs]
    labels = ["2-ply"] * ("2ply" in b) + [f"N={n}" for n in xs]
    d = [b[k]["paired_vs_policy"]["cp_loss"] for k in keys]
    yy = np.arange(len(keys))[::-1]
    for yi, di, k in zip(yy, d, keys):
        color = SERIES[7] if k == "2ply" else SERIES[0]
        ax2.plot([di["lo"], di["hi"]], [yi, yi], color=color, lw=2)
        ax2.scatter([di["mean"]], [yi], s=46, color=color, ec=SURFACE, lw=2, zorder=3)
        ax2.text(di["hi"] + 0.6, yi, f"{di['mean']:+.1f}", va="center", fontsize=9, color=INK)
    ax2.axvline(0, color="#9c9c9c", lw=1)
    ax2.set_xlim(min(x["lo"] for x in d) - 2, max(x["hi"] for x in d) + 6)
    ax2.set_yticks(yy, labels)
    ax2.grid(axis="y", visible=False)
    ax2.set_xlabel("change in cp lost vs raw policy (paired, 95% CI; left = better)")
    ax2.set_title("Paired difference vs the raw policy")
    fig.suptitle(f"Search scaling, scale_L_1M on {data['rows']} {'T1' if tag == 't1' else 'dev'} positions from "
                 f"{data['games']} games (c_puct {data['c_puct']})", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.85, bottom=0.13)
    _save(fig, f"search_scaling_{tag}.png")


# --------------------------------------------------------------------------------------
# Elo pool
# --------------------------------------------------------------------------------------

def elo(path="results/v8/tournament_v8.json"):
    table = _json(path)["table"]
    fig, ax = plt.subplots(figsize=(8.6, 0.38 * len(table) + 1.4))
    y = np.arange(len(table))[::-1]
    for yi, r in zip(y, table):
        if r["name"].startswith("Stockfish"):
            color = "#9c9c9c"
        elif "MCTS" in r["name"]:
            color = SERIES[1]
        elif r["name"].startswith("v7"):
            color = SERIES[6]
        elif r["name"].startswith("v6"):
            color = SERIES[0]
        else:
            color = "#4d4d4d"
        ax.plot([r["elo_lo"], r["elo_hi"]], [yi, yi], color=color, lw=2)
        ax.scatter([r["elo"]], [yi], s=50, color=color, ec=SURFACE, lw=2, zorder=3)
        ax.text(r["elo_hi"] + 25, yi, f"{r['elo']:+.0f}  ({100 * r['score']:.0f}%)",
                va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [r["name"] for r in table])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Elo relative to random moves (95% bootstrap interval)")
    by = {r["name"]: r["elo"] for r in table}
    mcts = next((n for n in by if "MCTS" in n), None)
    pol = next((n for n in by if "(policy)" in n), None)
    title = "Round-robin Elo pool"
    if mcts and pol:
        title = f"MCTS adds {by[mcts] - by[pol]:+.0f} Elo to the best model (round robin, Random = 0)"
    ax.set_title(title)
    lo = min(r["elo_lo"] for r in table)
    hi = max(r["elo_hi"] for r in table)
    ax.set_xlim(lo - 50, hi + 330)
    _save(fig, "elo_pool.png")


# --------------------------------------------------------------------------------------

def main(argv):
    argv = [a for a in argv if a != "--slide"]
    which = argv[0] if argv else "all"
    jobs = {
        "attention": lambda: (attention(layer=0), attention(layer=5)),
        "calibration": lambda: (calibration(), calibration("results/v8/calibration_t1.json", "t1")),
        "scaling": scaling,
        "ablation": ablation,
        "search": lambda: (search(), search("results/v8/search_scaling_dev_L.json", "dev")),
        "elo": elo,
    }
    for name, job in jobs.items():
        if which in (name, "all"):
            job()


if __name__ == "__main__":
    main(sys.argv[1:])
