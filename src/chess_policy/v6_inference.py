"""Demo inference for v6/v7 checkpoints: raw policy or PUCT MCTS (chunk 3 demo adapter).

v5's ``inference.Policy`` is left untouched: it only loads v5-format checkpoints. ``V6Engine``
loads any checkpoint through ``v6_model.load_any`` and returns the same JSON contract as
``Policy.predict`` (plus ``value`` and search statistics), so the UCI loop in ``uci.py`` and the
HTTP app in ``api.py`` can serve either. ``load_engine`` picks the right class for a file.
"""

from pathlib import Path
import math
import threading
import time

import chess
import numpy as np
import torch

from .encoding import collate, encode, id_move
from .mcts import MCTS, MCTSConfig
from .v6_model import load_any

SEARCH_MODES = ("policy", "mcts")
# Chunk 2's recommended inference defaults (CHUNK2_HANDOFF.md, "Notes for Chunk 3").
DEFAULT_SIMULATIONS = 64
DEFAULT_C_PUCT = 1.5
DEFAULT_BATCH = 4
DEFAULT_VIRTUAL_LOSS = 0.1


def checkpoint_version(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return payload.get("checkpoint_version")


class V6Engine:
    """Policy or MCTS move selection for a V6Policy (v6/v7 checkpoints, or v5 wrapped)."""

    def __init__(self, checkpoint: Path, device="cpu", threads=4, *, search="policy",
                 simulations=DEFAULT_SIMULATIONS, c_puct=DEFAULT_C_PUCT,
                 batch_size=DEFAULT_BATCH, virtual_loss=DEFAULT_VIRTUAL_LOSS):
        if threads < 1:
            raise ValueError("threads must be positive")
        if search not in SEARCH_MODES:
            raise ValueError(f"search must be one of {SEARCH_MODES}")
        if simulations < 1:
            raise ValueError("simulations must be positive")
        torch.set_num_threads(threads)
        self.device = torch.device(device)
        self.model = load_any(checkpoint, self.device)
        self.has_value = bool(self.model.config.value_head)
        if search == "mcts" and not self.has_value:
            raise ValueError("MCTS needs a checkpoint with a value head")
        self.search = search
        self.config = MCTSConfig(c_puct=c_puct, simulations=simulations,
                                 batch_size=batch_size, virtual_loss_weight=virtual_loss)
        self.mcts = MCTS(self.model, self.device, self.config) if search == "mcts" else None
        self.lock = threading.Lock()
        size = sum(p.numel() for p in self.model.parameters())
        self.engine_name = f"GeoChess v6 ({self.model.config.attention}, {size / 1e6:.1f}M"
        self.engine_name += f", mcts N={simulations})" if search == "mcts" else ", policy)"

    def _network(self, board):
        encoded = encode(board)
        batch = {k: v.to(self.device) for k, v in collate([encoded]).items()}
        out = self.model(batch["pieces"], batch["geometry"], batch["attacks"], batch["legal"])
        logits = out["logits"][0].float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("nonfinite policy logits")
        value = float(out["value"][0]) if "value" in out else None
        moves = [id_move(int(token)) for token in encoded["legal"]]
        return moves, logits, value

    def predict(self, position, *, top_k=5, temperature=0.0, seed=None):
        if not math.isfinite(temperature) or temperature < 0 or top_k < 0:
            raise ValueError("temperature and top_k must be nonnegative and finite")
        board = chess.Board(position) if isinstance(position, str) else position.copy(stack=True)
        if not board.is_valid() or board.chess960:
            raise ValueError("expected valid orthodox chess")
        outcome = board.outcome(claim_draw=False)
        if outcome is not None:
            return {"status": "terminal", "move": None, "moves": [],
                    "result": outcome.result(), "reason": outcome.termination.name.lower()}
        start = time.perf_counter()
        with self.lock, torch.inference_mode():
            moves, logits, value = self._network(board)
            priors = logits.softmax(-1).cpu().numpy().astype(float)
            stats = self.mcts.search(board) if self.mcts is not None else None
        rng = np.random.default_rng(seed)
        if stats is None:
            scores = priors
            nodes = 0
        else:
            visits = stats["visits"]
            counts = np.array([visits.get(m.uci(), 0) for m in moves], dtype=float)
            scores = counts / counts.sum() if counts.sum() > 0 else priors
            nodes = int(stats.get("simulations", self.config.simulations))
        order = sorted(range(len(moves)), key=lambda i: (-scores[i], -priors[i], moves[i].uci()))
        if temperature > 0:
            if stats is None:
                weights = ((logits.double() - logits.double().max()) / temperature).softmax(-1)
                weights = weights.cpu().numpy()
            else:
                weights = np.power(np.maximum(scores, 0), 1.0 / temperature)
                weights = weights if weights.sum() > 0 else priors
            selected = int(rng.choice(len(moves), p=weights / weights.sum()))
        else:
            selected = order[0]
        count = min(top_k or len(moves), len(moves))
        listed = []
        for i in order[:count]:
            row = {"uci": moves[i].uci(), "san": board.san(moves[i]),
                   "probability": float(scores[i])}
            if stats is not None:
                row["prior"] = float(priors[i])
                row["visits"] = int(stats["visits"].get(moves[i].uci(), 0))
            listed.append(row)
        result = {
            "status": "ok",
            "move": moves[selected].uci(),
            "legal_moves": len(moves),
            "moves": listed,
            "entropy_nats": float(-(priors * np.log(np.maximum(priors, 1e-30))).sum()),
            "milliseconds": 1000 * (time.perf_counter() - start),
            "temperature": temperature,
            "search": self.search,
            "search_nodes": nodes,
            "value": value,
        }
        if stats is not None:
            result["root_value"] = float(stats.get("root_value", 0.0))
        return result


def load_engine(checkpoint, device="cpu", threads=4, *, search="policy", **mcts_options):
    """v5-format checkpoints in policy mode keep v5's own ``Policy``; everything else -> V6Engine."""
    if search == "policy" and checkpoint_version(checkpoint) != 6:
        from .inference import Policy

        return Policy(checkpoint, device, threads)
    return V6Engine(checkpoint, device, threads, search=search, **mcts_options)
