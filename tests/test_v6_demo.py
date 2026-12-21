"""Chunk 3 demo adapter: v6/v7 checkpoints through UCI and HTTP, raw policy and PUCT MCTS."""

from io import StringIO
from pathlib import Path

import chess
import pytest
import torch

from chess_policy.inference import Policy
from chess_policy.uci import serve_uci
from chess_policy.v6_inference import V6Engine, checkpoint_version, load_engine
from chess_policy.v6_model import V6Config, V6Policy, save_v6

ROOT = Path(__file__).resolve().parents[1]
V5 = ROOT / "checkpoints" / "policy_v5.pt"
REAL = ROOT / "runs" / "v7" / "v7_S_distill_L" / "best.pt"


def _save(tmp_path, value_head=True, name="m.pt"):
    torch.manual_seed(0)
    config = V6Config(width=32, layers=2, heads=4, experts=4, attention="hard_ray",
                      value_head=value_head)
    path = tmp_path / name
    save_v6(path, V6Policy(config).eval(), {"test": True})
    return path


@pytest.fixture
def ckpt(tmp_path):
    return _save(tmp_path)


def test_policy_mode_contract(ckpt):
    engine = V6Engine(ckpt, threads=1)
    result = engine.predict(chess.Board(), top_k=3)
    assert result["status"] == "ok" and result["search"] == "policy"
    assert chess.Move.from_uci(result["move"]) in chess.Board().legal_moves
    assert result["legal_moves"] == 20 and len(result["moves"]) == 3
    assert result["move"] == result["moves"][0]["uci"]
    assert result["search_nodes"] == 0 and -1 <= result["value"] <= 1
    probabilities = [m["probability"] for m in result["moves"]]
    assert probabilities == sorted(probabilities, reverse=True)
    full = engine.predict(chess.Board(), top_k=0)
    assert abs(sum(m["probability"] for m in full["moves"]) - 1) < 1e-4


def test_mcts_mode_uses_visits(ckpt):
    engine = V6Engine(ckpt, threads=1, search="mcts", simulations=24)
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    result = engine.predict(board, top_k=0)
    assert result["search"] == "mcts" and result["search_nodes"] == 24
    assert chess.Move.from_uci(result["move"]) in board.legal_moves
    visits = [m["visits"] for m in result["moves"]]
    assert visits == sorted(visits, reverse=True) and sum(visits) == 23  # root eval + 23
    assert result["moves"][0]["uci"] == result["move"]
    assert "root_value" in result and "mcts N=24" in engine.engine_name


def test_mcts_finds_mate_in_one(ckpt):
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")  # Ra8#
    result = V6Engine(ckpt, threads=1, search="mcts", simulations=200).predict(board)
    assert result["move"] == "a1a8"


def test_terminal_and_invalid(ckpt):
    engine = V6Engine(ckpt, threads=1)
    mate = "r1bqkb1r/pppp1Qpp/2n5/4p3/2B1n3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4"
    assert engine.predict(mate)["status"] == "terminal"
    with pytest.raises(ValueError):
        engine.predict(chess.Board(), top_k=-1)
    with pytest.raises(ValueError):
        V6Engine(ckpt, search="beam")


def test_sampling_is_seeded(ckpt):
    engine = V6Engine(ckpt, threads=1)
    a = engine.predict(chess.Board(), temperature=1.0, seed=3)["move"]
    assert a == engine.predict(chess.Board(), temperature=1.0, seed=3)["move"]


def test_mcts_requires_value_head(tmp_path):
    with pytest.raises(ValueError, match="value head"):
        V6Engine(_save(tmp_path, value_head=False), search="mcts")


def test_load_engine_routes_by_checkpoint(ckpt):
    assert checkpoint_version(ckpt) == 6
    assert isinstance(load_engine(ckpt, threads=1), V6Engine)
    if V5.exists():
        assert isinstance(load_engine(V5, threads=1), Policy)  # v5 behaviour unchanged
        with pytest.raises(ValueError, match="value head"):
            load_engine(V5, threads=1, search="mcts")


def test_v5_policy_still_rejects_v6(ckpt):
    with pytest.raises(Exception):
        Policy(ckpt, threads=1)


def test_uci_with_v6_policy_and_mcts(ckpt):
    for engine, info in ((V6Engine(ckpt, threads=1), "direct policy search_nodes=0"),
                         (V6Engine(ckpt, threads=1, search="mcts", simulations=16),
                          "mcts search_nodes=16")):
        source = StringIO("uci\nisready\nposition startpos moves e2e4\ngo\n"
                          "position startpos moves e2e4\ngo searchmoves e7e5\nquit\n")
        sink = StringIO()
        serve_uci(engine, source, sink)
        out = sink.getvalue()
        assert "id name GeoChess v6" in out and "uciok" in out and "readyok" in out
        assert info in out and "bestmove e7e5" in out
        first = [x for x in out.splitlines() if x.startswith("bestmove")][0].split()[1]
        board = chess.Board()
        board.push_uci("e2e4")
        assert chess.Move.from_uci(first) in board.legal_moves


def test_http_v6_predict_and_play(ckpt):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from chess_policy.api import create_app

    client = TestClient(create_app(ckpt, threads=1, search="mcts", simulations=8))
    health = client.get("/health").json()
    assert health["search"] is True and health["search_mode"] == "mcts"
    answer = client.post("/predict", json={"fen": chess.STARTING_FEN, "top_k": 2}).json()
    assert answer["search_nodes"] == 8 and len(answer["moves"]) == 2
    assert client.post("/predict", json={"fen": "8/8/8/8/8/8/8/8 w - - 0 1"}).status_code == 422

    start = client.post("/play", json={"fen": chess.STARTING_FEN, "reply": False}).json()
    assert start["reply"] is None and len(start["legal"]) == 20 and start["turn"] == "white"
    played = client.post("/play", json={"fen": chess.STARTING_FEN, "move": "e2e4"}).json()
    assert played["human"] == "e4" and played["turn"] == "white"
    board = chess.Board()
    board.push_uci("e2e4")
    assert chess.Move.from_uci(played["reply"]["uci"]) in board.legal_moves
    assert client.post("/play", json={"fen": chess.STARTING_FEN, "move": "e2e5"}).status_code == 422
    page = client.get("/")
    assert page.status_code == 200 and "GeoChess" in page.text and "/play" in page.text


def test_http_v5_unchanged():
    pytest.importorskip("fastapi")
    if not V5.exists():
        pytest.skip("v5 checkpoint not present")
    from fastapi.testclient import TestClient
    from chess_policy.api import create_app

    client = TestClient(create_app(V5, threads=1))
    assert client.get("/health").json()["search"] is False
    answer = client.post("/predict", json={"fen": chess.STARTING_FEN}).json()
    assert answer["search_nodes"] == 0


@pytest.mark.skipif(not REAL.exists(), reason="chunk 2 checkpoints not unzipped")
def test_real_v7_checkpoint_loads():
    engine = V6Engine(REAL, threads=1, search="mcts", simulations=16)
    result = engine.predict(chess.Board(), top_k=1)
    assert result["status"] == "ok" and result["value"] is not None
