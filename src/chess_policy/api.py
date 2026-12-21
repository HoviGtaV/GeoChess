"""Optional local ASGI adapter. Deploy behind authentication and TLS if exposed.

v5 checkpoints in policy mode are served by v5's ``inference.Policy`` exactly as before; v6/v7
checkpoints (and MCTS search) go through ``v6_inference.V6Engine``. ``GET /`` serves a small
playable board (``POST /play``) for the demo.
"""

from typing import Annotated
import chess
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from .data import sha256
from .v6_inference import load_engine


class PredictRequest(BaseModel):
    fen: Annotated[str, Field(min_length=15, max_length=128)]
    top_k: Annotated[int, Field(ge=0, le=256)] = 5
    temperature: Annotated[float, Field(ge=0, le=10, allow_inf_nan=False)] = 0
    seed: Annotated[int | None, Field(ge=0)] = None


class PlayRequest(BaseModel):
    fen: Annotated[str, Field(min_length=15, max_length=128)] = chess.STARTING_FEN
    move: Annotated[str | None, Field(min_length=4, max_length=5)] = None
    reply: bool = True


def _state(board):
    outcome = board.outcome(claim_draw=True)
    return {
        "fen": board.fen(),
        "turn": "white" if board.turn else "black",
        "legal": sorted(m.uci() for m in board.legal_moves),
        "check": board.is_check(),
        "result": outcome.result() if outcome else None,
        "reason": outcome.termination.name.lower() if outcome else None,
    }


def create_app(checkpoint, device="cpu", threads=4, *, search="policy", **mcts_options):
    policy = load_engine(checkpoint, device, threads, search=search, **mcts_options)
    model_id = sha256(checkpoint)
    name = getattr(policy, "engine_name", "Geometric Move Transformer 0.5")
    app = FastAPI(title="Geometric Chess Policy", version="0.6.0")

    @app.get("/health")
    def health():
        return {"status": "ready", "model_sha256": model_id, "search": search != "policy",
                "search_mode": search, "engine": name}

    @app.post("/predict")
    def predict(request: PredictRequest):
        try:
            return policy.predict(
                request.fen, top_k=request.top_k, temperature=request.temperature, seed=request.seed
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/play")
    def play(request: PlayRequest):
        """Apply the human move (if any), then the engine's reply; return the new state."""
        try:
            board = chess.Board(request.fen)
            if not board.is_valid():
                raise ValueError("invalid position")
            human = None
            if request.move:
                move = chess.Move.from_uci(request.move)
                if move not in board.legal_moves:
                    raise ValueError("illegal move " + request.move)
                human = board.san(move)
                board.push(move)
            reply = None
            if request.reply and board.outcome(claim_draw=True) is None:
                result = policy.predict(board, top_k=5)
                move = chess.Move.from_uci(result["move"])
                reply = {"uci": move.uci(), "san": board.san(move),
                         "value": result.get("value"), "search_nodes": result["search_nodes"],
                         "milliseconds": result["milliseconds"], "top": result["moves"]}
                board.push(move)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"human": human, "reply": reply, **_state(board)}

    @app.get("/", response_class=HTMLResponse)
    def demo():
        from .demo_page import PAGE

        return PAGE.replace("__ENGINE__", name)

    return app
