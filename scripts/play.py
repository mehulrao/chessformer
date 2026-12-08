"""Standalone 1-command browser server for playing ChessFormer searchless (0 tree search).

Usage:
  python scripts/play.py                                  # http://127.0.0.1:8000 (auto-downloads 898K from HF if needed)
  python scripts/play.py --model path/to/model.safetensors
  python scripts/play.py --hf mehulrao2/chessformer --port 8080 --device cpu

Features:
- You vs Model AND Model vs Model (Self-Play)
- Live HL-Gauss win-probability eval bar + centipawns + latency (ms)
- Top-5 policy probability bars + Top-3 board arrows on Lichess chessground
- Temperature & repetition-avoidance controls
- Auto-discovers local `.safetensors` / `.pt` files in `weights/` and Hugging Face variants (`898k`, `898k-grpo`, `8.93m`)
"""

from __future__ import annotations

import argparse
import json
import math
import mimetypes
import sys
import threading
import time
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import chess
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chessformer.encoding import encode_board, legal_slots
from chessformer.model import (
    DEFAULT_HF_REPO,
    load_checkpoint,
    load_checkpoint_from_hf,
)

CP_SCALE = 0.00368208  # Lichess centipawn <-> win-probability curve
VENDOR_DIR = ROOT / "web" / "vendor"


def _replay_board(moves: list[str], start_fen: str | None = None) -> chess.Board:
    board = chess.Board(start_fen) if start_fen else chess.Board()
    for uci in moves:
        mv = chess.Move.from_uci(uci)
        if mv not in board.legal_moves:
            raise ValueError(f"Illegal move: {uci}")
        board.push(mv)
    return board


def board_state(moves: list[str], start_fen: str | None = None) -> dict:
    board = chess.Board(start_fen) if start_fen else chess.Board()
    fens = [board.fen()]
    sans: list[str] = []
    ucis: list[str] = []
    for uci in moves:
        mv = chess.Move.from_uci(uci)
        if mv not in board.legal_moves:
            raise ValueError(f"Illegal move: {uci}")
        sans.append(board.san(mv))
        ucis.append(uci)
        board.push(mv)
        fens.append(board.fen())

    dests: dict[str, list[str]] = {}
    if not board.is_game_over(claim_draw=True):
        for mv in board.legal_moves:
            orig = chess.square_name(mv.from_square)
            dest = chess.square_name(mv.to_square)
            arr = dests.setdefault(orig, [])
            if dest not in arr:
                arr.append(dest)

    result = None
    if board.is_checkmate():
        score = "0-1" if board.turn == chess.WHITE else "1-0"
        winner = "Black" if board.turn == chess.WHITE else "White"
        result = {"score": score, "text": f"Checkmate · {winner} wins"}
    elif board.is_stalemate():
        result = {"score": "1/2-1/2", "text": "Draw by stalemate"}
    elif board.is_insufficient_material():
        result = {"score": "1/2-1/2", "text": "Draw · insufficient material"}
    elif board.can_claim_threefold_repetition() or board.is_repetition(3):
        result = {"score": "1/2-1/2", "text": "Draw by threefold repetition"}
    elif board.can_claim_fifty_moves():
        result = {"score": "1/2-1/2", "text": "Draw by 50-move rule"}

    return {
        "fen": board.fen(),
        "fens": fens,
        "sans": sans,
        "ucis": ucis,
        "turn": "white" if board.turn == chess.WHITE else "black",
        "check": board.is_check(),
        "dests": dests,
        "result": result,
        "ply": len(ucis),
    }


def _read_config_meta(cfg_path: Path) -> dict:
    if not cfg_path.exists():
        return {}
    try:
        return json.loads(cfg_path.read_text())
    except (OSError, ValueError):
        return {}


class ModelRegistry:
    """Thread-safe model discovery (local `weights/` + Hugging Face Hub) and LRU inference cache."""

    def __init__(
        self,
        device: str = "cpu",
        weights_dir: Path | None = None,
        hf_repo: str = DEFAULT_HF_REPO,
        explicit_model: Path | None = None,
        explicit_config: Path | None = None,
        max_cached: int = 4,
    ) -> None:
        self.device = torch.device(device)
        self.weights_dir = (weights_dir or (ROOT / "weights")).resolve()
        self.hf_repo = hf_repo
        self.explicit_model = explicit_model.resolve() if explicit_model else None
        self.explicit_config = explicit_config.resolve() if explicit_config else None
        self._max_cached = max_cached
        self._lock = threading.Lock()
        self._models: OrderedDict[str, torch.nn.Module] = OrderedDict()

    def list_models(self) -> dict:
        entries: list[dict] = []
        seen_paths: set[Path] = set()
        default_id: str | None = None

        # 1. Explicit CLI --model path (always becomes default)
        if self.explicit_model is not None and self.explicit_model.exists():
            p = self.explicit_model
            seen_paths.add(p)
            cfg = _read_config_meta(self.explicit_config) if self.explicit_config else {}
            item_id = f"file:{p.name}"
            entries.append(
                {
                    "id": item_id,
                    "source": "file",
                    "path": str(p),
                    "config_path": str(self.explicit_config) if self.explicit_config else None,
                    "name": cfg.get("name", p.stem),
                    "label": f"{cfg.get('name', p.stem)} (local · {p.stat().st_size / 1e6:.2f} MB)",
                    "params": cfg.get("params"),
                    "size_mb": round(p.stat().st_size / 1e6, 2),
                    "dm10k": cfg.get("dm10k_solved"),
                    "elo": cfg.get("pawn_proto_elo"),
                }
            )
            default_id = item_id

        # 2. Auto-discover local .safetensors and .pt files in weights/
        local_variants: dict[str, str] = {}
        if self.weights_dir.is_dir():
            candidates = sorted(
                list(self.weights_dir.glob("*.safetensors")) + list(self.weights_dir.glob("*.pt"))
            )
            for p in candidates:
                if p.name == "state.pt" or p.resolve() in seen_paths:
                    continue
                seen_paths.add(p.resolve())
                stem = p.stem
                base = stem.replace("_pure_bf16", "").replace("_bf16", "")
                cfg = _read_config_meta(self.weights_dir / f"{base}_config.json")
                if not cfg:
                    cfg = _read_config_meta(self.weights_dir / f"{stem}_config.json")
                item_id = f"local:{p.name}"
                name = cfg.get("name", stem)
                bits = [f"{p.stat().st_size / 1e6:.2f} MB"]
                if cfg.get("dm10k_solved") is not None:
                    bits.append(f"{cfg['dm10k_solved'] * 100:.1f}% DM10k")
                entries.append(
                    {
                        "id": item_id,
                        "source": "local",
                        "path": str(p.resolve()),
                        "config_path": None,
                        "name": name,
                        "label": f"{name} (local · {' · '.join(bits)})",
                        "params": cfg.get("params"),
                        "size_mb": round(p.stat().st_size / 1e6, 2),
                        "dm10k": cfg.get("dm10k_solved"),
                        "elo": cfg.get("pawn_proto_elo"),
                    }
                )
                if p.name in ("chessformer_898k_bf16.safetensors", "chessformer_1m_bf16.safetensors"):
                    local_variants["898k"] = item_id
                    if default_id is None:
                        default_id = item_id
                elif p.name in ("chessformer_898k-grpo_bf16.safetensors", "chessformer_898k_grpo_bf16.safetensors"):
                    local_variants["898k-grpo"] = item_id
                elif p.name in ("chessformer_8.93m_bf16.safetensors", "chessformer_9m_bf16.safetensors"):
                    local_variants["8.93m"] = item_id

        # 3. Hugging Face Hub variants (auto-downloaded via huggingface_hub when selected)
        for variant, fallback_name, fallback_mb in (
            ("898k", "ChessFormer-898K", 1.81),
            ("898k-grpo", "ChessFormer-898K-GRPO", 1.81),
            ("8.93m", "ChessFormer-8.93M", 17.88),
        ):
            if variant in local_variants:
                continue
            cfg = _read_config_meta(self.weights_dir / f"chessformer_{variant}_config.json")
            name = cfg.get("name", fallback_name)
            size_mb = round(cfg["size_bytes"] / 1e6, 2) if cfg.get("size_bytes") else fallback_mb
            bits = [f"{size_mb:.2f} MB"]
            if cfg.get("dm10k_solved") is not None:
                bits.append(f"{cfg['dm10k_solved'] * 100:.1f}% DM10k")
            if cfg.get("pawn_proto_elo") is not None:
                bits.append(f"{cfg['pawn_proto_elo']} Elo")
            item_id = f"hf:{variant}"
            entries.append(
                {
                    "id": item_id,
                    "source": "hf",
                    "hf_repo": self.hf_repo,
                    "variant": variant,
                    "name": name,
                    "label": f"{name} (HF · {' · '.join(bits)})",
                    "params": cfg.get("params"),
                    "size_mb": size_mb,
                    "dm10k": cfg.get("dm10k_solved"),
                    "elo": cfg.get("pawn_proto_elo"),
                }
            )
            if default_id is None and variant == "898k":
                default_id = item_id

        if default_id is None and entries:
            default_id = entries[0]["id"]

        # Public view (without internal filesystem paths)
        public_models = [
            {
                "id": e["id"],
                "source": e["source"],
                "name": e["name"],
                "label": e["label"],
                "params": e["params"],
                "size_mb": e["size_mb"],
                "dm10k": e["dm10k"],
                "elo": e["elo"],
            }
            for e in entries
        ]
        return {
            "default_id": default_id,
            "device": str(self.device),
            "hf_repo": self.hf_repo,
            "models": public_models,
            "_internal": {e["id"]: e for e in entries},
        }

    def _get_model(self, model_id: str | None) -> tuple[torch.nn.Module, dict]:
        catalog = self.list_models()
        internal = catalog["_internal"]
        chosen_id = model_id if (model_id and model_id in internal) else catalog["default_id"]
        if not chosen_id or chosen_id not in internal:
            raise FileNotFoundError("No ChessFormer model available.")
        entry = internal[chosen_id]

        with self._lock:
            if chosen_id in self._models:
                self._models.move_to_end(chosen_id)
                return self._models[chosen_id], entry

            if entry["source"] == "hf":
                model, _ = load_checkpoint_from_hf(
                    repo_id=entry["hf_repo"],
                    variant=entry["variant"],
                    map_location=self.device,
                    local_weights_dir=self.weights_dir,
                )
            else:
                model, _ = load_checkpoint(
                    entry["path"],
                    map_location=self.device,
                    config_path=entry.get("config_path"),
                )
            model.eval()
            self._models[chosen_id] = model
            while len(self._models) > self._max_cached:
                self._models.popitem(last=False)
            return model, entry

    def predict_move(
        self,
        moves: list[str],
        model_id: str | None = None,
        temperature: float = 0.0,
        avoid_repetition: bool = True,
        start_fen: str | None = None,
        play_move: bool = True,
    ) -> dict:
        board = _replay_board(moves, start_fen)
        if board.is_game_over(claim_draw=True):
            return {**board_state(moves, start_fen), "engine": None}

        model, entry = self._get_model(model_id)

        t0 = time.perf_counter()
        tok = torch.from_numpy(encode_board(board)).unsqueeze(0).to(device=self.device, dtype=torch.long)
        with torch.inference_mode():
            pol_logits, val_logit = model.forward_both(tok)
        ms = (time.perf_counter() - t0) * 1000.0

        slots, slot_moves = legal_slots(board)
        legal_logits = pol_logits[0, slots].float().cpu()
        probs = torch.softmax(legal_logits, dim=0).numpy()

        stm_win = float(torch.sigmoid(val_logit.float().cpu()).item())
        white_win = stm_win if board.turn == chess.WHITE else (1.0 - stm_win)
        p_clamped = max(1e-4, min(1.0 - 1e-4, white_win))
        cp = int(round(max(-1500.0, min(1500.0, math.log(p_clamped / (1.0 - p_clamped)) / CP_SCALE))))

        order = np.argsort(-probs)
        top_moves = []
        for idx in order[:5]:
            mv = slot_moves[slots[int(idx)]]
            top_moves.append(
                {
                    "uci": mv.uci(),
                    "san": board.san(mv),
                    "from": chess.square_name(mv.from_square),
                    "to": chess.square_name(mv.to_square),
                    "prob": round(float(probs[int(idx)]), 4),
                }
            )

        chosen_idx = int(order[0])
        temp = max(0.0, min(2.0, float(temperature)))
        if temp > 1e-4 and len(slots) > 1:
            scaled = torch.softmax(legal_logits / temp, dim=0).numpy().astype(np.float64)
            sorted_idx = np.argsort(-scaled)
            cum = np.cumsum(scaled[sorted_idx])
            keep_n = max(1, int(np.searchsorted(cum, 0.95) + 1))
            cand = sorted_idx[:keep_n]
            cand_p = scaled[cand]
            cand_p = cand_p / cand_p.sum()
            chosen_idx = int(np.random.choice(cand, p=cand_p))

        if avoid_repetition and len(slots) > 1 and stm_win > 0.38:
            def _repeats(idx: int) -> bool:
                mv = slot_moves[slots[idx]]
                board.push(mv)
                rep = board.is_repetition(2) or board.can_claim_threefold_repetition() or board.is_stalemate()
                board.pop()
                return rep

            if _repeats(chosen_idx):
                for alt in order:
                    alt_i = int(alt)
                    if not _repeats(alt_i):
                        chosen_idx = alt_i
                        break

        chosen_mv = slot_moves[slots[chosen_idx]]
        chosen_san = board.san(chosen_mv)
        chosen_prob = float(probs[chosen_idx])

        new_moves = list(moves)
        if play_move:
            new_moves.append(chosen_mv.uci())

        st = board_state(new_moves, start_fen)
        st["engine"] = {
            "move": chosen_mv.uci(),
            "san": chosen_san,
            "from": chess.square_name(chosen_mv.from_square),
            "to": chess.square_name(chosen_mv.to_square),
            "prob": round(chosen_prob, 4),
            "white_win": round(white_win * 100.0, 1),
            "cp": cp,
            "ms": round(ms, 1),
            "device": str(self.device),
            "top_moves": top_moves,
            "model": {
                "id": entry["id"],
                "name": entry["name"],
                "params": entry["params"],
                "size_mb": entry["size_mb"],
            },
        }
        return st


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ChessFormer — Searchless Play</title>
<link rel="stylesheet" href="/vendor/chessground.base.css">
<link rel="stylesheet" href="/vendor/chessground.cburnett.css">
<style>
  :root {
    --bg: #111419; --panel: #191e26; --panel-2: #222833; --line: #2e3645;
    --text: #eef1f5; --muted: #9aa3b2; --faint: #677080;
    --accent: #18a999; --accent-ink: #071917; --accent-soft: rgba(24, 169, 153, .16);
    --sq-light: #e7e2d4; --sq-dark: #6f8f88;
    --last: rgba(242, 201, 76, .42); --sel: rgba(242, 201, 76, .55); --dest: rgba(16, 46, 42, .42);
    --bar-white: #f4f2ec; --bar-black: #0e1014;
    --radius: 12px; --board: min(600px, calc(100vh - 170px), calc(100vw - 440px));
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; min-height: 100vh; background: var(--bg); color: var(--text);
    font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif; }
  button, select, input { font: inherit; color: inherit; }

  header { max-width: 1180px; margin: 0 auto; padding: 16px 24px 8px; display: flex; align-items: center; gap: 12px; }
  .brand { font-size: 18px; font-weight: 700; letter-spacing: -0.3px; display: flex; align-items: center; gap: 8px; }
  .badge { font-size: 11.5px; padding: 3px 9px; border-radius: 999px; background: var(--accent-soft);
    color: var(--accent); font-weight: 600; border: 1px solid rgba(24,169,153,.3); }
  .chips { margin-left: auto; display: flex; gap: 8px; flex-wrap: wrap; }
  .chip { font-size: 12px; padding: 4px 10px; border-radius: 999px; background: var(--panel);
    border: 1px solid var(--line); color: var(--muted); }
  .chip b { color: var(--text); }

  main { max-width: 1180px; margin: 0 auto; padding: 10px 24px 28px; display: flex; gap: 24px; align-items: flex-start; }

  .board-col { display: grid; grid-template-columns: 16px var(--board); grid-template-rows: auto var(--board) auto;
    column-gap: 10px; row-gap: 8px; flex: 0 0 auto; }
  .player { grid-column: 2; display: flex; align-items: center; justify-content: space-between;
    padding: 6px 10px; border-radius: 8px; background: var(--panel); border: 1px solid var(--line); min-height: 36px; }
  .player.active-turn { border-color: var(--accent); box-shadow: 0 0 0 2px var(--accent-soft); }
  .player .name { font-weight: 600; font-size: 13px; }
  .player .mat { color: var(--muted); font-size: 14px; }

  #evalTrack { grid-column: 1; grid-row: 2; border-radius: 7px; overflow: hidden; background: var(--bar-black);
    display: flex; flex-direction: column-reverse; border: 1px solid var(--line); }
  #evalTrack.flipped { flex-direction: column; }
  #evalFill { background: var(--bar-white); height: 50%; transition: height .4s ease; }

  .board-wrap { grid-column: 2; grid-row: 2; position: relative; border-radius: 6px; overflow: hidden;
    box-shadow: 0 18px 46px rgba(0,0,0,.45); }
  #board { width: var(--board); height: var(--board); }
  cg-board { background: repeating-conic-gradient(var(--sq-dark) 0 25%, var(--sq-light) 0 50%) 0 0 / 25% 25%; }
  cg-board square.last-move { background-color: var(--last); }
  cg-board square.selected { background-color: var(--sel); }
  cg-board square.move-dest { background: radial-gradient(var(--dest) 19%, rgba(0,0,0,0) 20%); }
  cg-board square.oc.move-dest { background: radial-gradient(transparent 0%, transparent 79%, var(--dest) 80%); }
  cg-board square.check { background: radial-gradient(ellipse at center, rgba(235,64,52,.95) 0%, rgba(235,64,52,.5) 38%, rgba(235,64,52,0) 75%); }
  .cg-wrap coords { font: 600 10.5px/1 system-ui, sans-serif; opacity: .9; }
  .reviewing cg-board { filter: saturate(.75) brightness(.95); }

  .overlay { position: absolute; inset: 0; display: none; place-items: center; background: rgba(10,12,16,.55);
    backdrop-filter: blur(2px); z-index: 20; }
  .overlay.show { display: grid; }
  .result-card { background: var(--panel); border: 1px solid var(--line); border-radius: var(--radius);
    padding: 20px 24px; text-align: center; min-width: 230px; }
  .result-card .big { font-size: 22px; font-weight: 700; margin-bottom: 4px; }
  .result-card .why { color: var(--muted); margin-bottom: 14px; font-size: 13px; }

  aside { flex: 1 1 340px; min-width: 310px; display: flex; flex-direction: column; gap: 12px; }
  .card { background: var(--panel); border: 1px solid var(--line); border-radius: var(--radius); padding: 14px 15px; }
  .card h2 { font-size: 11px; text-transform: uppercase; letter-spacing: 1px; color: var(--muted); margin: 0 0 10px; font-weight: 700; }
  .row { display: flex; gap: 7px; flex-wrap: wrap; align-items: center; }

  .tabs { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-bottom: 12px; }
  .tab { border: 1px solid var(--line); background: var(--panel-2); border-radius: 8px; padding: 7px 10px;
    cursor: pointer; font-weight: 600; font-size: 12.5px; color: var(--muted); }
  .tab.active { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); }

  select { width: 100%; background: var(--panel-2); border: 1px solid var(--line); border-radius: 8px;
    padding: 7px 9px; font-size: 13px; }
  .field { margin-bottom: 9px; }
  .field label { display: block; font-size: 11.5px; color: var(--muted); margin-bottom: 4px; }

  .btn { border: 1px solid var(--line); background: var(--panel-2); border-radius: 8px; padding: 7px 11px;
    cursor: pointer; font-size: 12.5px; font-weight: 600; transition: border-color .12s; }
  .btn:hover:not(:disabled) { border-color: var(--accent); }
  .btn:disabled { opacity: .45; cursor: default; }
  .btn.primary { background: var(--accent); border-color: var(--accent); color: var(--accent-ink); }
  .btn.active { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); }

  .status { font-weight: 600; font-size: 13px; min-height: 20px; margin-bottom: 8px; }
  .moves { max-height: 200px; overflow-y: auto; display: grid; grid-template-columns: 2.6em 1fr 1fr;
    font-variant-numeric: tabular-nums; border-radius: 8px; background: var(--panel-2); padding: 4px; }
  .moves:empty::before { content: "No moves yet"; grid-column: 1 / -1; color: var(--faint); padding: 10px; text-align: center; }
  .moves .mn { color: var(--faint); padding: 3px 6px; text-align: right; font-size: 12.5px; }
  .moves .mv { padding: 3px 7px; border-radius: 6px; cursor: pointer; font-size: 13px; }
  .moves .mv:hover { background: var(--line); }
  .moves .mv.cur { background: var(--accent); color: var(--accent-ink); font-weight: 700; }

  .eval-top { display: flex; align-items: baseline; gap: 10px; margin-bottom: 8px; }
  .eval-num { font-size: 26px; font-weight: 750; font-variant-numeric: tabular-nums; letter-spacing: -0.5px; }
  .eval-meta { font-size: 12px; color: var(--muted); }
  .pol-row { display: grid; grid-template-columns: 48px 1fr 44px; gap: 8px; align-items: center; margin: 5px 0; font-size: 12.5px; }
  .pol-row.top1 .pol-san { color: var(--accent); font-weight: 700; }
  .pol-san { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 600; }
  .pol-bg { height: 7px; border-radius: 999px; background: var(--panel-2); overflow: hidden; }
  .pol-fg { height: 100%; background: var(--accent); border-radius: 999px; }
  .pol-pct { text-align: right; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--muted); font-size: 12px; }

  .toggle-row { display: flex; gap: 14px; flex-wrap: wrap; align-items: center; font-size: 12.5px; color: var(--muted); margin-top: 8px; }
  .toggle-row label { display: inline-flex; align-items: center; gap: 5px; cursor: pointer; }
  .slider-row { display: flex; align-items: center; gap: 8px; font-size: 12.5px; color: var(--muted); margin-top: 8px; }
  .slider-row input[type=range] { flex: 1; accent-color: var(--accent); }

  #promo { position: fixed; inset: 0; background: rgba(0,0,0,.55); display: none; place-items: center; z-index: 50; }
  #promo.show { display: grid; }
  #promo .pick { background: var(--panel); border: 1px solid var(--line); border-radius: var(--radius); padding: 10px; display: flex; gap: 8px; }
  #promo button { width: 64px; height: 64px; border-radius: 10px; border: 1px solid var(--line); background: var(--panel-2); cursor: pointer; }
  #promo button:hover { border-color: var(--accent); }

  @media (max-width: 900px) {
    :root { --board: calc(100vw - 54px); }
    main { flex-direction: column; align-items: stretch; padding: 8px 14px 24px; }
    aside { min-width: 0; }
  }
</style>
</head>
<body>
<header>
  <div class="brand">ChessFormer <span class="badge">0 Tree Search</span></div>
  <div class="chips">
    <span class="chip">Device: <b id="chipDev">...</b></span>
    <span class="chip">Mode: <b id="chipMode">You vs Model</b></span>
  </div>
</header>

<main>
  <section class="board-col">
    <div class="player" id="topBar"><span class="name" id="topName">ChessFormer</span><span class="mat" id="topMat"></span></div>
    <div id="evalTrack" title="White win probability (HL-Gauss)"><div id="evalFill"></div></div>
    <div class="board-wrap">
      <div id="board"></div>
      <div class="overlay" id="overlay">
        <div class="result-card">
          <div class="big" id="resBig"></div>
          <div class="why" id="resWhy"></div>
          <div class="row" style="justify-content:center;">
            <button class="btn primary" id="btnOvNew">New Game</button>
            <button class="btn" id="btnOvReview">Review</button>
          </div>
        </div>
      </div>
    </div>
    <div class="player" id="botBar"><span class="name" id="botName">You</span><span class="mat" id="botMat"></span></div>
  </section>

  <aside>
    <div class="card">
      <div class="tabs">
        <button class="tab active" id="tabHuman">You vs Model</button>
        <button class="tab" id="tabSelf">Model vs Model</button>
      </div>

      <div id="humanControls">
        <div class="field">
          <label for="modelSelect">Model</label>
          <select id="modelSelect"></select>
        </div>
        <div class="row" style="margin-bottom:8px;">
          <button class="btn active" id="sideWhite">White</button>
          <button class="btn" id="sideBlack">Black</button>
          <button class="btn" id="sideRandom">Random</button>
          <button class="btn primary" id="btnNewHuman" style="margin-left:auto;">New Game</button>
        </div>
      </div>

      <div id="selfControls" style="display:none;">
        <div class="field">
          <label for="spWhiteSelect">White Model</label>
          <select id="spWhiteSelect"></select>
        </div>
        <div class="field">
          <label for="spBlackSelect">Black Model</label>
          <select id="spBlackSelect"></select>
        </div>
        <div class="row" style="margin-bottom:6px;">
          <button class="btn primary" id="btnSpToggle">Start Self-Play</button>
          <button class="btn" id="btnSpStep">Step</button>
          <button class="btn" id="btnNewSelf" style="margin-left:auto;">Reset</button>
        </div>
        <div class="slider-row">
          <span>Delay: <b id="spDelayVal">300</b> ms</span>
          <input type="range" id="spDelay" min="50" max="1500" step="50" value="300">
        </div>
        <div class="toggle-row">
          <label><input type="checkbox" id="chkSpOpenTemp" checked> Opening variety (T=0.45, first 8 plies)</label>
        </div>
      </div>

      <div class="slider-row">
        <span>Temp: <b id="tempVal">0.00</b></span>
        <input type="range" id="tempSlider" min="0" max="1" step="0.05" value="0">
      </div>
      <div class="toggle-row">
        <label><input type="checkbox" id="chkAvoidRep" checked> Avoid repetition</label>
        <label><input type="checkbox" id="chkArrows" checked> Top-3 arrows</label>
      </div>
    </div>

    <div class="card">
      <h2>HL-Gauss Value &amp; Top-5 Policy</h2>
      <div class="eval-top">
        <div class="eval-num" id="evalNum">0.00</div>
        <div class="eval-meta" id="evalMeta">Make a move or click Peek</div>
      </div>
      <div id="topMoves"><div class="eval-meta">Top-5 legal move probabilities appear after each forward pass.</div></div>
    </div>

    <div class="card">
      <div class="status" id="status">Loading models...</div>
      <div class="row" style="margin-bottom:8px;">
        <button class="btn" id="btnUndo">Undo</button>
        <button class="btn" id="btnFlip">Flip</button>
        <button class="btn" id="btnPeek">Peek</button>
        <button class="btn" id="btnForce">Play Move</button>
        <button class="btn" id="btnPgn">Copy PGN</button>
      </div>
      <div class="moves" id="moves"></div>
      <div class="row" style="justify-content:space-between;margin-top:8px;">
        <button class="btn" id="navFirst">|&lt;</button>
        <button class="btn" id="navPrev">&lt;</button>
        <button class="btn" id="navNext">&gt;</button>
        <button class="btn" id="navLast">&gt;|</button>
      </div>
    </div>
  </aside>
</main>

<div id="promo"><div class="pick" id="promoPick"></div></div>

<script type="module">
import { Chessground } from '/vendor/chessground.min.js';

const $ = (id) => document.getElementById(id);
const PIECE_VAL = { p: 1, n: 3, b: 3, r: 5, q: 9 };
const PIECE_GLYPH = { white: { p: '♙', n: '♘', b: '♗', r: '♖', q: '♕' }, black: { p: '♟', n: '♞', b: '♝', r: '♜', q: '♛' } };

let catalog = null;
let view = null;
let cg = null;
let cursor = null;
let thinking = false;
let overlayDismissed = false;
let spRunning = false;
let spTimer = null;

const state = {
  mode: 'human',
  moves: [],
  choice: 'white',
  color: 'white',
  modelId: null,
  whiteModelId: null,
  blackModelId: null,
  temp: 0.0,
  avoidRep: true,
  showArrows: true,
  spDelay: 300,
  spOpenTemp: true,
  engine: null,
};

async function api(url, body) {
  const res = await fetch(url, {
    method: body !== undefined ? 'POST' : 'GET',
    headers: body !== undefined ? { 'Content-Type': 'application/json' } : {},
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

function modelInfo(id) {
  if (!catalog || !catalog.models.length) return null;
  return catalog.models.find((m) => m.id === id) || catalog.models[0];
}

function populateSelect(sel, selectedId) {
  sel.innerHTML = '';
  for (const m of catalog.models) {
    const opt = document.createElement('option');
    opt.value = m.id;
    opt.textContent = m.label;
    sel.appendChild(opt);
  }
  const valid = catalog.models.some((m) => m.id === selectedId);
  sel.value = valid ? selectedId : catalog.default_id;
  return sel.value;
}

function calcMaterial(fen) {
  const start = { P: 8, N: 2, B: 2, R: 2, Q: 1, p: 8, n: 2, b: 2, r: 2, q: 1 };
  const have = { P: 0, N: 0, B: 0, R: 0, Q: 0, p: 0, n: 0, b: 0, r: 0, q: 0 };
  for (const ch of fen.split(' ')[0]) if (ch in have) have[ch]++;
  let ws = 0, bs = 0, wc = '', bc = '';
  for (const k of ['q', 'r', 'b', 'n', 'p']) {
    const K = k.toUpperCase();
    ws += have[K] * PIECE_VAL[k];
    bs += have[k] * PIECE_VAL[k];
    wc += PIECE_GLYPH.black[k].repeat(Math.max(0, start[k] - have[k]));
    bc += PIECE_GLYPH.white[k].repeat(Math.max(0, start[K] - have[K]));
  }
  return {
    white: wc + (ws > bs ? ` +${ws - bs}` : ''),
    black: bc + (bs > ws ? ` +${bs - ws}` : ''),
  };
}

function renderEngine(eng) {
  if (!eng) {
    $('evalNum').textContent = '0.00';
    $('evalMeta').textContent = 'Make a move or click Peek';
    $('evalFill').style.height = '50%';
    $('topMoves').innerHTML = '<div class="eval-meta">Top-5 legal move probabilities appear after each forward pass.</div>';
    return;
  }
  const cp = eng.cp || 0;
  const sign = cp > 0 ? '+' : (cp < 0 ? '-' : '');
  $('evalNum').textContent = `${sign}${Math.abs(cp / 100).toFixed(2)}`;
  $('evalMeta').textContent = `White ${eng.white_win.toFixed(1)}% · ${eng.ms.toFixed(1)} ms (${eng.device}) · ${eng.model.name}`;
  $('evalFill').style.height = `${Math.max(2, Math.min(98, eng.white_win))}%`;
  $('topMoves').innerHTML = (eng.top_moves || []).map((m, i) => `
    <div class="pol-row ${i === 0 ? 'top1' : ''}">
      <span class="pol-san">${m.san}</span>
      <div class="pol-bg"><div class="pol-fg" style="width:${Math.max(2, m.prob * 100)}%"></div></div>
      <span class="pol-pct">${(m.prob * 100).toFixed(1)}%</span>
    </div>`).join('');
}

function renderBoard() {
  if (!cg || !view) return;
  const n = view.sans.length;
  const at = cursor === null ? n : Math.max(0, Math.min(n, cursor));
  const live = at === n;
  const over = view.result;
  const fen = view.fens[at];
  const turn = at % 2 === 0 ? 'white' : 'black';
  const humanTurn = state.mode === 'human' && live && !over && !thinking && view.turn === state.color;
  const last = at > 0 ? [view.ucis[at - 1].slice(0, 2), view.ucis[at - 1].slice(2, 4)] : undefined;

  const shapes = [];
  if (live && state.showArrows && state.engine && state.engine.top_moves) {
    const brushes = ['green', 'blue', 'yellow'];
    state.engine.top_moves.slice(0, 3).forEach((m, i) => {
      if (i === 0 || m.prob >= 0.05) shapes.push({ orig: m.from, dest: m.to, brush: brushes[i] });
    });
  }

  cg.set({
    fen,
    turnColor: turn,
    lastMove: last,
    check: live && view.check ? view.turn : false,
    movable: {
      color: humanTurn ? state.color : undefined,
      dests: humanTurn ? new Map(Object.entries(view.dests || {})) : new Map(),
    },
    drawable: { autoShapes: shapes },
  });
  $('board').classList.toggle('reviewing', !live);

  const orient = cg.state.orientation;
  const topCol = orient === 'white' ? 'black' : 'white';
  const botCol = orient;
  const nameFor = (col) => {
    if (state.mode === 'selfplay') {
      const m = modelInfo(col === 'white' ? state.whiteModelId : state.blackModelId);
      return `${m ? m.name : 'ChessFormer'} (${col})`;
    }
    const m = modelInfo(state.modelId);
    return col === state.color ? `You (${col})` : `${m ? m.name : 'ChessFormer'} (${col})`;
  };
  const mat = calcMaterial(fen);
  $('topName').textContent = nameFor(topCol);
  $('botName').textContent = nameFor(botCol);
  $('topMat').textContent = mat[topCol];
  $('botMat').textContent = mat[botCol];
  $('topBar').classList.toggle('active-turn', live && !over && turn === topCol);
  $('botBar').classList.toggle('active-turn', live && !over && turn === botCol);
  $('evalTrack').classList.toggle('flipped', botCol === 'black');

  const movesEl = $('moves');
  movesEl.innerHTML = '';
  view.sans.forEach((san, i) => {
    if (i % 2 === 0) {
      const num = document.createElement('span');
      num.className = 'mn';
      num.textContent = `${i / 2 + 1}.`;
      movesEl.appendChild(num);
    }
    const sp = document.createElement('span');
    sp.className = 'mv' + (i + 1 === at ? ' cur' : '');
    sp.textContent = san;
    sp.onclick = () => { cursor = i + 1 === n ? null : i + 1; renderBoard(); };
    movesEl.appendChild(sp);
  });
  if (live) movesEl.scrollTop = movesEl.scrollHeight;

  if (over) $('status').textContent = `${over.text} (${over.score})`;
  else if (!live) $('status').textContent = `Reviewing ply ${at} / ${n}`;
  else if (thinking) $('status').textContent = 'Running forward pass...';
  else if (state.mode === 'selfplay') {
    const sm = modelInfo(view.turn === 'white' ? state.whiteModelId : state.blackModelId);
    $('status').textContent = `${spRunning ? 'Self-Play live' : 'Self-Play paused'} · ${sm ? sm.name : 'Model'} (${view.turn})`;
  } else {
    $('status').textContent = view.turn === state.color ? 'Your move' : 'Model to move...';
  }

  const ov = $('overlay');
  if (over && live && !overlayDismissed) {
    if (state.mode === 'selfplay') {
      const wm = modelInfo(state.whiteModelId)?.name || 'White';
      const bm = modelInfo(state.blackModelId)?.name || 'Black';
      $('resBig').textContent = over.score === '1/2-1/2' ? 'Draw' : (over.score === '1-0' ? `${wm} wins` : `${bm} wins`);
    } else {
      const won = (over.score === '1-0' && state.color === 'white') || (over.score === '0-1' && state.color === 'black');
      $('resBig').textContent = over.score === '1/2-1/2' ? 'Draw' : (won ? 'You win' : 'ChessFormer wins');
    }
    $('resWhy').textContent = `${over.text} (${over.score})`;
    ov.classList.add('show');
  } else {
    ov.classList.remove('show');
  }

  $('btnUndo').disabled = thinking || spRunning || state.moves.length === 0;
  $('btnPeek').disabled = thinking || !!over;
  $('btnForce').disabled = thinking || !!over;
  $('btnSpToggle').textContent = spRunning ? 'Pause' : (state.moves.length > 0 && !over ? 'Resume' : 'Start Self-Play');
  $('btnSpToggle').disabled = !!over;
  $('btnSpStep').disabled = thinking || spRunning || !!over;
}

function askPromotion(color) {
  return new Promise((resolve) => {
    const pick = $('promoPick');
    pick.innerHTML = '';
    for (const [role, ch] of [['queen', 'q'], ['rook', 'r'], ['bishop', 'b'], ['knight', 'n']]) {
      const btn = document.createElement('button');
      btn.className = 'cg-wrap';
      const pc = document.createElement('piece');
      pc.className = `${role} ${color}`;
      pc.style.cssText = 'position:static;display:block;width:100%;height:100%';
      btn.appendChild(pc);
      btn.onclick = () => { $('promo').classList.remove('show'); resolve(ch); };
      pick.appendChild(btn);
    }
    $('promo').classList.add('show');
  });
}

async function syncState() {
  view = await api('/api/state', { moves: state.moves });
  renderBoard();
}

async function requestMove(playMove = true) {
  if (thinking) return false;
  thinking = true;
  if (playMove) cursor = null;
  renderBoard();
  try {
    const mid = state.mode === 'selfplay'
      ? ((view?.turn || 'white') === 'white' ? state.whiteModelId : state.blackModelId)
      : state.modelId;
    const effTemp = (state.mode === 'selfplay' && state.spOpenTemp && state.moves.length < 8)
      ? Math.max(state.temp, 0.45)
      : state.temp;
    const res = await api('/api/move', {
      moves: state.moves,
      model_id: mid,
      temperature: effTemp,
      avoid_repetition: state.avoidRep,
      play_move: playMove,
    });
    view = res;
    if (playMove) state.moves = res.ucis;
    if (res.engine) {
      state.engine = res.engine;
      renderEngine(res.engine);
    }
    return true;
  } catch (err) {
    $('status').textContent = `Error: ${err.message}`;
    stopSelfPlay();
    return false;
  } finally {
    thinking = false;
    renderBoard();
  }
}

function stopSelfPlay() {
  spRunning = false;
  if (spTimer) { clearTimeout(spTimer); spTimer = null; }
  renderBoard();
}

async function selfPlayTick() {
  if (!spRunning || state.mode !== 'selfplay') return;
  if (view && view.result) { stopSelfPlay(); return; }
  const ok = await requestMove(true);
  if (!ok || !spRunning || (view && view.result)) { stopSelfPlay(); return; }
  spTimer = setTimeout(selfPlayTick, state.spDelay);
}

async function onUserMove(orig, dest) {
  if (thinking || state.mode !== 'human') return;
  const piece = cg.state.pieces.get(dest);
  let promo = '';
  if (piece && piece.role === 'pawn' && (dest[1] === '8' || dest[1] === '1')) {
    promo = await askPromotion(state.color);
  }
  const uci = orig + dest + promo;
  try {
    state.moves.push(uci);
    cursor = null;
    overlayDismissed = false;
    await syncState();
    if (!view.result) await requestMove(true);
  } catch (err) {
    state.moves.pop();
    $('status').textContent = `Illegal move: ${err.message}`;
    await syncState();
  }
}

async function newGame() {
  stopSelfPlay();
  state.moves = [];
  state.engine = null;
  cursor = null;
  overlayDismissed = false;
  if (state.mode === 'human') {
    state.color = state.choice === 'random' ? (Math.random() < 0.5 ? 'white' : 'black') : state.choice;
    cg.set({ orientation: state.color });
  }
  renderEngine(null);
  await syncState();
  if (state.mode === 'human' && state.color === 'black') {
    await requestMove(true);
  }
}

function setMode(mode) {
  stopSelfPlay();
  state.mode = mode;
  $('tabHuman').classList.toggle('active', mode === 'human');
  $('tabSelf').classList.toggle('active', mode === 'selfplay');
  $('humanControls').style.display = mode === 'human' ? '' : 'none';
  $('selfControls').style.display = mode === 'selfplay' ? '' : 'none';
  $('chipMode').textContent = mode === 'human' ? 'You vs Model' : 'Model vs Model';
  renderBoard();
}

function setSideChoice(choice) {
  state.choice = choice;
  $('sideWhite').classList.toggle('active', choice === 'white');
  $('sideBlack').classList.toggle('active', choice === 'black');
  $('sideRandom').classList.toggle('active', choice === 'random');
}

async function init() {
  catalog = await api('/api/models');
  $('chipDev').textContent = catalog.device;
  state.modelId = populateSelect($('modelSelect'), catalog.default_id);
  state.whiteModelId = populateSelect($('spWhiteSelect'), catalog.default_id);
  state.blackModelId = populateSelect($('spBlackSelect'), catalog.default_id);

  cg = Chessground($('board'), {
    orientation: 'white',
    coordinates: true,
    movable: { free: false, events: { after: onUserMove } },
    drawable: { enabled: true },
  });

  $('tabHuman').onclick = () => setMode('human');
  $('tabSelf').onclick = () => setMode('selfplay');
  $('modelSelect').onchange = (e) => { state.modelId = e.target.value; renderBoard(); };
  $('spWhiteSelect').onchange = (e) => { state.whiteModelId = e.target.value; renderBoard(); };
  $('spBlackSelect').onchange = (e) => { state.blackModelId = e.target.value; renderBoard(); };
  $('sideWhite').onclick = () => { setSideChoice('white'); newGame(); };
  $('sideBlack').onclick = () => { setSideChoice('black'); newGame(); };
  $('sideRandom').onclick = () => { setSideChoice('random'); newGame(); };
  $('btnNewHuman').onclick = newGame;
  $('btnNewSelf').onclick = newGame;
  $('btnOvNew').onclick = newGame;
  $('btnOvReview').onclick = () => { overlayDismissed = true; renderBoard(); };

  $('btnSpToggle').onclick = () => {
    if (spRunning) stopSelfPlay();
    else { spRunning = true; overlayDismissed = false; renderBoard(); selfPlayTick(); }
  };
  $('btnSpStep').onclick = () => requestMove(true);
  $('spDelay').oninput = (e) => { state.spDelay = Number(e.target.value); $('spDelayVal').textContent = state.spDelay; };
  $('chkSpOpenTemp').onchange = (e) => { state.spOpenTemp = e.target.checked; };
  $('tempSlider').oninput = (e) => { state.temp = Number(e.target.value); $('tempVal').textContent = state.temp.toFixed(2); };
  $('chkAvoidRep').onchange = (e) => { state.avoidRep = e.target.checked; };
  $('chkArrows').onchange = (e) => { state.showArrows = e.target.checked; renderBoard(); };

  $('btnUndo').onclick = async () => {
    if (thinking || spRunning || !state.moves.length) return;
    const popCount = state.mode === 'human' && view.turn === state.color && state.moves.length >= 2 ? 2 : 1;
    state.moves.splice(-popCount, popCount);
    cursor = null;
    overlayDismissed = false;
    await syncState();
  };
  $('btnFlip').onclick = () => { cg.toggleOrientation(); renderBoard(); };
  $('btnPeek').onclick = () => requestMove(false);
  $('btnForce').onclick = () => requestMove(true);
  $('btnPgn').onclick = async () => {
    if (!view) return;
    const pgn = view.sans.map((s, i) => (i % 2 === 0 ? `${i / 2 + 1}. ${s}` : s)).join(' ');
    try { await navigator.clipboard.writeText(pgn); $('status').textContent = 'PGN copied to clipboard'; }
    catch { $('status').textContent = pgn || 'No moves'; }
  };

  $('navFirst').onclick = () => { cursor = 0; renderBoard(); };
  $('navPrev').onclick = () => { const n = view?.sans.length || 0; cursor = Math.max(0, (cursor === null ? n : cursor) - 1); renderBoard(); };
  $('navNext').onclick = () => { const n = view?.sans.length || 0; const next = (cursor === null ? n : cursor) + 1; cursor = next >= n ? null : next; renderBoard(); };
  $('navLast').onclick = () => { cursor = null; renderBoard(); };

  document.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft') $('navPrev').click();
    else if (e.key === 'ArrowRight') $('navNext').click();
    else if (e.key === 'Home') $('navFirst').click();
    else if (e.key === 'End') $('navLast').click();
  });

  await syncState();
}

init();
</script>
</body>
</html>
"""


def make_handler(registry: ModelRegistry) -> type[BaseHTTPRequestHandler]:
    class PlayHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            self._send_bytes(json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8", status)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8")) if raw else {}

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send_bytes(HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                return

            if path == "/api/models":
                cat = registry.list_models()
                self._send_json(
                    {
                        "default_id": cat["default_id"],
                        "device": cat["device"],
                        "hf_repo": cat["hf_repo"],
                        "models": cat["models"],
                    }
                )
                return

            if path.startswith("/vendor/"):
                rel = path[len("/vendor/") :]
                target = (VENDOR_DIR / rel).resolve()
                if not str(target).startswith(str(VENDOR_DIR.resolve())) or not target.is_file():
                    self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                    return
                ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                if target.suffix == ".js":
                    ctype = "application/javascript; charset=utf-8"
                elif target.suffix == ".css":
                    ctype = "text/css; charset=utf-8"
                self._send_bytes(target.read_bytes(), ctype)
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                moves = list(body.get("moves") or [])
                start_fen = body.get("start_fen")

                if path == "/api/state":
                    self._send_json(board_state(moves, start_fen))
                    return

                if path == "/api/move":
                    res = registry.predict_move(
                        moves=moves,
                        model_id=body.get("model_id"),
                        temperature=float(body.get("temperature", 0.0)),
                        avoid_repetition=bool(body.get("avoid_repetition", True)),
                        start_fen=start_fen,
                        play_move=bool(body.get("play_move", True)),
                    )
                    self._send_json(res)
                    return

                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            except (ValueError, KeyError, FileNotFoundError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return PlayHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    device: str = "cpu",
    weights_dir: Path | None = None,
    hf_repo: str = DEFAULT_HF_REPO,
    explicit_model: Path | None = None,
    explicit_config: Path | None = None,
) -> tuple[ThreadingHTTPServer, ModelRegistry]:
    registry = ModelRegistry(
        device=device,
        weights_dir=weights_dir,
        hf_repo=hf_repo,
        explicit_model=explicit_model,
        explicit_config=explicit_config,
    )
    server = ThreadingHTTPServer((host, port), make_handler(registry))
    return server, registry


def main() -> None:
    parser = argparse.ArgumentParser(description="Play ChessFormer in your browser (searchless).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--model", default=None, help="optional local .safetensors or .pt checkpoint")
    parser.add_argument("--config", default=None, help="optional config JSON accompanying --model")
    parser.add_argument("--weights-dir", default=str(ROOT / "weights"))
    parser.add_argument("--hf", default=DEFAULT_HF_REPO, help=f"Hugging Face repo ID (default: {DEFAULT_HF_REPO})")
    args = parser.parse_args()

    explicit_model = Path(args.model).expanduser() if args.model else None
    explicit_config = Path(args.config).expanduser() if args.config else None
    server, registry = create_server(
        host=args.host,
        port=args.port,
        device=args.device,
        weights_dir=Path(args.weights_dir).expanduser(),
        hf_repo=args.hf,
        explicit_model=explicit_model,
        explicit_config=explicit_config,
    )
    cat = registry.list_models()
    print(f"ChessFormer Play Server running at http://{args.host}:{args.port}/ (device={args.device})", flush=True)
    print(f"Default model: {cat['default_id']} | Available: {len(cat['models'])}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
