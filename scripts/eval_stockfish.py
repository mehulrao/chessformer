"""Fast batched searchless Elo evaluation against Stockfish.

Supports two protocols:
1. Standard ladder (default): 20 balanced openings played from both sides, Stockfish
   UCI_LimitStrength at 100k nodes (or calibrated `sfN[k|m]` anchors), greedy argmax, 300-ply cap.
2. Exact d3xvn/pawn protocol (`--pawn-protocol`): Stockfish UCI_LimitStrength 1600/1900/2200
   at 50 ms/move, 1 thread, 16 MB hash, 200 games/level from startpos, model samples first 8 plies
   at temp=0.5, repetition avoidance when value > 0.6, 400-ply cap.

Examples:
  python scripts/eval_stockfish.py --hf mehulrao2/chessformer --variant 898k --pawn-protocol --games 200
  python scripts/eval_stockfish.py weights/chessformer_898k_bf16.safetensors --ladder 1900,2200,2500 --games 50
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chessformer.encoding import encode_board, legal_slots
from chessformer.model import DEFAULT_HF_REPO, DEFAULT_VARIANT, load_from_hf, load_model

# 20 balanced classical openings played from both colors in the standard protocol.
DEFAULT_OPENINGS = [
    "e2e4 e7e5",
    "e2e4 c7c5",
    "e2e4 e7e6",
    "e2e4 c7c6",
    "d2d4 d7d5",
    "d2d4 g8f6",
    "c2c4 e7e5",
    "g1f3 d7d5",
    "e2e4 d7d6",
    "d2d4 f7f5",
    "e2e4 g7g6",
    "c2c4 c7c5",
    "d2d4 d7d5 c2c4 e7e6",
    "e2e4 e7e5 g1f3 b8c6",
    "e2e4 c7c5 g1f3 d7d6",
    "d2d4 g8f6 c2c4 g7g6",
    "e2e4 e7e5 f1c4 g8f6",
    "d2d4 d7d5 c2c4 c7c6",
    "e2e4 c7c6 d2d4 d7d5",
    "e2e4 e7e6 d2d4 d7d5",
]


def elo_mle(results: list[tuple[float, float]]) -> tuple[float, float]:
    """Maximum-likelihood Elo rating from `(opponent_rating, score)` pairs, with standard error."""

    def expected(rating: float, opponent: float) -> float:
        return 1.0 / (1.0 + 10.0 ** ((opponent - rating) / 400.0))

    low, high = -1000.0, 4000.0
    for _ in range(100):  # log-likelihood is strictly concave in rating
        mid = 0.5 * (low + high)
        grad = sum(score - expected(mid, opp) for opp, score in results)
        if grad > 0.0:
            low = mid
        else:
            high = mid
    rating = 0.5 * (low + high)
    info = (
        sum(expected(rating, o) * (1.0 - expected(rating, o)) for o, _ in results)
        * (math.log(10.0) / 400.0) ** 2
    )
    se = 1.0 / math.sqrt(info) if info > 0.0 else float("inf")
    return rating, se


def anchor_nodes(anchor: str) -> int:
    match = re.fullmatch(r"sf(\d+)([km]?)", anchor)
    if not match:
        raise ValueError(f"Unknown opponent {anchor!r}: expected an integer UCI_Elo or sfN[k|m]")
    return int(match.group(1)) * {"": 1, "k": 1_000, "m": 1_000_000}[match.group(2)]


def parse_opponent(text: str) -> int | str:
    text = text.strip()
    if text.isdigit():
        return int(text)
    anchor_nodes(text)
    return text


def opponent_nodes(opponent: int | str, rung_nodes: int) -> int:
    return anchor_nodes(opponent) if isinstance(opponent, str) else rung_nodes


def switch_opponent(engine: chess.engine.SimpleEngine, current: int | str, opponent: int | str) -> None:
    if isinstance(opponent, int):
        if isinstance(current, int):
            engine.configure({"UCI_Elo": opponent})
        else:
            engine.configure({"UCI_LimitStrength": True, "UCI_Elo": opponent})
    elif isinstance(current, int):
        engine.configure({"UCI_LimitStrength": False})


def resolve_opponent_rating(opponent: int | str, anchors_table: dict[str, dict]) -> float:
    if isinstance(opponent, int):
        return float(opponent)
    if opponent in anchors_table:
        return float(anchors_table[opponent]["rating"])
    raise ValueError(
        f"Opponent anchor {opponent!r} requires a calibrated rating in --anchors JSON."
    )


def resolve_input_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute() or p.exists():
        return p
    return ROOT / p


@dataclass
class GameState:
    index: int
    slot: int
    opponent: int | str
    ours_white: bool
    board: chess.Board
    opening_plies: int


class StockfishPool:
    def __init__(
        self,
        size: int,
        nodes: int | None,
        movetime: float | None,
        sf_path: str = "stockfish",
        hash_mb: int = 16,
    ) -> None:
        self.nodes = nodes
        self.movetime = movetime
        self.sf_path = sf_path
        self.hash_mb = hash_mb
        self.engines = []
        for _ in range(size):
            eng = self._spawn()
            self.engines.append([eng, 1600, threading.Lock()])
        self.executor = ThreadPoolExecutor(size)

    def _spawn(self) -> chess.engine.SimpleEngine:
        eng = chess.engine.SimpleEngine.popen_uci(self.sf_path)
        eng.configure({"Threads": 1, "Hash": self.hash_mb, "UCI_LimitStrength": True, "UCI_Elo": 1600})
        return eng

    def _play(self, slot: int, opponent: int | str, board: chess.Board) -> chess.Move:
        entry = self.engines[slot % len(self.engines)]
        with entry[2]:
            for attempt in range(2):
                try:
                    if entry[1] != opponent:
                        switch_opponent(entry[0], entry[1], opponent)
                        entry[1] = opponent
                    if self.movetime is not None and isinstance(opponent, int):
                        limit = chess.engine.Limit(time=self.movetime)
                    else:
                        limit = chess.engine.Limit(nodes=opponent_nodes(opponent, self.nodes or 100_000))
                    return entry[0].play(board, limit).move
                except (chess.engine.EngineError, OSError):
                    try:
                        entry[0].close()
                    except Exception:
                        pass
                    entry[0] = self._spawn()
                    entry[1] = 1600
                    if attempt == 1:
                        raise

    def submit(self, slot: int, opponent: int | str, board: chess.Board):
        return self.executor.submit(self._play, slot, opponent, board)

    def close(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)
        for eng, _, _ in self.engines:
            try:
                eng.quit()
            except Exception:
                pass


@torch.inference_mode()
def choose_moves(
    model: torch.nn.Module,
    games: list[GameState],
    device: torch.device,
    precision: str,
    avoid_repetition: bool,
    opening_temp: float,
    opening_temp_plies: int,
    rng: np.random.Generator,
) -> list[chess.Move]:
    tokens_np = np.stack([encode_board(g.board) for g in games], axis=0)
    tokens = torch.from_numpy(tokens_np).to(device=device, dtype=torch.long)
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    use_amp = precision in ("bf16", "fp16") and device.type == "cuda"
    with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
        logits, val_logits = model.forward_both(tokens)
    logits_np = logits.float().cpu().numpy()
    if val_logits is not None:
        vals_np = torch.sigmoid(val_logits.float()).cpu().numpy()
    else:
        vals_np = np.full(len(games), 0.5, dtype=np.float32)

    chosen: list[chess.Move] = []
    for idx, g in enumerate(games):
        b = g.board
        slots, slot_moves = legal_slots(b)
        if avoid_repetition and vals_np[idx] > 0.6:
            fresh = []
            for s in slots:
                mv = slot_moves[s]
                b.push(mv)
                if not b.is_repetition(2):
                    fresh.append(s)
                b.pop()
            if fresh:
                slots = fresh
        scores = logits_np[idx, slots]
        if opening_temp > 0.0 and b.ply() < opening_temp_plies:
            shifted = (scores - scores.max()) / opening_temp
            probs = np.exp(shifted)
            probs /= probs.sum()
            pick = int(rng.choice(len(slots), p=probs))
        else:
            pick = int(np.argmax(scores))
        chosen.append(slot_moves[slots[pick]])
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate searchless ChessFormer against Stockfish.")
    parser.add_argument(
        "checkpoint",
        nargs="?",
        default=None,
        help="local .safetensors, .pt, directory, or hf://<repo>/<variant> (omit to use --hf)",
    )
    parser.add_argument(
        "--hf",
        default=None,
        help=f"Hugging Face repo ID (default when checkpoint omitted: {DEFAULT_HF_REPO})",
    )
    parser.add_argument(
        "--variant",
        default=DEFAULT_VARIANT,
        help="model variant on Hugging Face ('898k', '898k-grpo', or '8.93m')",
    )
    parser.add_argument("--config", default=None, help="optional explicit config JSON for a .safetensors file")
    parser.add_argument("--ladder", default="1600,1900,2200,2500")
    parser.add_argument("--games", type=int, default=50, help="games per opponent")
    parser.add_argument("--stockfish", type=int, default=12, help="concurrent Stockfish workers")
    parser.add_argument("--sf-path", default="stockfish", help="path to Stockfish binary")
    parser.add_argument("--sf-nodes", type=int, default=100_000, help="Stockfish nodes for integer rungs")
    parser.add_argument("--sf-movetime", type=float, help="Stockfish movetime in seconds (overrides --sf-nodes)")
    parser.add_argument("--openings", default=None, help="optional JSON list of UCI opening strings")
    parser.add_argument("--anchors", default=None, help="optional JSON calibration table for sfN[k|m] anchors")
    parser.add_argument("--avoid-repetition", action="store_true")
    parser.add_argument(
        "--pawn-protocol",
        action="store_true",
        help="exact d3xvn/pawn protocol: 1600,1900,2200, 50ms, opening temp 0.5 for 8 plies, avoid-rep, 400 plies",
    )
    parser.add_argument("--max-plies", type=int, default=300)
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tag", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="optional JSONL path to append summary record")
    args = parser.parse_args()

    opening_temp = 0.0
    opening_temp_plies = 0
    use_book = True
    if args.pawn_protocol:
        if args.ladder == "1600,1900,2200,2500":
            args.ladder = "1600,1900,2200"
        args.sf_movetime = 0.05
        args.avoid_repetition = True
        args.max_plies = 400
        opening_temp = 0.5
        opening_temp_plies = 8
        use_book = False

    anchors_table: dict[str, dict] = {}
    if args.anchors:
        anchors_table = json.loads(resolve_input_path(args.anchors).read_text()).get("anchors", {})

    opponents = [parse_opponent(s) for s in args.ladder.split(",")]
    ratings = {o: resolve_opponent_rating(o, anchors_table) for o in opponents}
    if use_book:
        book = json.loads(resolve_input_path(args.openings).read_text()) if args.openings else DEFAULT_OPENINGS
    else:
        book = [""]

    device = torch.device(args.device)
    if args.checkpoint is not None:
        ckpt_path = (
            args.checkpoint
            if args.checkpoint.startswith("hf://")
            else resolve_input_path(args.checkpoint)
        )
        cfg_path = resolve_input_path(args.config) if args.config else None
        model = load_model(ckpt_path, map_location=device, config_path=cfg_path).eval()
        source_label = str(args.checkpoint)
    else:
        hf_repo = args.hf or DEFAULT_HF_REPO
        model = load_from_hf(hf_repo, variant=args.variant, map_location=device).eval()
        source_label = f"hf://{hf_repo}/{args.variant}"

    n_params = sum(p.numel() for p in model.parameters())

    tasks = []
    idx = 0
    for opp in opponents:
        for i in range(args.games):
            opening = book[(i // 2) % len(book)] if use_book else ""
            tasks.append((idx, opp, opening, i % 2 == 0))
            idx += 1

    rng = np.random.default_rng(args.seed)
    sf = StockfishPool(args.stockfish, args.sf_nodes, args.sf_movetime, sf_path=args.sf_path)
    started = time.time()

    scores: dict[int | str, list[float]] = {o: [] for o in opponents}
    active: list[GameState] = []
    pending_sf: dict = {}
    free_slots = list(range(args.stockfish))
    task_iter = iter(tasks)
    finished = 0

    def spawn() -> bool:
        while free_slots:
            try:
                t_idx, opp, opening, ours_white = next(task_iter)
            except StopIteration:
                return False
            slot = free_slots.pop(0)
            b = chess.Board()
            for uci in opening.split():
                b.push_uci(uci)
            active.append(GameState(t_idx, slot, opp, ours_white, b, b.ply()))
        return True

    def finish_if_over(g: GameState) -> bool:
        nonlocal finished
        if g.board.is_game_over(claim_draw=True) or g.board.ply() >= args.max_plies:
            res = g.board.result(claim_draw=True)
            white_score = {"1-0": 1.0, "0-1": 0.0}.get(res, 0.5)
            our_score = white_score if g.ours_white else 1.0 - white_score
            scores[g.opponent].append(our_score)
            finished += 1
            free_slots.append(g.slot)
            active.remove(g)
            if finished % 25 == 0 or finished == len(tasks):
                el = time.time() - started
                print(f"[{finished}/{len(tasks)}] {el:.1f}s ({finished / el:.2f} games/s)", flush=True)
            return True
        return False

    try:
        spawn()
        while active or pending_sf:
            our_turn = [
                g
                for g in list(active)
                if not finish_if_over(g)
                and (g.board.turn == chess.WHITE) == g.ours_white
                and g not in pending_sf.values()
            ]
            if our_turn:
                moves = choose_moves(
                    model,
                    our_turn,
                    device,
                    args.precision,
                    args.avoid_repetition,
                    opening_temp,
                    opening_temp_plies,
                    rng,
                )
                for g, mv in zip(our_turn, moves):
                    g.board.push(mv)
                    finish_if_over(g)
                spawn()

            for g in list(active):
                if g not in pending_sf.values() and (g.board.turn == chess.WHITE) != g.ours_white:
                    if not finish_if_over(g):
                        fut = sf.submit(g.slot, g.opponent, g.board.copy(stack=True))
                        pending_sf[fut] = g

            has_our = any(
                (g.board.turn == chess.WHITE) == g.ours_white and g not in pending_sf.values()
                for g in active
            )
            if not has_our and pending_sf:
                done_futs, _ = wait(pending_sf.keys(), return_when=FIRST_COMPLETED)
                for fut in done_futs:
                    g = pending_sf.pop(fut)
                    mv = fut.result()
                    g.board.push(mv)
                    finish_if_over(g)
                spawn()
    finally:
        sf.close()

    record = {
        "tag": args.tag or Path(source_label).name,
        "checkpoint": source_label,
        "params": n_params,
        "protocol": "pawn" if args.pawn_protocol else "standard",
        "avoid_repetition": args.avoid_repetition,
        "minutes": round((time.time() - started) / 60, 2),
    }
    all_pairs = []
    for o in opponents:
        vals = scores[o]
        w, d = vals.count(1.0), vals.count(0.5)
        l = len(vals) - w - d
        record[str(o)] = f"+{w} ={d} -{l} ({sum(vals) / len(vals):.1%})"
        all_pairs.extend((ratings[o], s) for s in vals)
    rating, se = elo_mle(all_pairs)
    record["elo"] = f"{rating:.0f} ± {1.96 * se:.0f}"
    print(json.dumps(record, indent=2))

    if args.out:
        out_path = resolve_input_path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a") as f:
            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
