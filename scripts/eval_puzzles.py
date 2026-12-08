"""Fast batched puzzle evaluation for DeepMind's 10,000-puzzle CSV and Lichess JSON benchmarks.

Follows DeepMind's / d3xvn/pawn's exact protocol:
- Moves[0] is the opponent's setup move.
- The model plays every odd ply (1, 3, 5, ...) via greedy argmax over legal moves (0 search).
- Must match the exact solution sequence, except any checkmating move also counts as solved.

Examples:
  python scripts/eval_puzzles.py --hf mehulrao2/chessformer --variant 898k --puzzles deepmind_puzzles_10k.csv
  python scripts/eval_puzzles.py weights/chessformer_898k_bf16.safetensors --puzzles deepmind_puzzles_10k.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import chess
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chessformer.encoding import encode_board, legal_slots
from chessformer.model import DEFAULT_HF_REPO, DEFAULT_VARIANT, load_from_hf, load_model


def resolve_input_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute() or p.exists():
        return p
    return ROOT / p


def load_puzzles(path: Path, limit: int | None = None) -> list[dict]:
    if path.suffix == ".csv":
        with path.open() as f:
            rows = list(csv.DictReader(f))
    else:
        rows = json.loads(path.read_text())
    return rows[:limit] if limit else rows


@torch.inference_mode()
def evaluate_puzzles(
    model: torch.nn.Module,
    rows: list[dict],
    device: torch.device,
    batch_size: int = 512,
    precision: str = "bf16",
) -> dict:
    boards = [chess.Board(r["FEN"]) for r in rows]
    moves = [r["Moves"].split() for r in rows]
    solved: list[bool | None] = [None] * len(rows)
    first_correct: list[bool] = [False] * len(rows)
    ply = 0

    while True:
        active = [i for i in range(len(rows)) if solved[i] is None]
        if not active:
            break
        need = []
        for i in active:
            if ply >= len(moves[i]):
                solved[i] = True
            elif ply % 2 == 0:
                boards[i].push_uci(moves[i][ply])
            else:
                need.append(i)
        if not need:
            ply += 1
            continue

        tokens_list = [encode_board(boards[i]) for i in need]
        tokens = torch.from_numpy(np.stack(tokens_list, axis=0)).to(device=device, dtype=torch.long)

        all_logits = []
        amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        use_amp = precision in ("bf16", "fp16") and device.type == "cuda"
        for start in range(0, len(need), batch_size):
            tok = tokens[start : start + batch_size]
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(tok)
            all_logits.append(logits.float().cpu().numpy())
        logits_np = np.concatenate(all_logits, axis=0)

        for idx_pos, i in enumerate(need):
            b = boards[i]
            slots, slot_moves = legal_slots(b)
            best_slot = slots[int(np.argmax(logits_np[idx_pos, slots]))]
            mv = slot_moves[best_slot]
            expected = moves[i][ply]
            if mv.uci() == expected:
                b.push(mv)
                if ply == 1:
                    first_correct[i] = True
            else:
                b.push(mv)
                is_mate = b.is_checkmate()
                if ply == 1:
                    first_correct[i] = is_mate
                solved[i] = is_mate
        ply += 1

    solved_arr = np.array(solved, dtype=bool)
    first_arr = np.array(first_correct, dtype=bool)
    ratings = np.array([int(r.get("Rating", 1500)) for r in rows])

    # DeepMind / Pawn 400-point rating bands
    dm_bands = {}
    for lo in range(400, 3200, 400):
        m = (ratings >= lo) & (ratings < lo + 400)
        if m.any():
            dm_bands[f"{lo}-{lo + 399}"] = {
                "solved": round(float(solved_arr[m].mean()), 4),
                "n": int(m.sum()),
            }

    return {
        "n": len(rows),
        "solved": round(float(solved_arr.mean()), 4),
        "first_correct": round(float(first_arr.mean()), 4),
        "bands": dm_bands,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ChessFormer on chess puzzles (0 search).")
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
        help="model variant on Hugging Face ('898k', '898k-grpo', or '8.93m'; default: 898k)",
    )
    parser.add_argument("--config", default=None, help="optional explicit config JSON for a .safetensors file")
    parser.add_argument("--puzzles", default="data/puzzles/deepmind_puzzles_10k.csv")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    t0 = time.time()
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
    puzzles_path = resolve_input_path(args.puzzles)
    rows = load_puzzles(puzzles_path, args.limit)
    res = evaluate_puzzles(model, rows, device, args.batch, args.precision)
    res["checkpoint"] = source_label
    res["puzzles"] = str(args.puzzles)
    res["params"] = n_params
    res["seconds"] = round(time.time() - t0, 2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
