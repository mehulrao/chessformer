---
license: mit
library_name: pytorch
tags:
  - chess
  - transformer
  - searchless-chess
  - safetensors
  - reinforcement-learning
---

# ChessFormer

**ChessFormer** is a family of recurrent, geometry-aware chess transformers designed to push the parameter-efficiency frontier of searchless (single-forward-pass) chess.

Code, training scripts, evaluation suite, and browser play server: [github.com/mehulrao/chessformer](https://github.com/mehulrao/chessformer)

## Included Checkpoints

| Model | Folder | Params | Weights (`bf16`) | Training (Leak-Free) | DeepMind 10k Puzzles | SF19 Pawn Protocol (600g) | SF19 Std Raw (100k nodes) | vs. SF 2500 (100g, 0 search) | + Rust MCTS v2 (800n) |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **ChessFormer-898K (v0.2 KD)** | `chessformer-898k/` | 898,102 | 1.81 MB | 180M + 90M KD | **80.05%** *(78.9% S1)* | **2203 ± 38** | **2369 ± 65** | **50.5%** (+27 =47 -26) | 3188–3208 ± 57 |
| **ChessFormer-898K-GRPO** | `chessformer-898k-grpo/` | 898,102 | 1.81 MB | + Gentle Regret-GRPO | 79.17% | **2227 ± 39** (+118 vs Pawn) | 2363 ± 65 | — | — |
| **ChessFormer-8.93M** | `chessformer-8.93m/` | 8,929,998 | 17.88 MB | 80M pos | **83.30%** | **2284 ± 41** | **2474 ± 66** | **58.0%** (+32 =52 -16) | **3256 ± 57** |

All training pools had overlapping DeepMind 10k / sample puzzle positions scrubbed via exact 66-byte encoded-board matching before training.

![ChessFormer-898K vs d3xvn/pawn](assets/01_pawn_vs_chessformer.png)

## Quickstart

Install the package from GitHub and load either checkpoint in 3 lines:

```bash
git clone https://github.com/mehulrao/chessformer.git
cd chessformer
pip install -e .
```

```python
import chess
import torch
from chessformer import encode_board, legal_slots, load_from_hf

model = load_from_hf("mehulrao2/chessformer", variant="898k").eval()  # or "898k-grpo", "8.93m"

board = chess.Board()
tokens = torch.from_numpy(encode_board(board)).unsqueeze(0).long()
with torch.inference_mode():
    policy_logits, value_logit = model.forward_both(tokens)

slots, slot_moves = legal_slots(board)
best_move = slot_moves[slots[int(policy_logits[0, slots].argmax())]]
win_prob = torch.sigmoid(value_logit).item()
print(f"Move: {board.san(best_move)}  |  Win prob: {win_prob:.1%}")
```

Or play directly in your browser (CPU, ~7-10 ms/move, supports You vs. Model and Model vs. Model self-play):

```bash
python scripts/play.py
```

## Architecture Summary

![ChessFormer-898K Architecture](assets/03_chessformer_architecture_light.png)

- **64-Token Exact Tile**: Castling rights and en-passant state are broadcast-fused into all 64 square embeddings.
- **RayGeometry (0 learned parameters, 0 bytes on disk)**: A single static matmul `[own_occ, opp_occ] @ BETWEEN[64, 4096]` computes exact dynamic clear orthogonal/diagonal rays, 1-blocker own/opponent X-rays and pins, direct piece attacks, and 6 per-square tactical counts.
- **Looped Recurrent Core + Deep Loop Supervision**: `ChessFormer-898K` iterates 4 blocks × 4 loops (16 effective layers, `d=128`, 8 heads) with per-step FiLM, step embeddings, an `x0` anchor residual gate, and per-step `W_ray[r]`. `ChessFormer-8.93M` iterates 6 blocks × 2 loops (12 effective layers, `d=320`, 16 heads).
- **5×5 Knight+King Depthwise Conv**: Applied inside the SwiGLU MLP on the reshaped 8×8 board to cover all 8 knight jumps and adjacent king/pawn neighborhoods natively.
- **Compact GAB + 2D Relative Position Bias + Qwen3 G1 Gate**: Board-conditioned attention bias over a shared template bank, 15×15 relative offset table, ResFormer value residuals, and post-SDPA sigmoid gating.
- **FP32 Policy & HL-Gauss Value Heads**: Enriched bilinear policy head (`Q·K^T` + from/to urgency + `RayPolicyBias`) paired with a 32-bin (`898K`) / 64-bin (`8.93M`) HL-Gauss categorical value head.

## Evaluation Caveats

- Stockfish `UCI_LimitStrength` Elo ratings are draw-inflated relative to human FIDE/Lichess pools. The `2203 ± 38` (`898K-KD`), `2227 ± 39` (`898K-GRPO`), and `2284 ± 41` (`8.93M`) ratings use the exact 600-game 50 ms `d3xvn/pawn` Stockfish 19 protocol for apples-to-apples comparison, alongside the stricter 100k-node standard ladder (`2369` / `2363` / `2474`) and DeepMind's exact-sequence 10,000-puzzle benchmark (`80.05%` / `79.17%` / `83.30%`).

## License

MIT License — Mehul Rao (2026).
