# ChessFormer

**ChessFormer** is a recurrent, geometry-aware chess transformer family pushing the sub-1M / <=2 MB searchless chess frontier.

- **ChessFormer-898K** (`898,102` params / `1.81 MB` bf16): **80.05%** on DeepMind's 10,000-puzzle benchmark (**78.9%** at equal 180M positions; **80.05%** after Stage-2 distillation from our leak-free 8.93M teacher), **2203 ± 38 Elo** (**2227 ± 39 Elo** with 0-byte Regret-GRPO RL!) under the exact 600-game Stockfish 19 Pawn protocol, **50.5%** (`+27 =47 -26`) outright against Stockfish 2500 with **0 tree search**, and **3208 ± 57 Elo** with 800 nodes of Rust MCTS.
- **ChessFormer-8.93M** (`8,929,998` params / `17.88 MB` bf16, 80M positions): **83.3%** on DeepMind 10k, **2474 ± 66** standard raw Elo, **58.0%** (`+32 =52 -16`) outright against Stockfish 2500 with **0 tree search**, and **3256 ± 57 Elo** with 800 nodes of Rust MCTS.

Pretrained weights are hosted on Hugging Face: **[huggingface.co/mehulrao2/chessformer](https://huggingface.co/mehulrao2/chessformer)**.

![ChessFormer-898K vs d3xvn/pawn](assets/01_pawn_vs_chessformer.png)

---

## Results

All models were trained on leak-free Lichess Stockfish-labeled positions with every overlapping position from DeepMind's 10k puzzle set and validation suites scrubbed via exact 66-byte encoded-board matching (`1,565` overlapping rows removed before training `ChessFormer-898K`).

### DeepMind 10,000-Puzzle Benchmark (Exact Sequence, 0 Search)

| Rating Band | Puzzles | `d3xvn/pawn` (0.94M) | **ChessFormer-898K (S1, 180M)** | **ChessFormer-898K-KD (1.81 MB)** | Delta vs. Pawn | **ChessFormer-8.93M (8.93M)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 400–799 | 850 | 98.1% | 98.9% | **99.2%** | +1.1% | 99.5% |
| 800–1199 | 2,886 | 94.1% | 96.0% | **96.3%** | +2.2% | 97.2% |
| 1200–1599 | 2,485 | 84.5% | 87.8% | **89.3%** | +4.8% | 91.9% |
| 1600–1999 | 1,923 | 64.6% | 71.9% | **74.0%** | **+9.4%** | 79.8% |
| 2000–2399 | 1,372 | 37.0% | 46.0% | **48.2%** | **+11.2%** | 55.6% |
| 2400–2799 (GM) | 479 | 12.7% | 17.1% | **16.7%** | +4.0% | 20.3% |
| **Overall (10,000)** | **10,000** | **74.6%** | **78.9%** | **80.05%** | **+5.45%** | **83.3%** |

### Stockfish 19 Match Evaluation (0 Tree Search)

| Benchmark / Rung | Protocol | `d3xvn/pawn` (0.94M) | **898K (S1 180M)** | **898K-KD (1.81 MB)** | **898K-KD + GRPO** | **ChessFormer-8.93M** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Stockfish 1600 (200g) | Pawn 50 ms | 84.0% | 90.2% | 88.5% | **91.5%** (`+174=18-8`) | 94.8% |
| Stockfish 1900 (200g) | Pawn 50 ms | 69.8% | 74.2% | 79.2% | **80.2%** (`+138=45-17`) | 84.8% |
| Stockfish 2200 (200g) | Pawn 50 ms | 55.2% | 62.3% | 64.8% | **66.2%** (`+100=65-35`) | 70.5% |
| **Pawn 600g MLE Elo** | **Pawn 50 ms** | **~2109** | **2179 ± 37** | **2203 ± 38** (+94) | **2227 ± 39** (+118) | **2284 ± 41** |
| Stockfish 2500 (100g, bonus) | Pawn 50 ms | — | 47.5% | **50.5%** (`+27=47-26`) | — | **58.0%** (`+32=52-16`) |
| **Standard 100k-node Ladder** | **No rep filter** | — | 2293 ± 65 | **2369 ± 65** | 2363 ± 65 | **2474 ± 66** |

> **Honest caveat on limited-strength Stockfish Elo:** Stockfish `UCI_LimitStrength` Elo ratings are draw-inflated relative to human FIDE/Lichess pools (as noted in `d3xvn/pawn`). We report the exact 600-game 50 ms Pawn protocol for strict apples-to-apples comparison, alongside the stricter 100k-node standard ladder without repetition filtering and exact-sequence puzzle solve rates.

### Bonus: Adding Minimal Tree Search (Rust MCTS v2)

Plugging the exact same **1.81 MB** `ChessFormer-898K` weights into our Rust MCTS v2 engine (Zobrist raw-logit eval cache, GHI-safe solver, Leela FPU, LCB selection) against calibrated full-strength Stockfish 19 anchors:

| Configuration | Params | Weights (`bf16`) | Nodes / Move | Calibrated Anchor Elo | Highlights |
| :--- | ---: | ---: | ---: | ---: | :--- |
| ChessFormer-898K (Raw) | 898K | 1.81 MB | 1 (0 search) | 2293 ± 65 | Pure 1-pass |
| ChessFormer-898K + MCTS v2 | 898K | 1.81 MB | 200 | **3053 ± 61** | 86% vs. SF 2800 |
| **ChessFormer-898K + MCTS v2** | **898K** | **1.81 MB** | **800 (~29 ms GPU)** | **3208 ± 57** | **60% (`+15 =30 -5`) vs. SF19 10k; 92% vs. SF 2800** |
| ChessFormer-8.93M + MCTS v2 | 8.93M | 17.88 MB | 800 (~47 ms GPU) | **3256 ± 57** | **97% (`+47 =3 -0`) vs. SF 2800** |

---

## Architecture

![ChessFormer-898K Architecture](assets/03_chessformer_architecture_light.png)

ChessFormer replaces generic sequence-transformer assumptions with compact, hardware-friendly chess structure:

1. **64-Token Exact Tile**: Castling rights and legal en-passant file are broadcast-fused into all 64 square tokens, keeping the attention sequence an exact power-of-two `64` (`[B, 64, D]`).
2. **RayGeometry (0 learned parameters, 0 bytes on disk)**: A single static batched matmul `[own_occ, opp_occ] @ BETWEEN[64, 4096]` computes exact dynamic clear orthogonal and diagonal rays, 1-blocker own/opponent X-rays and pins, direct piece attacks (and transposes), and 6 per-square tactical counts — verified at 0 mismatches against `python-chess`.
3. **Looped Recurrent Core (`4 × 4 = 16` effective layers) + Deep Loop Supervision**: `ChessFormer-898K` (`d=128`, 8 heads) reuses 4 transformer blocks across 4 iterations with per-step FiLM (AdaLN), step embeddings, an `x0` input-anchor residual gate, and per-iteration `W_ray[r]`. During training, intermediate loops are supervised through the shared heads (`weights = [0.036, 0.090, 0.224, 1.0]`), adding zero inference parameters or latency.
4. **5×5 Knight+King Depthwise Conv inside SwiGLU**: Reshapes the gated MLP activation to `8×8` and applies a `5×5` depthwise 2D residual convolution covering all 8 knight jumps and adjacent king/pawn squares natively.
5. **Compact GAB + 2D RelPos + ResFormer Value Residual + Qwen3 G1 Gate**: Combines learned board compression over a shared `16 × 4096` template bank (with dynamic RayBias modulation), per-layer `15×15` 2D relative position bias, Layer-0 value residuals, and NeurIPS 2025 Qwen3 G1 post-SDPA sigmoid attention gating (`+4K` params).
6. **FP32 Policy Head + HL-Gauss Value Head**: Always evaluated in FP32 — bilinear `Q·K^T / sqrt(d)` plus from/to square urgency and `RayPolicyBias` for policy, paired with a 32-bin (`898K`) / 64-bin (`8.93M`) categorical HL-Gauss distributional value head (and a train-only KataGo soft-policy auxiliary head discarded before export).

---

## Controlled 8M-Position Ablation Ladder

Every row below was trained from scratch on the exact same 8,000,000 leak-free Lichess SF positions, strictly `< 950K` parameters (`<= 2.0 MB` bf16), against an exact `d3xvn/pawn` architecture control:

![Controlled Architecture Ablations](assets/02_ablation_ladder.png)

| Configuration (8M Leak-Free Positions) | Params | DM10k Solved | Delta | Val CE | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Control: `d3xvn/pawn` (`8L d=96 H=4 GAB`) | 942K | 64.04% | — | 1.9787 | Baseline |
| + `RayGeometry` + 2D RelPos + HL-Gauss (`8L d=128`) | 949K | 67.98% | +3.94% | 1.9452 | 0 learned params for RayGeometry |
| + Looped Recurrent Core (`4 blocks × 4 = 16L`) | 867K | 69.24% | +5.20% | 1.9184 | 82K smaller, +1.26% jump |
| Alt: `5 blocks × 3 loops = 15L` | 926K | 69.82% | +5.78% | 1.9191 | Deeper core vs. loop count |
| + `5×5` Knight+King Depthwise Conv (in SwiGLU) | 894K | 69.87% | +5.83% | 1.9125 | Native knight-jump neighborhood |
| **+ Deep Loop Sup + Qwen3 G1 Gate + Soft-Policy Aux** | **898K** | **70.20%** | **+6.16%** | **1.9071** | **v2.0 Champion (scaled to 180M -> 78.90%)** |
| + DeepSeek `mHC-2` (2 Sinkhorn streams) | 908K | 70.28% | +6.24% | 1.9073 | 2.1× slower training |
| + DeepSeek `mHC-4` (4 Sinkhorn streams) | 925K | **70.47%** | **+6.43%** | **1.9006** | Peak @ 8M; 2.3× slower training |

---

## Pareto Frontier

![Pareto Frontier and MCTS Scaling](assets/04_pareto_frontier.png)

- **Searchless (left):** At `898K` params (`1.81 MB`), `ChessFormer-898K-KD` (`80.05%`; `78.9%` Stage-1 at equal 180M positions) outperforms `d3xvn/pawn` (`942K`, `74.6%`) by `+5.45%` while being `44K` parameters smaller. Scaling the same architecture to `ChessFormer-8.93M` (`8.93M` params, `80M` positions — over 100× fewer positions than DeepMind Searchless 9M's 10B dataset) reaches `83.3%` DM10k and beats Stockfish 2500 outright (`58%`) with zero search.
- **With 800-node MCTS v2 (right):** The same `1.81 MB` `ChessFormer-898K` weights reach `3208 ± 57` anchor Elo (`60%` vs. full-strength Stockfish 19 at 10k nodes, `92%` vs. Stockfish 2800), and `ChessFormer-8.93M` reaches `3256 ± 57` (`97%` vs. Stockfish 2800).

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/mehulrao/chessformer.git
cd chessformer
pip install -e .
```

### 2. Play in Your Browser (5 Seconds, CPU)

Launch the standalone browser server with Lichess `chessground` (supports **You vs. Model**, **Model vs. Model Self-Play**, live HL-Gauss eval bar, Top-5 policy bars, and Top-3 board arrows). If no local weights exist in `weights/`, it automatically downloads `ChessFormer-898K` (`1.81 MB`) from Hugging Face:

```bash
python scripts/play.py
# Open http://127.0.0.1:8000/
```

To point at a local `.safetensors` or `.pt` checkpoint explicitly:

```bash
python scripts/play.py --model /path/to/chessformer_898k_bf16.safetensors
```

### 3. Python Inference API

```python
import chess
import torch
from chessformer import encode_board, legal_slots, load_from_hf

# Automatically downloads 898k (1.81 MB), 898k-grpo (1.81 MB), or 8.93m (17.88 MB) from Hugging Face Hub
model = load_from_hf("mehulrao2/chessformer", variant="898k").eval()

board = chess.Board()
tokens = torch.from_numpy(encode_board(board)).unsqueeze(0).long()
with torch.inference_mode():
    policy_logits, value_logit = model.forward_both(tokens)

slots, slot_moves = legal_slots(board)
best_move = slot_moves[slots[int(policy_logits[0, slots].argmax())]]
win_prob = torch.sigmoid(value_logit).item()
print(f"Best move: {board.san(best_move)} ({best_move.uci()}) | Win prob: {win_prob:.1%}")
```

### 4. Evaluate on Puzzles

```bash
python scripts/eval_puzzles.py \
    --hf mehulrao2/chessformer --variant 898k \
    --puzzles /path/to/deepmind_puzzles_10k.csv
```

### 5. Evaluate Against Stockfish (Exact Pawn Protocol or Standard Ladder)

Requires `stockfish` on your `PATH` (or pass `--sf-path /path/to/stockfish`):

```bash
# Exact d3xvn/pawn 600-game 50ms protocol (SF 1600 / 1900 / 2200)
python scripts/eval_stockfish.py \
    --hf mehulrao2/chessformer --variant 898k \
    --pawn-protocol --games 200 --stockfish 12

# Standard 100k-node ladder
python scripts/eval_stockfish.py \
    --hf mehulrao2/chessformer --variant 8.93m \
    --ladder 1900,2200,2500,2800 --games 50 --stockfish 12
```

### 6. Train from Scratch or Distill

```bash
python scripts/train.py --out runs/chessformer-898k \
    --data /path/to/train_shards --val /path/to/val50k \
    --exclude-tokens /path/to/exclude_tokens.npy \
    --puzzles-csv /path/to/deepmind_puzzles_10k.csv \
    --width 128 --layers 4 --heads 8 --loops 4 --mlp-mult 2.0 \
    --conv-kernel 5 --attn-gate head --mhc-streams 1 \
    --loop-aux-weight 0.35 --loop-aux-decay 0.4 \
    --soft-policy-weight 0.5 --soft-policy-temp 3.0 \
    --batch 512 --grad-accum 2 --positions 180000000 --compile
```

---

## Pretrained Weights

Model weights are hosted on Hugging Face at **[mehulrao2/chessformer](https://huggingface.co/mehulrao2/chessformer)** (architecture configs live in [`weights/`](weights/)):

| Model | HF Subfolder | Params | Size (`bf16`) | Config |
| :--- | :--- | ---: | ---: | :--- |
| ChessFormer-898K (v0.2 KD) | `chessformer-898k/model.safetensors` | 898,102 | 1.81 MB | [`weights/chessformer_898k_config.json`](weights/chessformer_898k_config.json) |
| ChessFormer-898K-GRPO | `chessformer-898k-grpo/model.safetensors` | 898,102 | 1.81 MB | [`weights/chessformer_898k-grpo_config.json`](weights/chessformer_898k-grpo_config.json) |
| ChessFormer-8.93M | `chessformer-8.93m/model.safetensors` | 8,929,998 | 17.88 MB | [`weights/chessformer_8.93m_config.json`](weights/chessformer_8.93m_config.json) |

To publish updated checkpoints to Hugging Face after `hf auth login`:

```bash
python scripts/upload_hf.py --repo mehulrao2/chessformer \
    --ckpt-898k /path/to/chessformer_898k_bf16.safetensors \
    --ckpt-898k-grpo /path/to/chessformer_898k_grpo_bf16.safetensors \
    --ckpt-8.93m /path/to/chessformer_8.93m_bf16.safetensors
```

---

## Roadmap

**Shipped in v0.2:**
- **Stage-2 Online Logit Distillation (`8.93M -> 898K`):** Distilled `ChessFormer-8.93M` into the exact `898K` (`1.81 MB`) architecture on 90M unseen leak-free positions (`80.05%` DM10k, `2203` Pawn-Elo, `50.5%` vs. Stockfish 2500 with zero search).
- **On-Policy Regret-GRPO (`scripts/train_grpo.py`):** Stockfish-verified group-relative RL post-training with closed-form legal-move KL anchoring and zero extra parameters (`2227 ± 39` Pawn-Elo, `+118` over Pawn).
- **ChessFormer-R1 (`chessformer/reasoner.py`):** Causal cross-attention reasoning decoder emitting two 3-ply candidate lines with self-evaluations and explicit `<CONFIRM>` / `<BACKTRACK>` decisions before `<COMMIT>`.

**In Progress (v0.3+):**
- **Full-epoch `ChessFormer-8.93M` (380M leak-free positions)** and next-generation distillation into both `<1M / <=2 MB` and larger (`>=5 MB`, `~25–35M`) searchless tiers.
- **Multi-ply Horizon Regret-GRPO** and **joint WDL + HL-Gauss + Moves-Left value heads** for stronger searchless and MCTS play.
- **Transposition-DAG MCTS + Syzygy endgame tablebase integration** for real-time search rivalling full-strength Stockfish.

---

## License

MIT License — see [`LICENSE`](LICENSE). Third-party `chessground` browser board assets in `web/vendor/` are licensed under GPL-3.0 (see [`web/vendor/LICENSE`](web/vendor/LICENSE)).
