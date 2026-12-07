"""On-Policy Regret-GRPO ("Blunder-Killer" RL) for ChessFormerV2.

Post-trains any pretrained `ChessFormerV2` checkpoint with ZERO extra parameters to eliminate
tactical blunders and exposure bias via:
1. Hybrid Position Sampler: fast batched searchless on-policy self-play mixed with sharp
   positions from training shards, strictly scrubbing every position against `--exclude-tokens`.
2. Group Rollout + Persistent Parallel Stockfish Verifier: samples `G` distinct legal moves
   per board (greedy top-1 + `G-1` without replacement via Gumbel-Top-k), optionally runs
   `--rollout-plies` on-policy greedy lookahead plies, and scores every `(s, move)` in parallel
   to exact calibrated side-to-move win probability in `[0, 1]`.
3. DeepSeek-R1 style GRPO Loss: skips flat groups (`max(r) - min(r) < 0.02`), normalizes group
   advantages `A_i = clip((r_i - mean(r)) / (std(r) + 1e-4), -3, 3)`, optimizes clipped GRPO
   surrogate against `log_pi_old`, adds exact analytic legal-move KL `beta * KL(pi_theta || pi_ref)`
   against the frozen initial policy, and optionally calibrates the HL-Gauss value head against
   `best_r = max(r_i)`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import queue
import random
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import chess
import chess.engine
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chessformer.encoding import (
    MAX_LEGAL,
    TOKENS,
    decode_tokens_to_board,
    encode_board,
    legal_log_probs,
    legal_slots,
)
from chessformer.geometry import HLGaussValueHead
from chessformer.model import load_checkpoint
from scripts.eval_puzzles import evaluate_puzzles, load_puzzles
from scripts.train import (
    load_arrays,
    pooled_shard_paths,
    resolve_path,
    save_bf16_safetensors,
    save_pure_bf16_safetensors,
    shard_paths,
)

CP_SCALE = 0.00368208


# ---------------------------------------------------------------------------
# Leak-free np.void(66) puzzle exclusion
# ---------------------------------------------------------------------------


def load_exclude_index(path: str | Path | None) -> tuple[np.ndarray | None, set[bytes]]:
    """Load exact `np.void(66)` array and byte-key set for zero-leakage puzzle exclusion."""
    if not path:
        return None, set()
    p = resolve_path(str(path))
    ex_arr = np.ascontiguousarray(np.load(p), dtype=np.uint8)
    if ex_arr.ndim != 2 or ex_arr.shape[1] != TOKENS:
        raise ValueError(f"Expected exclude tokens shape [N, 66], got {ex_arr.shape}")
    ex_void = ex_arr.view(np.dtype((np.void, TOKENS))).ravel()
    ex_bytes = {row.tobytes() for row in ex_arr}
    return ex_void, ex_bytes


def keep_non_excluded_mask(tokens: np.ndarray, exclude_void: np.ndarray | None) -> np.ndarray:
    """Exact vectorized `np.void(66)` puzzle exclusion matching `scripts/train.py`."""
    if exclude_void is None or len(tokens) == 0:
        return np.ones(len(tokens), dtype=bool)
    tok_view = np.ascontiguousarray(tokens, dtype=np.uint8).view(np.dtype((np.void, TOKENS))).ravel()
    return ~np.isin(tok_view, exclude_void)


def assert_zero_leakage(boards: Sequence[chess.Board], exclude_void: np.ndarray | None) -> None:
    """Hard assertion guaranteeing zero excluded puzzle positions enter any RL batch."""
    if exclude_void is None or not boards:
        return
    toks = np.stack([encode_board(b) for b in boards], axis=0)
    keep = keep_non_excluded_mask(toks, exclude_void)
    if not keep.all():
        n_bad = int((~keep).sum())
        raise RuntimeError(f"LEAKAGE GUARD TRIGGERED: {n_bad} excluded puzzle board(s) found in RL batch!")


# ---------------------------------------------------------------------------
# Persistent parallel Stockfish verifier
# ---------------------------------------------------------------------------


def score_to_win_prob(score: chess.engine.PovScore, pov_color: chess.Color) -> float:
    """Lichess centipawn -> win-probability curve with exact 1.0 / 0.0 for forced mates."""
    rel = score.pov(pov_color)
    if rel.is_mate():
        m = rel.mate()
        assert m is not None
        if m > 0:
            return 1.0
        if m < 0:
            return 0.0
        return 0.5
    cp = rel.score()
    assert cp is not None
    cp_clamped = max(-10000, min(10000, int(cp)))
    return 1.0 / (1.0 + math.exp(-CP_SCALE * cp_clamped))


def terminal_win_prob(board: chess.Board, pov_color: chess.Color) -> float:
    """Exact outcome win probability in {0.0, 0.5, 1.0} for a terminal position."""
    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return 0.5
    return 1.0 if outcome.winner == pov_color else 0.0


class StockfishPool:
    """Persistent pool of independent Stockfish OS processes via python-chess SimpleEngine."""

    def __init__(
        self,
        num_workers: int = 12,
        sf_path: str = "stockfish",
        hash_mb: int = 16,
        nodes: int = 15000,
    ) -> None:
        self.num_workers = max(1, int(num_workers))
        self.sf_path = sf_path
        self.hash_mb = int(hash_mb)
        self.nodes = int(nodes)
        self._engines: list[chess.engine.SimpleEngine] = []
        self._q: queue.Queue[chess.engine.SimpleEngine] = queue.Queue()
        self._executor = ThreadPoolExecutor(max_workers=self.num_workers)
        self._closed = False
        try:
            for _ in range(self.num_workers):
                eng = chess.engine.SimpleEngine.popen_uci(self.sf_path)
                eng.configure({"Threads": 1, "Hash": self.hash_mb})
                self._engines.append(eng)
                self._q.put(eng)
        except Exception:
            self.close()
            raise

    def _eval_one(self, task: tuple[str, chess.Color, int]) -> float:
        fen, pov_color, nodes = task
        board = chess.Board(fen)
        if board.is_game_over(claim_draw=True):
            return terminal_win_prob(board, pov_color)
        eng = self._q.get()
        try:
            info = eng.analyse(board, chess.engine.Limit(nodes=nodes))
            return score_to_win_prob(info["score"], pov_color)
        except (chess.engine.EngineError, OSError):
            try:
                eng.close()
            except Exception:
                pass
            eng = chess.engine.SimpleEngine.popen_uci(self.sf_path)
            eng.configure({"Threads": 1, "Hash": self.hash_mb})
            self._engines.append(eng)
            return 0.5
        finally:
            self._q.put(eng)

    def evaluate_boards(
        self,
        boards: Sequence[chess.Board],
        pov_colors: Sequence[chess.Color],
        nodes: int | None = None,
    ) -> list[float]:
        n_nodes = self.nodes if nodes is None else int(nodes)
        results: list[float] = [0.5] * len(boards)
        unique_keys: list[tuple[str, chess.Color, int]] = []
        key_to_idx: dict[tuple[str, chess.Color], int] = {}
        item_to_unique: list[int | None] = [None] * len(boards)

        for i, (b, col) in enumerate(zip(boards, pov_colors)):
            if b.is_game_over(claim_draw=True):
                results[i] = terminal_win_prob(b, col)
                continue
            key = (b.fen(), col)
            u_idx = key_to_idx.get(key)
            if u_idx is None:
                u_idx = len(unique_keys)
                key_to_idx[key] = u_idx
                unique_keys.append((key[0], col, n_nodes))
            item_to_unique[i] = u_idx

        if unique_keys:
            unique_vals = list(self._executor.map(self._eval_one, unique_keys))
            for i, u_idx in enumerate(item_to_unique):
                if u_idx is not None:
                    results[i] = unique_vals[u_idx]
        return results

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=True, cancel_futures=False)
        for eng in self._engines:
            try:
                eng.quit()
            except Exception:
                pass
        self._engines.clear()

    def __enter__(self) -> StockfishPool:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Fast batched Self-Play + Sharp Pool position sampler
# ---------------------------------------------------------------------------


@torch.inference_mode()
def batched_policy_logits(
    model: nn.Module,
    boards: Sequence[chess.Board],
    device: torch.device,
    use_bf16: bool,
    batch_size: int = 512,
) -> np.ndarray:
    if not boards:
        return np.zeros((0, 4096), dtype=np.float32)
    toks_np = np.stack([encode_board(b) for b in boards], axis=0)
    toks = torch.from_numpy(toks_np).to(device=device, dtype=torch.long)
    outs = []
    for i in range(0, len(boards), batch_size):
        chunk = toks[i : i + batch_size]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(chunk)
        outs.append(logits.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def sample_selfplay_positions(
    model: nn.Module,
    n_needed: int,
    device: torch.device,
    use_bf16: bool,
    rng: np.random.Generator,
    exclude_bytes: set[bytes],
    open_temp: float = 0.5,
    open_plies: int = 8,
    mid_temp: float = 0.2,
    min_ply: int = 12,
    max_ply: int = 90,
    batch_size: int = 256,
) -> list[chess.Board]:
    if n_needed <= 0:
        return []
    was_training = model.training
    model.eval()
    collected: list[chess.Board] = []
    seen_keys: set[bytes] = set()
    n_games = min(max(16, n_needed * 2), 256)

    attempts = 0
    while len(collected) < n_needed and attempts < 6:
        attempts += 1
        boards = [chess.Board() for _ in range(n_games)]
        target_plies = [
            set(int(x) for x in rng.integers(min_ply, max_ply + 1, size=2)) for _ in range(n_games)
        ]
        active = list(range(n_games))

        for ply in range(max_ply + 1):
            if not active or len(collected) >= n_needed * 2:
                break
            cur_boards = [boards[g] for g in active]
            logits = batched_policy_logits(model, cur_boards, device, use_bf16, batch_size=batch_size)
            next_active: list[int] = []
            temp = open_temp if ply < open_plies else mid_temp

            for idx, g in enumerate(active):
                b = boards[g]
                if b.is_game_over(claim_draw=True):
                    continue
                slots, slot_moves = legal_slots(b)
                if not slots:
                    continue
                if ply in target_plies[g] and len(slots) >= 2:
                    key = encode_board(b).tobytes()
                    if key not in exclude_bytes and key not in seen_keys:
                        seen_keys.add(key)
                        collected.append(b.copy(stack=False))

                if ply >= max_ply:
                    continue
                leg_logits = logits[idx, slots].astype(np.float64)
                if temp <= 1e-6 or len(slots) == 1:
                    chosen_slot = slots[int(np.argmax(leg_logits))]
                else:
                    scaled = (leg_logits - leg_logits.max()) / temp
                    probs = np.exp(np.clip(scaled, -60.0, 0.0))
                    probs /= probs.sum()
                    chosen_slot = slots[int(rng.choice(len(slots), p=probs))]
                b.push(slot_moves[chosen_slot])
                if not b.is_game_over(claim_draw=True):
                    next_active.append(g)
            active = next_active

    if was_training:
        model.train()

    if len(collected) > n_needed:
        idxs = rng.choice(len(collected), size=n_needed, replace=False)
        collected = [collected[int(i)] for i in idxs]
    return collected


class SharpPoolSampler:
    """Samples sharp, non-excluded positions from training shards via mmap reads."""

    def __init__(
        self,
        shard_dirs: list[Path],
        exclude_void: np.ndarray | None,
        exclude_bytes: set[bytes],
        seed: int = 0,
    ) -> None:
        self.shard_dirs = shard_dirs
        self.exclude_void = exclude_void
        self.exclude_bytes = exclude_bytes
        self.rng = np.random.default_rng(seed)
        self.excluded_total = 0
        self._shard_order = self.rng.permutation(len(shard_dirs)).tolist() if shard_dirs else []
        self._shard_ptr = 0

    def _next_shard(self) -> Path:
        if self._shard_ptr >= len(self._shard_order):
            self._shard_order = self.rng.permutation(len(self.shard_dirs)).tolist()
            self._shard_ptr = 0
        p = self.shard_dirs[self._shard_order[self._shard_ptr]]
        self._shard_ptr += 1
        return p

    @torch.inference_mode()
    def sample(
        self,
        model: nn.Module,
        n_needed: int,
        device: torch.device,
        use_bf16: bool,
        sharp_max_prob: float = 0.75,
        batch_size: int = 512,
    ) -> list[chess.Board]:
        if n_needed <= 0 or not self.shard_dirs:
            return []
        was_training = model.training
        model.eval()

        sharp_boards: list[chess.Board] = []
        fallback_boards: list[chess.Board] = []
        seen_keys: set[bytes] = set()

        cand_size = max(64, n_needed * 6)
        for _ in range(4):
            if len(sharp_boards) >= n_needed:
                break
            shard_path = self._next_shard()
            if shard_path.is_dir():
                toks_mm = np.load(shard_path / "tokens.npy", mmap_mode="r")
                legal_mm = np.load(shard_path / "legal.npy", mmap_mode="r")
                target_mm = np.load(shard_path / "target.npy", mmap_mode="r")
            else:
                npz = np.load(shard_path)
                toks_mm = npz["tokens"]
                legal_mm = npz["legal"]
                target_mm = npz["target"]

            n_rows = len(toks_mm)
            draw = min(cand_size, n_rows)
            row_idx = self.rng.choice(n_rows, size=draw, replace=False)
            toks = np.ascontiguousarray(toks_mm[row_idx], dtype=np.uint8)
            legal = np.asarray(legal_mm[row_idx], dtype=np.int64)
            target = np.asarray(target_mm[row_idx], dtype=np.float32)

            keep = keep_non_excluded_mask(toks, self.exclude_void)
            dropped = int((~keep).sum())
            if dropped > 0:
                self.excluded_total += dropped
                toks = toks[keep]
                legal = legal[keep]
                target = target[keep]
            if len(toks) == 0:
                continue

            tok_t = torch.from_numpy(toks).to(device=device, dtype=torch.long)
            leg_t = torch.from_numpy(legal).to(device=device, dtype=torch.long)
            logits_list = []
            for i in range(0, len(toks), batch_size):
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits_list.append(model(tok_t[i : i + batch_size]).float())
            logits = torch.cat(logits_list, dim=0)

            mask = leg_t >= 0
            n_legal = mask.sum(dim=-1)
            gathered = logits.gather(1, leg_t.clamp(min=0)).masked_fill(~mask, float("-inf"))
            probs = torch.softmax(gathered, dim=-1).masked_fill(~mask, 0.0)
            max_prob, greedy_pos = probs.max(dim=-1)

            tgt_t = torch.from_numpy(target).to(device=device)
            greedy_tgt_prob = tgt_t.gather(1, greedy_pos.unsqueeze(1)).squeeze(1)
            tgt_max_prob, tgt_best_pos = tgt_t.max(dim=-1)

            uncertain = max_prob < sharp_max_prob
            potential_regret = (greedy_pos != tgt_best_pos) | (greedy_tgt_prob < 0.5 * tgt_max_prob)
            is_sharp = ((uncertain | potential_regret) & (n_legal >= 2)).cpu().numpy()
            has_choices = (n_legal >= 2).cpu().numpy()

            order = np.concatenate([np.where(is_sharp)[0], np.where(has_choices & ~is_sharp)[0]])
            for j in order:
                if len(sharp_boards) >= n_needed:
                    break
                key = toks[j].tobytes()
                if key in self.exclude_bytes or key in seen_keys:
                    continue
                b = decode_tokens_to_board(toks[j])
                if not b.is_valid() or b.is_game_over(claim_draw=True):
                    continue
                slots, _ = legal_slots(b)
                if len(slots) < 2 or len(slots) > MAX_LEGAL:
                    continue
                seen_keys.add(key)
                if is_sharp[j]:
                    sharp_boards.append(b)
                elif len(fallback_boards) < n_needed:
                    fallback_boards.append(b)

        if was_training:
            model.train()

        if len(sharp_boards) < n_needed:
            need_more = n_needed - len(sharp_boards)
            sharp_boards.extend(fallback_boards[:need_more])
        return sharp_boards[:n_needed]


# ---------------------------------------------------------------------------
# Group sampling, optional rollout, and GRPO loss
# ---------------------------------------------------------------------------


def sample_move_group(
    legal_logits: np.ndarray,
    group_size: int,
    sample_temp: float,
    rng: np.random.Generator,
) -> list[int]:
    n_leg = len(legal_logits)
    if n_leg <= group_size:
        greedy = int(np.argmax(legal_logits))
        return [greedy] + [i for i in range(n_leg) if i != greedy]

    greedy = int(np.argmax(legal_logits))
    temp = max(1e-4, float(sample_temp))
    scaled = (legal_logits.astype(np.float64) - float(legal_logits.max())) / temp
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=n_leg)
    gumbel = -np.log(-np.log(u))
    keys = scaled + gumbel
    keys[greedy] = -np.inf
    rest = np.argsort(-keys)[: group_size - 1].tolist()
    return [greedy] + [int(i) for i in rest]


def advance_rollout_boards(
    model: nn.Module,
    boards: list[chess.Board],
    rollout_plies: int,
    device: torch.device,
    use_bf16: bool,
    batch_size: int = 512,
) -> list[chess.Board]:
    if rollout_plies <= 0 or not boards:
        return boards
    was_training = model.training
    model.eval()
    cur = [b.copy(stack=False) for b in boards]
    for _ in range(rollout_plies):
        active_idx = [i for i, b in enumerate(cur) if not b.is_game_over(claim_draw=True)]
        if not active_idx:
            break
        active_boards = [cur[i] for i in active_idx]
        logits = batched_policy_logits(model, active_boards, device, use_bf16, batch_size=batch_size)
        for pos, bi in enumerate(active_idx):
            b = cur[bi]
            slots, slot_moves = legal_slots(b)
            if not slots:
                continue
            best_slot = slots[int(np.argmax(logits[pos, slots]))]
            b.push(slot_moves[best_slot])
    if was_training:
        model.train()
    return cur


def compute_grpo_minibatch_loss(
    model: nn.Module,
    tokens: torch.Tensor,
    legal: torch.Tensor,
    group_leg_idx: torch.Tensor,
    group_mask: torch.Tensor,
    advantages: torch.Tensor,
    old_group_logp: torch.Tensor,
    ref_legal_logp: torch.Tensor,
    best_r: torch.Tensor,
    clip_eps: float,
    kl_beta: float,
    value_weight: float,
    use_bf16: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    with torch.amp.autocast(device_type=tokens.device.type, dtype=torch.bfloat16, enabled=use_bf16):
        pol_logits, val_raw = model.forward_train(tokens, return_all_loops=False)
    pol_logits = pol_logits.float()

    mask = legal >= 0
    gathered = pol_logits.gather(1, legal.clamp(min=0)).masked_fill(~mask, float("-inf"))
    log_pi = torch.log_softmax(gathered, dim=-1).masked_fill(~mask, 0.0)
    pi = torch.softmax(gathered, dim=-1).masked_fill(~mask, 0.0)

    new_group_logp = log_pi.gather(1, group_leg_idx.clamp(min=0))
    log_ratio = (new_group_logp - old_group_logp).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    g_mask_f = group_mask.float()
    pg_per_pos = -(torch.minimum(surr1, surr2) * g_mask_f).sum(dim=-1) / g_mask_f.sum(dim=-1).clamp(min=1.0)
    pg_loss = pg_per_pos.mean()

    kl_per_pos = (pi * (log_pi - ref_legal_logp)).sum(dim=-1)
    kl_loss = kl_per_pos.mean()

    if value_weight > 0.0:
        val_target = best_r.clamp(1e-5, 1.0 - 1e-5)
        if isinstance(model.value_head, HLGaussValueHead):
            val_loss = model.value_head.loss(val_raw, val_target)
        else:
            val_loss = F.binary_cross_entropy_with_logits(val_raw.float(), val_target)
    else:
        val_loss = torch.zeros((), device=tokens.device, dtype=torch.float32)

    total = pg_loss + kl_beta * kl_loss + value_weight * val_loss
    clip_frac = (((ratio - 1.0).abs() > clip_eps) & group_mask).float().sum() / g_mask_f.sum().clamp(min=1.0)
    stats = {
        "pg_loss": float(pg_loss.detach().item()),
        "kl": float(kl_loss.detach().item()),
        "val_loss": float(val_loss.detach().item()),
        "clip_frac": float(clip_frac.detach().item()),
    }
    return total, stats


@torch.inference_mode()
def evaluate_val_split(
    model: nn.Module,
    arrays: dict[str, torch.Tensor],
    device: torch.device,
    use_bf16: bool,
    batch_size: int = 1024,
) -> tuple[float, float, float]:
    was_training = model.training
    model.eval()
    sums = torch.zeros(3, device=device)
    n = len(arrays["tokens"])
    for i in range(0, n, batch_size):
        tokens = arrays["tokens"][i : i + batch_size].to(device).long()
        legal = arrays["legal"][i : i + batch_size].to(device).long()
        target = arrays["target"][i : i + batch_size].to(device).float()
        val_t = arrays["value"][i : i + batch_size].to(device).float()
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            pol_logits, val_logit = model.forward_both(tokens)
        pol_logits = pol_logits.float()
        val_logit = val_logit.float()
        log_p = legal_log_probs(pol_logits, legal)
        ce = -(target * log_p).sum(-1).mean()
        hits = (log_p.masked_fill(legal < 0, float("-inf")).argmax(-1) == target.argmax(-1)).float().mean()
        vbce = F.binary_cross_entropy_with_logits(val_logit, val_t)
        bs = len(tokens)
        sums[0] += ce * bs
        sums[1] += vbce * bs
        sums[2] += hits * bs
    if was_training:
        model.train()
    return tuple((sums / max(1, n)).tolist())


# ---------------------------------------------------------------------------
# CLI & main training loop
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="On-Policy Regret-GRPO RL for ChessFormerV2")
    p.add_argument("--init", required=True, help="pretrained ChessFormerV2 checkpoint (.pt, .safetensors, or hf://)")
    p.add_argument("--out", required=True, help="output directory for checkpoints & logs")
    p.add_argument("--data", default="data/train/pool380m-shuf", help="shard dir for sharp pool mix")
    p.add_argument("--val", default="data/train/val50k", help="validation split dir ('' to disable)")
    p.add_argument("--val-limit", type=int, default=0)
    p.add_argument("--exclude-tokens", default="data/puzzles/exclude_tokens_all.npy")
    p.add_argument("--puzzles-csv", default="data/puzzles/deepmind_puzzles_10k.csv")
    p.add_argument("--puzzles-every", type=int, default=0)
    p.add_argument("--puzzles-final", type=int, default=10000)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--positions", type=int, default=128)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--sample-temp", type=float, default=1.0)
    p.add_argument("--selfplay-frac", type=float, default=0.5)
    p.add_argument("--sp-open-temp", type=float, default=0.5)
    p.add_argument("--sp-open-plies", type=int, default=8)
    p.add_argument("--sp-temp", type=float, default=0.2)
    p.add_argument("--sp-min-ply", type=int, default=12)
    p.add_argument("--sp-max-ply", type=int, default=90)
    p.add_argument("--sharp-max-prob", type=float, default=0.75)
    p.add_argument("--sf-workers", type=int, default=12)
    p.add_argument("--sf-nodes", type=int, default=15000)
    p.add_argument("--sf-hash", type=int, default=16)
    p.add_argument("--sf-path", default="stockfish")
    p.add_argument("--rollout-plies", type=int, default=0)
    p.add_argument("--min-reward-spread", type=float, default=0.02)
    p.add_argument("--adv-clip", type=float, default=3.0)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--minibatch", type=int, default=64)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--kl-beta", type=float, default=0.04)
    p.add_argument("--value-weight", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--val-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv: list[str] | None = None) -> dict:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    stop_requested = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop_requested.set())

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = torch.device(args.device)
    use_bf16 = args.precision == "bf16" and device.type == "cuda"

    init_src = args.init if args.init.startswith("hf://") else resolve_path(args.init)
    model, init_ckpt = load_checkpoint(init_src, map_location=device)
    n_params = sum(p.numel() for p in model.parameters())
    ref_model = copy.deepcopy(model).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    save_args = dict(init_ckpt["args"])
    save_args["grpo_args"] = vars(args)

    exclude_void, exclude_bytes = load_exclude_index(args.exclude_tokens)
    if exclude_void is not None:
        print(f"Leak-free exclusion active: {len(exclude_void):,} puzzle positions", flush=True)

    shard_dirs: list[Path] = []
    if args.data and args.selfplay_frac < 1.0:
        shard_dirs, _ = pooled_shard_paths(args.data)
    pool_sampler = SharpPoolSampler(shard_dirs, exclude_void, exclude_bytes, seed=args.seed)

    val_arrays = None
    if args.val:
        val_paths, _ = shard_paths(resolve_path(args.val))
        val_raw = load_arrays(val_paths[0])
        if args.val_limit > 0:
            val_raw = {k: v[: args.val_limit] for k, v in val_raw.items()}
        val_arrays = {k: torch.from_numpy(v) for k, v in val_raw.items()}

    dm_rows = []
    if args.puzzles_csv:
        pz_path = resolve_path(args.puzzles_csv)
        if pz_path.exists():
            dm_rows = load_puzzles(pz_path)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95))

    out = resolve_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "log.jsonl"
    log_fh = log_path.open("a")

    print(
        f"Regret-GRPO initialized: init={args.init} params={n_params:,} (0 extra params) "
        f"device={device} bf16={use_bf16} steps={args.steps} pos/step={args.positions} "
        f"G={args.group_size} sf_workers={args.sf_workers} sf_nodes={args.sf_nodes} "
        f"rollout_plies={args.rollout_plies} kl_beta={args.kl_beta} val_w={args.value_weight}",
        flush=True,
    )

    started = time.time()
    total_positions_seen = 0
    total_nonzero_grad_steps = 0
    last_rec: dict = {}

    sf_pool = StockfishPool(
        num_workers=args.sf_workers,
        sf_path=args.sf_path,
        hash_mb=args.sf_hash,
        nodes=args.sf_nodes,
    )
    try:
        for step in range(1, args.steps + 1):
            if stop_requested.is_set():
                break

            if step <= args.warmup_steps:
                lr_scale = step / max(1, args.warmup_steps)
            else:
                prog = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
                lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for g in optimizer.param_groups:
                g["lr"] = args.lr * lr_scale

            n_sp = int(round(args.positions * args.selfplay_frac))
            n_pool = args.positions - n_sp
            sp_boards = sample_selfplay_positions(
                model,
                n_sp,
                device,
                use_bf16,
                rng,
                exclude_bytes,
                open_temp=args.sp_open_temp,
                open_plies=args.sp_open_plies,
                mid_temp=args.sp_temp,
                min_ply=args.sp_min_ply,
                max_ply=args.sp_max_ply,
            )
            pool_boards = pool_sampler.sample(
                model,
                n_pool,
                device,
                use_bf16,
                sharp_max_prob=args.sharp_max_prob,
            )
            boards = sp_boards + pool_boards
            if len(boards) < args.positions:
                deficit = args.positions - len(boards)
                extra = (
                    pool_sampler.sample(model, deficit, device, use_bf16, sharp_max_prob=args.sharp_max_prob)
                    if shard_dirs
                    else sample_selfplay_positions(model, deficit, device, use_bf16, rng, exclude_bytes)
                )
                boards.extend(extra)

            if exclude_void is not None and boards:
                tok_check = np.stack([encode_board(b) for b in boards], axis=0)
                keep_final = keep_non_excluded_mask(tok_check, exclude_void)
                boards = [b for b, ok in zip(boards, keep_final) if ok]
            assert_zero_leakage(boards, exclude_void)

            if not boards:
                continue

            model.eval()
            rollout_logits = batched_policy_logits(model, boards, device, use_bf16)

            n_pos = len(boards)
            G = args.group_size
            tokens_arr = np.zeros((n_pos, TOKENS), dtype=np.uint8)
            legal_arr = np.full((n_pos, MAX_LEGAL), -1, dtype=np.int64)
            group_leg_idx_arr = np.zeros((n_pos, G), dtype=np.int64)
            group_mask_arr = np.zeros((n_pos, G), dtype=bool)

            cand_boards: list[chess.Board] = []
            cand_povs: list[chess.Color] = []
            cand_map: list[tuple[int, int]] = []

            for bi, b in enumerate(boards):
                tokens_arr[bi] = encode_board(b)
                slots, slot_moves = legal_slots(b)
                if len(slots) > MAX_LEGAL:
                    slots = slots[:MAX_LEGAL]
                legal_arr[bi, : len(slots)] = slots
                leg_logits = rollout_logits[bi, slots]
                chosen_idxs = sample_move_group(leg_logits, G, args.sample_temp, rng)
                for gi, li in enumerate(chosen_idxs):
                    group_leg_idx_arr[bi, gi] = li
                    group_mask_arr[bi, gi] = True
                    b_next = b.copy(stack=False)
                    b_next.push(slot_moves[slots[li]])
                    cand_boards.append(b_next)
                    cand_povs.append(b.turn)
                    cand_map.append((bi, gi))

            eval_boards = advance_rollout_boards(model, cand_boards, args.rollout_plies, device, use_bf16)
            sf_rewards = sf_pool.evaluate_boards(eval_boards, cand_povs, nodes=args.sf_nodes)

            rewards_arr = np.zeros((n_pos, G), dtype=np.float32)
            for (bi, gi), r_val in zip(cand_map, sf_rewards):
                rewards_arr[bi, gi] = float(r_val)

            regrets: list[float] = []
            blunders: list[float] = []
            best_r_arr = np.zeros(n_pos, dtype=np.float32)
            adv_arr = np.zeros((n_pos, G), dtype=np.float32)
            active_pos: list[int] = []

            for bi in range(n_pos):
                g_cnt = int(group_mask_arr[bi].sum())
                if g_cnt < 2:
                    continue
                r_vec = rewards_arr[bi, :g_cnt]
                r_best = float(r_vec.max())
                r_min = float(r_vec.min())
                r_greedy = float(r_vec[0])
                best_r_arr[bi] = r_best
                reg = max(0.0, r_best - r_greedy)
                regrets.append(reg)
                blunders.append(1.0 if reg > 0.15 else 0.0)
                if (r_best - r_min) < args.min_reward_spread:
                    continue
                mean_r = float(r_vec.mean())
                std_r = float(r_vec.std())
                adv = np.clip((r_vec - mean_r) / (std_r + 1e-4), -args.adv_clip, args.adv_clip)
                adv_arr[bi, :g_cnt] = adv
                active_pos.append(bi)

            total_positions_seen += n_pos
            mean_regret = float(np.mean(regrets)) if regrets else 0.0
            blunder_rate = float(np.mean(blunders)) if blunders else 0.0
            mean_best_r = (
                float(np.mean([best_r_arr[i] for i in range(n_pos) if group_mask_arr[i].sum() >= 2]))
                if regrets
                else 0.5
            )

            step_stats = {"pg_loss": 0.0, "kl": 0.0, "val_loss": 0.0, "clip_frac": 0.0, "grad_norm": 0.0}
            if active_pos:
                act_idx = np.array(active_pos, dtype=np.int64)
                tok_t = torch.from_numpy(tokens_arr[act_idx]).to(device=device, dtype=torch.long)
                leg_t = torch.from_numpy(legal_arr[act_idx]).to(device=device, dtype=torch.long)
                g_idx_t = torch.from_numpy(group_leg_idx_arr[act_idx]).to(device=device, dtype=torch.long)
                g_mask_t = torch.from_numpy(group_mask_arr[act_idx]).to(device=device, dtype=torch.bool)
                adv_t = torch.from_numpy(adv_arr[act_idx]).to(device=device, dtype=torch.float32)
                best_r_t = torch.from_numpy(best_r_arr[act_idx]).to(device=device, dtype=torch.float32)

                with torch.no_grad():
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        old_pol, _ = model.forward_train(tok_t, return_all_loops=False)
                        ref_pol, _ = ref_model.forward_train(tok_t, return_all_loops=False)
                    old_leg_logp = legal_log_probs(old_pol.float(), leg_t)
                    old_group_logp = old_leg_logp.gather(1, g_idx_t.clamp(min=0)).detach()
                    ref_legal_logp = legal_log_probs(ref_pol.float(), leg_t).detach()

                model.train()
                n_act = len(act_idx)
                n_updates = 0
                for _ppo_ep in range(args.ppo_epochs):
                    perm = torch.randperm(n_act, device=device)
                    for mb_start in range(0, n_act, args.minibatch):
                        mb = perm[mb_start : mb_start + args.minibatch]
                        optimizer.zero_grad(set_to_none=True)
                        loss, st = compute_grpo_minibatch_loss(
                            model=model,
                            tokens=tok_t[mb],
                            legal=leg_t[mb],
                            group_leg_idx=g_idx_t[mb],
                            group_mask=g_mask_t[mb],
                            advantages=adv_t[mb],
                            old_group_logp=old_group_logp[mb],
                            ref_legal_logp=ref_legal_logp[mb],
                            best_r=best_r_t[mb],
                            clip_eps=args.clip_eps,
                            kl_beta=args.kl_beta,
                            value_weight=args.value_weight,
                            use_bf16=use_bf16,
                        )
                        if not torch.isfinite(loss):
                            raise RuntimeError(f"Non-finite GRPO loss at step {step}: {loss.item()}")
                        loss.backward()
                        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
                        if not math.isfinite(gnorm):
                            raise RuntimeError(f"Non-finite gradient norm at step {step}: {gnorm}")
                        if gnorm > 0.0:
                            total_nonzero_grad_steps += 1
                        optimizer.step()
                        for k in ("pg_loss", "kl", "val_loss", "clip_frac"):
                            step_stats[k] += st[k]
                        step_stats["grad_norm"] += gnorm
                        n_updates += 1
                if n_updates > 0:
                    for k in step_stats:
                        step_stats[k] /= n_updates

            rec = {
                "step": step,
                "positions_seen": total_positions_seen,
                "sampled_sp": len(sp_boards),
                "sampled_pool": len(boards) - len(sp_boards),
                "active_groups": len(active_pos),
                "mean_regret": round(mean_regret, 5),
                "blunder_rate": round(blunder_rate, 5),
                "mean_best_r": round(mean_best_r, 5),
                "pg_loss": round(step_stats["pg_loss"], 5),
                "kl": round(step_stats["kl"], 5),
                "val_loss": round(step_stats["val_loss"], 5),
                "clip_frac": round(step_stats["clip_frac"], 4),
                "grad_norm": round(step_stats["grad_norm"], 4),
                "lr": round(optimizer.param_groups[0]["lr"], 7),
                "excluded_pool": pool_sampler.excluded_total,
                "seconds": round(time.time() - started, 2),
            }

            is_final = step == args.steps
            if val_arrays is not None and (step % args.val_every == 0 or is_final):
                vce, vbce, vtop1 = evaluate_val_split(model, val_arrays, device, use_bf16)
                rec["val_ce"] = round(vce, 5)
                rec["val_top1"] = round(vtop1, 5)
                rec["val_value_bce"] = round(vbce, 5)

            if dm_rows:
                pz_n = 0
                if is_final and args.puzzles_final > 0:
                    pz_n = min(args.puzzles_final, len(dm_rows))
                elif args.puzzles_every > 0 and step % args.puzzles_every == 0:
                    pz_n = min(1000, len(dm_rows))
                if pz_n > 0:
                    model.eval()
                    pz = evaluate_puzzles(model, dm_rows[:pz_n], device, batch_size=512, precision=args.precision)
                    model.train()
                    rec[f"dm{pz_n}_solved"] = pz["solved"]
                    if pz_n == len(dm_rows):
                        rec["dm_bands"] = pz["bands"]

            if args.save_every > 0 and step % args.save_every == 0 and not is_final:
                torch.save({"args": save_args, "state": model.state_dict()}, out / f"ckpt-step{step}.pt")

            last_rec = rec
            print(json.dumps(rec), flush=True)
            log_fh.write(json.dumps(rec) + "\n")
            log_fh.flush()
    finally:
        sf_pool.close()
        log_fh.close()

    torch.save({"args": save_args, "state": model.state_dict()}, out / "model.pt")
    bf16_size = save_bf16_safetensors(model, out / "model_bf16.safetensors")
    pure_size = save_pure_bf16_safetensors(model, out / "model_pure_bf16.safetensors")
    summary = {
        "out": str(out),
        "params": n_params,
        "nonzero_grad_steps": total_nonzero_grad_steps,
        "bf16_bytes": bf16_size,
        "pure_bf16_bytes": pure_size,
        "last_log": last_rec,
    }
    print(
        f"Regret-GRPO complete: params={n_params:,}, nonzero_grad_steps={total_nonzero_grad_steps}, "
        f"model_bf16.safetensors={bf16_size / 1e6:.4f} MB, "
        f"model_pure_bf16.safetensors={pure_size / 1e6:.4f} MB",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    main()
