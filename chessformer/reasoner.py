"""ChessFormer-R1: Neural Chess Reasoning Model (<think> Multi-Line PV + Backtracking + GRPO).

Wraps a pretrained `ChessFormerV2` board encoder and adds a lightweight causal `R1Decoder`
with cross-attention to the 64 encoded board squares and live `RayGeometry` move embeddings.

Compact 14-token structured thinking trace (fixed length `TRACE_LEN = 14`):
  0: <BOS_THINK>
  1: <LINE1>
  2: m1_1       (root side-to-move candidate 1)
  3: m1_2       (opponent reply, or <END_LINE> if game over)
  4: m1_3       (root side-to-move follow-up, or <END_LINE> if game over)
  5: <EVAL_k1>  (0..4: Losing / Worse / Equal / Better / Winning)
  6: <LINE2>
  7: m2_1       (root side-to-move candidate 2)
  8: m2_2       (opponent reply, or <END_LINE> if game over)
  9: m2_3       (root side-to-move follow-up, or <END_LINE> if game over)
 10: <EVAL_k2>  (0..4)
 11: <CONFIRM> or <BACKTRACK>
 12: <COMMIT>
 13: m_final    (final committed legal move)

All move tokens (`0..4095`, `from_sq * 64 + to_sq`) live in the ROOT board's side-to-move
oriented coordinate frame (`move_slot(move, root_flipped)`), so `board_h[from]` and
`board_h[to]` align directly with the root encoder's 64 square tokens for both White and
Black to move.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chessformer.encoding import decode_tokens_to_board, encode_board, move_slot
from chessformer.geometry import NUM_RAY_CHANNELS
from chessformer.model import (
    CHESSFORMER_V2_DEFAULTS,
    ChessFormerV2,
    from_args as encoder_from_args,
    load_checkpoint,
)

# ---------------------------------------------------------------------------
# Reasoning vocabulary constants (4096 move slots + 16 control tokens = 4112)
# ---------------------------------------------------------------------------

MOVE_VOCAB_SIZE = 4096
NUM_SPECIAL_TOKENS = 16
VOCAB_SIZE = MOVE_VOCAB_SIZE + NUM_SPECIAL_TOKENS  # 4112

TOK_BOS_THINK = 4096
TOK_LINE1 = 4097
TOK_LINE2 = 4098
TOK_EVAL_0 = 4099  # Losing  (wp < 0.20)
TOK_EVAL_1 = 4100  # Worse   (0.20 <= wp < 0.40)
TOK_EVAL_2 = 4101  # Equal   (0.40 <= wp < 0.60)
TOK_EVAL_3 = 4102  # Better  (0.60 <= wp < 0.80)
TOK_EVAL_4 = 4103  # Winning (wp >= 0.80)
TOK_BACKTRACK = 4104
TOK_CONFIRM = 4105
TOK_COMMIT = 4106
TOK_END_LINE = 4107
TOK_EOS = 4108
TOK_PAD = 4109

EVAL_TOKENS = (TOK_EVAL_0, TOK_EVAL_1, TOK_EVAL_2, TOK_EVAL_3, TOK_EVAL_4)
EVAL_NAMES = ("Losing", "Worse", "Equal", "Better", "Winning")
DECISION_TOKENS = (TOK_CONFIRM, TOK_BACKTRACK)

TRACE_LEN = 14
PRED_LEN = TRACE_LEN - 1  # 13 predicted tokens (positions 1..13)

SPECIAL_TOKEN_NAMES: dict[int, str] = {
    TOK_BOS_THINK: "<BOS_THINK>",
    TOK_LINE1: "<LINE1>",
    TOK_LINE2: "<LINE2>",
    TOK_EVAL_0: "<EVAL_0:Losing>",
    TOK_EVAL_1: "<EVAL_1:Worse>",
    TOK_EVAL_2: "<EVAL_2:Equal>",
    TOK_EVAL_3: "<EVAL_3:Better>",
    TOK_EVAL_4: "<EVAL_4:Winning>",
    TOK_BACKTRACK: "<BACKTRACK>",
    TOK_CONFIRM: "<CONFIRM>",
    TOK_COMMIT: "<COMMIT>",
    TOK_END_LINE: "<END_LINE>",
    TOK_EOS: "<EOS>",
    TOK_PAD: "<PAD>",
}


def win_prob_to_eval_bin(wp: float) -> int:
    """Map side-to-move win probability in [0, 1] to discrete eval bin 0..4."""
    if wp < 0.20:
        return 0
    if wp < 0.40:
        return 1
    if wp < 0.60:
        return 2
    if wp < 0.80:
        return 3
    return 4


def win_prob_to_eval_token(wp: float) -> int:
    return EVAL_TOKENS[win_prob_to_eval_bin(wp)]


def eval_token_to_idx(tok: int) -> int:
    if TOK_EVAL_0 <= tok <= TOK_EVAL_4:
        return tok - TOK_EVAL_0
    return 2


def eval_token_to_name(tok: int) -> str:
    return EVAL_NAMES[eval_token_to_idx(tok)]


def legal_slots_in_root_frame(
    board: chess.Board, root_flipped: bool
) -> tuple[list[int], dict[int, chess.Move]]:
    """Return `(slot_list, {slot: move})` for `board.legal_moves` in the ROOT board's coordinate frame."""
    slots: dict[int, chess.Move] = {}
    for move in board.legal_moves:
        slot = move_slot(move, root_flipped)
        if slot not in slots or move.promotion == chess.QUEEN:
            slots[slot] = move
    return list(slots), slots


def encode_trace(
    root_board: chess.Board,
    line1_moves: Sequence[chess.Move],
    wp1: float,
    line2_moves: Sequence[chess.Move],
    wp2: float,
    final_move: chess.Move,
    backtracked: bool,
) -> list[int]:
    """Encode two candidate PV lines (up to 3 plies each) and final decision into a 14-token trace."""
    root_flipped = root_board.turn == chess.BLACK

    def _pack_line(moves: Sequence[chess.Move]) -> list[int]:
        out: list[int] = []
        for k in range(3):
            if k < len(moves):
                out.append(move_slot(moves[k], root_flipped))
            else:
                out.append(TOK_END_LINE)
        return out

    l1 = _pack_line(line1_moves)
    l2 = _pack_line(line2_moves)
    dec_tok = TOK_BACKTRACK if backtracked else TOK_CONFIRM
    fin_slot = move_slot(final_move, root_flipped)
    return [
        TOK_BOS_THINK,
        TOK_LINE1,
        l1[0],
        l1[1],
        l1[2],
        win_prob_to_eval_token(wp1),
        TOK_LINE2,
        l2[0],
        l2[1],
        l2[2],
        win_prob_to_eval_token(wp2),
        dec_tok,
        TOK_COMMIT,
        fin_slot,
    ]


def parse_trace_on_board(root_board: chess.Board, trace_ids: Sequence[int]) -> dict:
    """Decode a 14-token trace against `root_board` into legal `chess.Move`s and readable SAN strings."""
    root_flipped = root_board.turn == chess.BLACK
    _, root_slot_moves = legal_slots_in_root_frame(root_board, root_flipped)

    def _replay_line(tok_slice: Sequence[int]) -> tuple[list[chess.Move], list[str]]:
        sim = root_board.copy(stack=False)
        moves_out: list[chess.Move] = []
        san_out: list[str] = []
        for tok in tok_slice:
            t = int(tok)
            if t == TOK_END_LINE or t >= MOVE_VOCAB_SIZE:
                break
            if sim.is_game_over(claim_draw=True):
                break
            _, leg_map = legal_slots_in_root_frame(sim, root_flipped)
            mv = leg_map.get(t)
            if mv is None:
                break
            san_out.append(sim.san(mv))
            moves_out.append(mv)
            sim.push(mv)
        return moves_out, san_out

    l1_moves, l1_san = _replay_line(trace_ids[2:5])
    l2_moves, l2_san = _replay_line(trace_ids[7:10])
    eval1_tok = int(trace_ids[5])
    eval2_tok = int(trace_ids[10])
    backtracked = int(trace_ids[11]) == TOK_BACKTRACK
    final_slot = int(trace_ids[13])
    final_move = root_slot_moves.get(final_slot)
    if final_move is None:
        final_move = next(iter(root_slot_moves.values()))
        final_slot = move_slot(final_move, root_flipped)
    final_san = root_board.san(final_move)

    dec_str = "<BACKTRACK>" if backtracked else "<CONFIRM>"
    l1_str = " ".join(l1_san) if l1_san else "<END_LINE>"
    l2_str = " ".join(l2_san) if l2_san else "<END_LINE>"
    eval1_name = eval_token_to_name(eval1_tok)
    eval2_name = eval_token_to_name(eval2_tok)
    formatted = (
        f"<LINE1> {l1_str} [{eval1_name}] "
        f"<LINE2> {l2_str} [{eval2_name}] "
        f"{dec_str} <COMMIT> {final_san}"
    )
    return {
        "move": final_move,
        "uci": final_move.uci(),
        "san": final_san,
        "move_slot": final_slot,
        "trace_ids": [int(x) for x in trace_ids],
        "trace_moves": {"line1": l1_moves, "line2": l2_moves, "final": final_move},
        "line1_san": l1_san,
        "line2_san": l2_san,
        "eval1": eval1_name,
        "eval1_idx": eval_token_to_idx(eval1_tok),
        "eval2": eval2_name,
        "eval2_idx": eval_token_to_idx(eval2_tok),
        "backtracked": backtracked,
        "formatted": formatted,
    }


def build_trace_allowed_masks(
    boards: Sequence[chess.Board],
    trace_ids: torch.Tensor,
    enforce_line_legality: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-step allowed-token masks matching `generate_trace`.

    Returns:
        allowed_mask: bool `[B, 13, VOCAB_SIZE]` (for predicting `trace_ids[:, 1:]`)
        decision_mask: bool `[B, 13]` (True on non-forced decision steps with >1 valid option)
    """
    B = len(boards)
    t_np = trace_ids.detach().cpu().numpy()
    allowed = np.zeros((B, PRED_LEN, VOCAB_SIZE), dtype=bool)
    decision = np.zeros((B, PRED_LEN), dtype=bool)

    for bi, root_board in enumerate(boards):
        root_flipped = root_board.turn == chess.BLACK
        root_slots, root_map = legal_slots_in_root_frame(root_board, root_flipped)

        allowed[bi, 0, TOK_LINE1] = True

        if enforce_line_legality:
            allowed[bi, 1, root_slots] = True
            decision[bi, 1] = len(root_slots) > 1
        else:
            allowed[bi, 1, :MOVE_VOCAB_SIZE] = True
            decision[bi, 1] = True

        sim1 = root_board.copy(stack=False)
        m1_1 = int(t_np[bi, 2])
        sim1_ok = m1_1 in root_map
        if sim1_ok:
            sim1.push(root_map[m1_1])

        for pred_pos, seq_pos in ((2, 3), (3, 4)):
            if enforce_line_legality:
                if sim1_ok and not sim1.is_game_over(claim_draw=True):
                    s_list, s_map = legal_slots_in_root_frame(sim1, root_flipped)
                    if s_list:
                        allowed[bi, pred_pos, s_list] = True
                        tok_val = int(t_np[bi, seq_pos])
                        if tok_val == TOK_END_LINE:
                            allowed[bi, pred_pos, TOK_END_LINE] = True
                        decision[bi, pred_pos] = len(s_list) > 1
                        if tok_val in s_map:
                            sim1.push(s_map[tok_val])
                        else:
                            sim1_ok = False
                    else:
                        allowed[bi, pred_pos, TOK_END_LINE] = True
                        sim1_ok = False
                else:
                    allowed[bi, pred_pos, TOK_END_LINE] = True
                    sim1_ok = False
            else:
                allowed[bi, pred_pos, :MOVE_VOCAB_SIZE] = True
                allowed[bi, pred_pos, TOK_END_LINE] = True
                decision[bi, pred_pos] = True

        allowed[bi, 4, list(EVAL_TOKENS)] = True
        decision[bi, 4] = True
        allowed[bi, 5, TOK_LINE2] = True

        if enforce_line_legality:
            alt_slots = [s for s in root_slots if s != m1_1] if len(root_slots) >= 2 else root_slots
            m2_1 = int(t_np[bi, 7])
            allowed[bi, 6, alt_slots] = True
            if m2_1 in root_map and not allowed[bi, 6, m2_1]:
                allowed[bi, 6, m2_1] = True
            decision[bi, 6] = len(alt_slots) > 1
        else:
            allowed[bi, 6, :MOVE_VOCAB_SIZE] = True
            decision[bi, 6] = True

        sim2 = root_board.copy(stack=False)
        m2_1 = int(t_np[bi, 7])
        sim2_ok = m2_1 in root_map
        if sim2_ok:
            sim2.push(root_map[m2_1])

        for pred_pos, seq_pos in ((7, 8), (8, 9)):
            if enforce_line_legality:
                if sim2_ok and not sim2.is_game_over(claim_draw=True):
                    s_list, s_map = legal_slots_in_root_frame(sim2, root_flipped)
                    if s_list:
                        allowed[bi, pred_pos, s_list] = True
                        tok_val = int(t_np[bi, seq_pos])
                        if tok_val == TOK_END_LINE:
                            allowed[bi, pred_pos, TOK_END_LINE] = True
                        decision[bi, pred_pos] = len(s_list) > 1
                        if tok_val in s_map:
                            sim2.push(s_map[tok_val])
                        else:
                            sim2_ok = False
                    else:
                        allowed[bi, pred_pos, TOK_END_LINE] = True
                        sim2_ok = False
                else:
                    allowed[bi, pred_pos, TOK_END_LINE] = True
                    sim2_ok = False
            else:
                allowed[bi, pred_pos, :MOVE_VOCAB_SIZE] = True
                allowed[bi, pred_pos, TOK_END_LINE] = True
                decision[bi, pred_pos] = True

        allowed[bi, 9, list(EVAL_TOKENS)] = True
        decision[bi, 9] = True
        allowed[bi, 10, list(DECISION_TOKENS)] = True
        decision[bi, 10] = True
        allowed[bi, 11, TOK_COMMIT] = True
        allowed[bi, 12, root_slots] = True
        decision[bi, 12] = len(root_slots) > 1

    device = trace_ids.device
    return torch.from_numpy(allowed).to(device), torch.from_numpy(decision).to(device)


# ---------------------------------------------------------------------------
# Causal Reasoning Decoder (R1Decoder)
# ---------------------------------------------------------------------------


class R1DecoderBlock(nn.Module):
    """Causal transformer decoder block: Self-Attn -> Cross-Attn to 64 board squares -> SwiGLU MLP."""

    def __init__(self, width: int, heads: int, mlp_mult: float = 2.0) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError(f"Decoder width {width} must be divisible by heads {heads}")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads

        self.n_sa = nn.RMSNorm(width)
        self.sa_qkv = nn.Linear(width, 3 * width, bias=False)
        self.sa_qn = nn.RMSNorm(self.head_dim)
        self.sa_kn = nn.RMSNorm(self.head_dim)
        self.sa_proj = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.sa_proj.weight)

        self.n_ca = nn.RMSNorm(width)
        self.ca_q = nn.Linear(width, width, bias=False)
        self.ca_kv = nn.Linear(width, 2 * width, bias=False)
        self.ca_qn = nn.RMSNorm(self.head_dim)
        self.ca_kn = nn.RMSNorm(self.head_dim)
        self.ca_proj = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.ca_proj.weight)

        self.n_mlp = nn.RMSNorm(width)
        hid = max(16, int(round(mlp_mult * width / 16)) * 16)
        self.up = nn.Linear(width, 2 * hid, bias=False)
        self.down = nn.Linear(hid, width, bias=False)
        nn.init.zeros_(self.down.weight)

    def forward(self, x: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        H, Hd = self.heads, self.head_dim

        y = self.n_sa(x)
        qkv = self.sa_qkv(y).view(B, L, 3, H, Hd).permute(2, 0, 3, 1, 4)
        q, k, v = self.sa_qn(qkv[0]), self.sa_kn(qkv[1]), qkv[2]
        sa_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.sa_proj(sa_out.transpose(1, 2).reshape(B, L, D))

        yc = self.n_ca(x)
        cq = self.ca_qn(self.ca_q(yc).view(B, L, H, Hd).transpose(1, 2))
        ckv = self.ca_kv(mem).view(B, 64, 2, H, Hd).permute(2, 0, 3, 1, 4)
        ck, cv = self.ca_kn(ckv[0]), ckv[1]
        ca_out = F.scaled_dot_product_attention(cq, ck, cv, is_causal=False)
        x = x + self.ca_proj(ca_out.transpose(1, 2).reshape(B, L, D))

        z = self.n_mlp(x)
        g, u = self.up(z).chunk(2, dim=-1)
        x = x + self.down(F.silu(g) * u)
        return x


class R1Decoder(nn.Module):
    """Lightweight causal reasoning decoder conditioned on encoded ChessFormer board squares."""

    def __init__(
        self,
        enc_width: int,
        width: int | None = None,
        layers: int = 3,
        heads: int = 8,
        mlp_mult: float = 2.0,
        pair_dim: int = 32,
        use_ray: bool = True,
    ) -> None:
        super().__init__()
        self.enc_width = enc_width
        self.width = enc_width if width is None else int(width)
        self.layers_count = layers
        self.heads = heads
        self.mlp_mult = mlp_mult
        self.pair_dim = pair_dim
        self.out_dim = max(16, min(64, self.width // 2))
        self.use_ray = use_ray

        self.board_proj: nn.Module = (
            nn.Identity() if self.width == enc_width else nn.Linear(enc_width, self.width, bias=False)
        )
        self.mem_norm = nn.RMSNorm(self.width)

        self.from_emb = nn.Embedding(64, self.width)
        self.to_emb = nn.Embedding(64, self.width)
        self.ctrl_emb = nn.Embedding(NUM_SPECIAL_TOKENS, self.width)
        self.pos_emb = nn.Parameter(torch.randn(TRACE_LEN, self.width) * 0.02)
        for emb in (self.from_emb, self.to_emb, self.ctrl_emb):
            nn.init.normal_(emb.weight, std=0.02)

        self.ray_move_proj = nn.Linear(NUM_RAY_CHANNELS, self.width, bias=False) if use_ray else None
        if self.ray_move_proj is not None:
            nn.init.normal_(self.ray_move_proj.weight, std=0.02)

        self.blocks = nn.ModuleList(
            [R1DecoderBlock(self.width, heads, mlp_mult=mlp_mult) for _ in range(layers)]
        )

        self.out_norm = nn.RMSNorm(self.width)
        self.out_from_q = nn.Linear(self.width, self.out_dim, bias=False)
        self.out_from_k = nn.Linear(self.width, self.out_dim, bias=False)
        self.out_to_q = nn.Linear(self.width, self.out_dim, bias=False)
        self.out_to_k = nn.Linear(self.width, self.out_dim, bias=False)
        self.out_pair_u = nn.Linear(self.width, pair_dim)
        self.out_pair_from = nn.Linear(self.width, pair_dim, bias=False)
        self.out_pair_to = nn.Linear(self.width, pair_dim, bias=False)
        self.out_prior_gate = nn.Linear(self.width, 1)
        nn.init.zeros_(self.out_prior_gate.weight)
        nn.init.constant_(self.out_prior_gate.bias, 0.1)
        self.ctrl_head = nn.Linear(self.width, NUM_SPECIAL_TOKENS)

    def forward(
        self,
        input_ids: torch.Tensor,
        board_h: torch.Tensor,
        ray_rel: torch.Tensor | None = None,
        base_pol_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute next-token vocabulary logits fp32 `[B, L, VOCAB_SIZE]`."""
        B, L = input_ids.shape
        if L > TRACE_LEN:
            raise ValueError(f"Sequence length {L} exceeds TRACE_LEN={TRACE_LEN}")

        mem = self.mem_norm(self.board_proj(board_h.to(self.pos_emb.dtype)))  # [B, 64, D]

        is_move = input_ids < MOVE_VOCAB_SIZE
        move_ids = input_ids.clamp(0, MOVE_VOCAB_SIZE - 1)
        from_sq = move_ids // 64
        to_sq = move_ids % 64

        from_idx = from_sq.unsqueeze(-1).expand(-1, -1, self.width)
        to_idx = to_sq.unsqueeze(-1).expand(-1, -1, self.width)
        h_from = mem.gather(1, from_idx)
        h_to = mem.gather(1, to_idx)
        move_x = self.from_emb(from_sq) + self.to_emb(to_sq) + h_from + h_to

        if self.ray_move_proj is not None and ray_rel is not None:
            ray_pairs = ray_rel.to(move_x.dtype).flatten(2).transpose(1, 2)  # [B, 4096, 12]
            ray_tok = ray_pairs.gather(1, move_ids.unsqueeze(-1).expand(-1, -1, NUM_RAY_CHANNELS))
            move_x = move_x + self.ray_move_proj(ray_tok)

        ctrl_ids = (input_ids - MOVE_VOCAB_SIZE).clamp(0, NUM_SPECIAL_TOKENS - 1)
        ctrl_x = self.ctrl_emb(ctrl_ids)
        x = torch.where(is_move.unsqueeze(-1), move_x, ctrl_x)
        x = x + self.pos_emb[:L].unsqueeze(0).to(x.dtype)

        for blk in self.blocks:
            x = blk(x, mem)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            u = self.out_norm(x.float())
            m = mem.float()
            scale_sq = self.out_dim ** -0.5
            from_s = torch.matmul(self.out_from_q(u), self.out_from_k(m).transpose(1, 2)) * scale_sq
            to_s = torch.matmul(self.out_to_q(u), self.out_to_k(m).transpose(1, 2)) * scale_sq
            u_pair = self.out_pair_u(u)
            p_from = self.out_pair_from(m)
            p_to = self.out_pair_to(m)
            pf = u_pair.unsqueeze(2) * p_from.unsqueeze(1)
            joint = torch.matmul(pf, p_to.unsqueeze(1).transpose(-1, -2)) * (self.pair_dim ** -0.5)
            move_logits = (from_s.unsqueeze(-1) + to_s.unsqueeze(-2) + joint).flatten(-2)
            if base_pol_logits is not None:
                prior_scale = self.out_prior_gate(u)
                move_logits = move_logits + prior_scale * base_pol_logits.float().unsqueeze(1)
            ctrl_logits = self.ctrl_head(u)
            return torch.cat([move_logits, ctrl_logits], dim=-1)


# ---------------------------------------------------------------------------
# Full ChessFormer-R1 Model (Encoder + Reasoning Decoder)
# ---------------------------------------------------------------------------


def _sample_from_masked_logits(
    masked_logits: torch.Tensor,
    temp: float,
    top_p: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample next token from masked logits `[B, V]`, returning `(chosen_ids [B], policy_logp [B])`."""
    raw_logp = F.log_softmax(masked_logits.float(), dim=-1)
    if temp <= 1e-6:
        chosen = masked_logits.argmax(dim=-1)
    else:
        scaled = masked_logits.float() / float(temp)
        probs = F.softmax(scaled, dim=-1)
        if 0.0 < top_p < 1.0:
            sorted_p, sorted_idx = torch.sort(probs, dim=-1, descending=True)
            cum_p = torch.cumsum(sorted_p, dim=-1)
            remove = (cum_p - sorted_p) >= top_p
            remove[:, 0] = False
            sorted_p = sorted_p.masked_fill(remove, 0.0)
            sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            sampled_sorted = torch.multinomial(sorted_p, num_samples=1).squeeze(-1)
            chosen = sorted_idx.gather(1, sampled_sorted.unsqueeze(1)).squeeze(1)
        else:
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            chosen = torch.multinomial(probs, num_samples=1).squeeze(-1)
    chosen_logp = raw_logp.gather(1, chosen.unsqueeze(1)).squeeze(1)
    return chosen, chosen_logp


class ChessFormerR1(nn.Module):
    """ChessFormer-R1: pretrained `ChessFormerV2` board encoder + causal multi-line `R1Decoder`."""

    arch = "chessformer_r1"

    def __init__(
        self,
        encoder: ChessFormerV2,
        dec_layers: int = 3,
        dec_width: int | None = None,
        dec_heads: int | None = None,
        dec_mlp_mult: float = 2.0,
        dec_pair_dim: int = 32,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        d_w = encoder.width if dec_width is None else int(dec_width)
        d_h = encoder.heads if dec_heads is None else int(dec_heads)
        self.dec_layers = int(dec_layers)
        self.dec_width = d_w
        self.dec_heads = d_h
        self.dec_mlp_mult = float(dec_mlp_mult)
        self.dec_pair_dim = int(dec_pair_dim)
        self.decoder = R1Decoder(
            enc_width=encoder.width,
            width=d_w,
            layers=self.dec_layers,
            heads=d_h,
            mlp_mult=self.dec_mlp_mult,
            pair_dim=self.dec_pair_dim,
            use_ray=encoder.use_ray,
        )

    def encode_board_states(
        self, tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Run the `ChessFormerV2` board encoder once -> `(board_h [B,64,D], ray_rel, base_pol, base_val)`."""
        states, ray_rel = self.encoder._trunk_states(tokens, return_all_loops=False)
        assert isinstance(states, torch.Tensor)
        base_pol, base_val, board_h = self.encoder._heads_with_hidden(states, ray_rel)
        return board_h, ray_rel, base_pol, base_val

    def forward_sft(self, tokens: torch.Tensor, trace_ids: torch.Tensor) -> torch.Tensor:
        """Teacher-forced SFT forward pass: `trace_ids [B, 14]` -> logits `[B, 13, VOCAB_SIZE]`."""
        board_h, ray_rel, base_pol, _ = self.encode_board_states(tokens)
        return self.decoder(trace_ids[:, :-1], board_h, ray_rel, base_pol)

    def score_traces(
        self,
        tokens: torch.Tensor,
        trace_ids: torch.Tensor,
        boards: Sequence[chess.Board] | None = None,
        enforce_line_legality: bool = True,
    ) -> torch.Tensor:
        """Return per-token log-probabilities `[B, 13]` of realized tokens `trace_ids[:, 1:]`."""
        logits = self.forward_sft(tokens, trace_ids)
        targets = trace_ids[:, 1:].long()
        if boards is not None:
            allowed_mask, _ = build_trace_allowed_masks(
                boards, trace_ids, enforce_line_legality=enforce_line_legality
            )
            masked_logits = logits.masked_fill(~allowed_mask, float("-inf"))
            log_p = F.log_softmax(masked_logits, dim=-1)
        else:
            log_p = F.log_softmax(logits, dim=-1)
        return log_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    def score_traces_with_kl(
        self,
        tokens: torch.Tensor,
        trace_ids: torch.Tensor,
        boards: Sequence[chess.Board],
        ref_logits: torch.Tensor,
        enforce_line_legality: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(token_logp [B,13], kl_per_tok [B,13], decision_mask [B,13])` with exact step-wise KL."""
        logits = self.forward_sft(tokens, trace_ids)
        targets = trace_ids[:, 1:].long()
        allowed_mask, decision_mask = build_trace_allowed_masks(
            boards, trace_ids, enforce_line_legality=enforce_line_legality
        )
        m_logits = logits.masked_fill(~allowed_mask, float("-inf"))
        m_ref = ref_logits.float().masked_fill(~allowed_mask, float("-inf"))

        log_pi = F.log_softmax(m_logits, dim=-1).masked_fill(~allowed_mask, 0.0)
        pi = F.softmax(m_logits, dim=-1).masked_fill(~allowed_mask, 0.0)
        log_ref = F.log_softmax(m_ref, dim=-1).masked_fill(~allowed_mask, 0.0)

        tok_logp = log_pi.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        kl_per_tok = (pi * (log_pi - log_ref)).sum(dim=-1)
        return tok_logp, kl_per_tok, decision_mask

    @torch.inference_mode()
    def generate_trace(
        self,
        tokens: torch.Tensor | None,
        boards: chess.Board | Sequence[chess.Board],
        temp: float = 0.0,
        top_p: float = 0.95,
        enforce_line_legality: bool = True,
        use_bf16: bool = False,
    ) -> dict | list[dict]:
        """Encode the board once, decode the 14-token thinking trace, and return parsed reasoning dict(s)."""
        single = isinstance(boards, chess.Board)
        board_list = [boards] if single else list(boards)
        B = len(board_list)
        if B == 0:
            return []

        device = next(self.parameters()).device
        if tokens is None:
            tok_np = np.stack([encode_board(b) for b in board_list], axis=0)
            tokens = torch.from_numpy(tok_np).to(device=device, dtype=torch.long)
        else:
            tokens = tokens.to(device=device, dtype=torch.long)
            if tokens.ndim == 1:
                tokens = tokens.unsqueeze(0)

        was_training = self.training
        self.eval()

        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"
        ):
            board_h, ray_rel, base_pol, _ = self.encode_board_states(tokens)

        root_flipped = [b.turn == chess.BLACK for b in board_list]
        root_slots_list: list[list[int]] = []
        root_maps: list[dict[int, chess.Move]] = []
        for b, fl in zip(board_list, root_flipped):
            sl, mp = legal_slots_in_root_frame(b, fl)
            root_slots_list.append(sl)
            root_maps.append(mp)

        sim1 = [b.copy(stack=False) for b in board_list]
        sim1_ok = [True] * B
        sim2 = [b.copy(stack=False) for b in board_list]
        sim2_ok = [True] * B
        m1_1_chosen = [-1] * B

        seq = torch.full((B, 1), TOK_BOS_THINK, dtype=torch.long, device=device)
        logprobs_steps: list[torch.Tensor] = []

        for pred_pos in range(PRED_LEN):
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"
            ):
                step_logits = self.decoder(seq, board_h, ray_rel, base_pol)[:, -1, :]

            allowed_np = np.zeros((B, VOCAB_SIZE), dtype=bool)
            if pred_pos == 0:
                allowed_np[:, TOK_LINE1] = True
            elif pred_pos == 1:
                if enforce_line_legality:
                    for bi in range(B):
                        allowed_np[bi, root_slots_list[bi]] = True
                else:
                    allowed_np[:, :MOVE_VOCAB_SIZE] = True
            elif pred_pos in (2, 3):
                if enforce_line_legality:
                    for bi in range(B):
                        if sim1_ok[bi] and not sim1[bi].is_game_over(claim_draw=True):
                            sl, _ = legal_slots_in_root_frame(sim1[bi], root_flipped[bi])
                            if sl:
                                allowed_np[bi, sl] = True
                            else:
                                allowed_np[bi, TOK_END_LINE] = True
                                sim1_ok[bi] = False
                        else:
                            allowed_np[bi, TOK_END_LINE] = True
                            sim1_ok[bi] = False
                else:
                    allowed_np[:, :MOVE_VOCAB_SIZE] = True
                    allowed_np[:, TOK_END_LINE] = True
            elif pred_pos == 4:
                allowed_np[:, list(EVAL_TOKENS)] = True
            elif pred_pos == 5:
                allowed_np[:, TOK_LINE2] = True
            elif pred_pos == 6:
                if enforce_line_legality:
                    for bi in range(B):
                        r_sl = root_slots_list[bi]
                        alt_sl = [s for s in r_sl if s != m1_1_chosen[bi]] if len(r_sl) >= 2 else r_sl
                        allowed_np[bi, alt_sl] = True
                else:
                    allowed_np[:, :MOVE_VOCAB_SIZE] = True
            elif pred_pos in (7, 8):
                if enforce_line_legality:
                    for bi in range(B):
                        if sim2_ok[bi] and not sim2[bi].is_game_over(claim_draw=True):
                            sl, _ = legal_slots_in_root_frame(sim2[bi], root_flipped[bi])
                            if sl:
                                allowed_np[bi, sl] = True
                            else:
                                allowed_np[bi, TOK_END_LINE] = True
                                sim2_ok[bi] = False
                        else:
                            allowed_np[bi, TOK_END_LINE] = True
                            sim2_ok[bi] = False
                else:
                    allowed_np[:, :MOVE_VOCAB_SIZE] = True
                    allowed_np[:, TOK_END_LINE] = True
            elif pred_pos == 9:
                allowed_np[:, list(EVAL_TOKENS)] = True
            elif pred_pos == 10:
                allowed_np[:, list(DECISION_TOKENS)] = True
            elif pred_pos == 11:
                allowed_np[:, TOK_COMMIT] = True
            elif pred_pos == 12:
                for bi in range(B):
                    allowed_np[bi, root_slots_list[bi]] = True

            allowed_t = torch.from_numpy(allowed_np).to(device)
            masked_logits = step_logits.float().masked_fill(~allowed_t, float("-inf"))
            step_temp = 0.0 if pred_pos in (0, 5, 11) else temp
            chosen, chosen_logp = _sample_from_masked_logits(masked_logits, step_temp, top_p)
            seq = torch.cat([seq, chosen.unsqueeze(1)], dim=1)
            logprobs_steps.append(chosen_logp)

            chosen_cpu = chosen.tolist()
            if pred_pos == 1:
                for bi, tok in enumerate(chosen_cpu):
                    m1_1_chosen[bi] = tok
                    mv = root_maps[bi].get(tok)
                    if mv is not None:
                        sim1[bi].push(mv)
                    else:
                        sim1_ok[bi] = False
            elif pred_pos in (2, 3):
                for bi, tok in enumerate(chosen_cpu):
                    if sim1_ok[bi] and tok < MOVE_VOCAB_SIZE:
                        _, mp = legal_slots_in_root_frame(sim1[bi], root_flipped[bi])
                        mv = mp.get(tok)
                        if mv is not None:
                            sim1[bi].push(mv)
                        else:
                            sim1_ok[bi] = False
                    else:
                        sim1_ok[bi] = False
            elif pred_pos == 6:
                for bi, tok in enumerate(chosen_cpu):
                    mv = root_maps[bi].get(tok)
                    if mv is not None:
                        sim2[bi].push(mv)
                    else:
                        sim2_ok[bi] = False
            elif pred_pos in (7, 8):
                for bi, tok in enumerate(chosen_cpu):
                    if sim2_ok[bi] and tok < MOVE_VOCAB_SIZE:
                        _, mp = legal_slots_in_root_frame(sim2[bi], root_flipped[bi])
                        mv = mp.get(tok)
                        if mv is not None:
                            sim2[bi].push(mv)
                        else:
                            sim2_ok[bi] = False
                    else:
                        sim2_ok[bi] = False

        if was_training:
            self.train()

        seq_cpu = seq.cpu().tolist()
        lp_cpu = torch.stack(logprobs_steps, dim=1).cpu().tolist()

        results: list[dict] = []
        for bi, b in enumerate(board_list):
            parsed = parse_trace_on_board(b, seq_cpu[bi])
            parsed["logprobs"] = [float(x) for x in lp_cpu[bi]]
            parsed["total_logprob"] = float(sum(lp_cpu[bi]))
            results.append(parsed)
        return results[0] if single else results

    def model_config(self, encoder_args: dict) -> dict:
        enc_cfg = {k: encoder_args.get(k, v) for k, v in CHESSFORMER_V2_DEFAULTS.items()}
        enc_cfg["arch"] = "chessformer_v2"
        return {
            "arch": "chessformer_r1",
            "encoder_args": enc_cfg,
            "dec_layers": self.dec_layers,
            "dec_width": self.dec_width,
            "dec_heads": self.dec_heads,
            "dec_mlp_mult": self.dec_mlp_mult,
            "dec_pair_dim": self.dec_pair_dim,
        }


# ---------------------------------------------------------------------------
# Checkpoint constructors & loaders
# ---------------------------------------------------------------------------


def from_pretrained_encoder(
    ckpt_path: Path | str,
    dec_layers: int = 3,
    dec_width: int | None = None,
    dec_heads: int | None = None,
    dec_mlp_mult: float = 2.0,
    dec_pair_dim: int = 32,
    map_location: str | torch.device = "cpu",
) -> tuple[ChessFormerR1, dict]:
    """Initialize `ChessFormerR1` from any pretrained `ChessFormerV2` `.safetensors` or `.pt` checkpoint."""
    enc_model, ckpt = load_checkpoint(ckpt_path, map_location=map_location)
    r1 = ChessFormerR1(
        encoder=enc_model,
        dec_layers=dec_layers,
        dec_width=dec_width,
        dec_heads=dec_heads,
        dec_mlp_mult=dec_mlp_mult,
        dec_pair_dim=dec_pair_dim,
    ).to(map_location)
    return r1, r1.model_config(ckpt["args"])


def from_args(args: dict) -> ChessFormerR1:
    """Reconstruct a `ChessFormerR1` model from its saved checkpoint `args` dict."""
    encoder = encoder_from_args(args["encoder_args"])
    return ChessFormerR1(
        encoder=encoder,
        dec_layers=args.get("dec_layers", 3),
        dec_width=args.get("dec_width", encoder.width),
        dec_heads=args.get("dec_heads", encoder.heads),
        dec_mlp_mult=args.get("dec_mlp_mult", 2.0),
        dec_pair_dim=args.get("dec_pair_dim", 32),
    )


def load_r1_checkpoint(
    path: Path | str, map_location: str | torch.device = "cpu"
) -> tuple[ChessFormerR1, dict]:
    """Load a saved `ChessFormerR1` `.pt` checkpoint."""
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    model = from_args(ckpt["args"]).to(map_location)
    model.load_state_dict(ckpt["state"])
    return model, ckpt


def save_r1_safetensors(model: ChessFormerR1, path: Path | str, pure_bf16: bool = False) -> int:
    """Save `ChessFormerR1` weights in safetensors format (bf16 trunk/fp32 heads or pure bf16)."""
    from safetensors.torch import save_file

    out_path = Path(path)
    tensors = {}
    fp32_prefixes = (
        "encoder.norm.",
        "encoder.pq.",
        "encoder.pk.",
        "encoder.policy_",
        "encoder.value_head.",
        "decoder.out_",
        "decoder.ctrl_head.",
    )
    for name, p in model.state_dict().items():
        if not pure_bf16 and name.startswith(fp32_prefixes):
            tensors[name] = p.detach().cpu().float().contiguous()
        else:
            tensors[name] = p.detach().cpu().to(torch.bfloat16).contiguous()
    save_file(tensors, str(out_path))
    return out_path.stat().st_size


__all__ = [
    "ChessFormerR1",
    "R1Decoder",
    "R1DecoderBlock",
    "TRACE_LEN",
    "PRED_LEN",
    "VOCAB_SIZE",
    "MOVE_VOCAB_SIZE",
    "NUM_SPECIAL_TOKENS",
    "TOK_BOS_THINK",
    "TOK_LINE1",
    "TOK_LINE2",
    "TOK_EVAL_0",
    "TOK_EVAL_1",
    "TOK_EVAL_2",
    "TOK_EVAL_3",
    "TOK_EVAL_4",
    "TOK_BACKTRACK",
    "TOK_CONFIRM",
    "TOK_COMMIT",
    "TOK_END_LINE",
    "TOK_EOS",
    "TOK_PAD",
    "decode_tokens_to_board",
    "encode_trace",
    "parse_trace_on_board",
    "build_trace_allowed_masks",
    "from_pretrained_encoder",
    "from_args",
    "load_r1_checkpoint",
    "save_r1_safetensors",
]
