"""ChessFormer v2: recurrent geometry-aware transformer for searchless and MCTS chess.

Architecture highlights:
1. Exact 64-token board sequence (castling & en passant broadcast-fused into all 64 squares).
2. Zero-parameter `RayGeometry` providing exact dynamic clear rays, 1-blocker own/opp X-rays & pins,
   direct piece attacks, and per-square tactical counts to both attention logits and policy logits.
3. Looped recurrent core with per-step FiLM (AdaLN), step embeddings, input-anchor residual gating,
   per-step `W_ray[r]`, and optional Deep Loop Supervision (`return_all_loops=True`).
4. Local 8x8 depthwise 2D convolution inside SwiGLU (e.g., 5x5 covering all 8 knight jumps + king moves).
5. Compact GAB (learned board compression over a shared 64x64 template bank) + 2D Relative Position Bias
   + ResFormer Value Residuals.
6. Qwen3 G1 Gated Attention (`attn_gate`: `"none"`, `"head"`, or `"full"`) applied after SDPA.
7. Optional DeepSeek mHC (`mhc_streams > 1`) with float32 log-domain Sinkhorn-Knopp projection onto the
   Birkhoff polytope.
8. FP32 enriched bilinear policy head (Q*K^T + from/to urgency + RayPolicyBias) and HL-Gauss value head,
   plus an isolated train-only KataGo `SoftPolicyAuxHead` (0 inference parameters / 0 saved bytes).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from chessformer.geometry import (
    CHESSFORMER_DEFAULTS,
    NUM_RAY_CHANNELS,
    NUM_SQ_TACTICAL,
    CompactGAB,
    HLGaussValueHead,
    RayGeometry,
    ScalarValueHead,
)


def sinkhorn_knopp(logits: torch.Tensor, iters: int) -> torch.Tensor:
    """Project `[..., n, n]` logits onto the Birkhoff polytope (doubly stochastic) in fp32.

    - For `n == 2`, uses the exact analytic Sinkhorn fixed point.
    - For `n > 2`, uses log-domain Sinkhorn-Knopp for overflow/underflow immunity.
    """
    log_m = logits.float()
    if log_m.shape[-1] == 2:
        d = 0.5 * (log_m[..., 0, 0] + log_m[..., 1, 1] - log_m[..., 0, 1] - log_m[..., 1, 0])
        p = torch.sigmoid(d)
        q = 1.0 - p
        return torch.stack([torch.stack([p, q], dim=-1), torch.stack([q, p], dim=-1)], dim=-2)
    for _ in range(iters):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    return torch.exp(log_m)


class MHCMix(nn.Module):
    """DeepSeek Manifold-Constrained Hyper-Connections (mHC) mixer around a sublayer."""

    def __init__(
        self,
        width: int,
        n_streams: int,
        sinkhorn_iters: int = 4,
        num_steps: int = 1,
    ) -> None:
        super().__init__()
        self.width = width
        self.n_streams = n_streams
        self.sinkhorn_iters = sinkhorn_iters
        self.num_steps = num_steps

        self.norm = nn.RMSNorm(width)
        self.to_pre = nn.Linear(width, n_streams, bias=False)
        self.to_post = nn.Linear(width, n_streams, bias=False)
        self.to_res = nn.Linear(width, n_streams * n_streams, bias=False)
        nn.init.zeros_(self.to_pre.weight)
        nn.init.zeros_(self.to_post.weight)
        nn.init.zeros_(self.to_res.weight)

        # Per-loop-step biases: uniform pre (1/n), unit post (2*sigmoid(0)=1), near-identity M (3*I_n)
        self.pre_bias = nn.Parameter(torch.zeros(num_steps, n_streams))
        self.post_bias = nn.Parameter(torch.zeros(num_steps, n_streams))
        res_eye = 3.0 * torch.eye(n_streams, dtype=torch.float32)
        self.res_bias = nn.Parameter(res_eye.unsqueeze(0).repeat(num_steps, 1, 1))

    def prepare(
        self, X: torch.Tensor, step_idx: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute sublayer input `x_in [B, T, D]`, doubly stochastic `M [B, T, n, n]`, and `post [B, T, n]`."""
        B, T, n, _ = X.shape
        x_bar = self.norm(X.mean(dim=2))
        pre = F.softmax((self.to_pre(x_bar) + self.pre_bias[step_idx]).float(), dim=-1).to(X.dtype)
        post = (2.0 * torch.sigmoid((self.to_post(x_bar) + self.post_bias[step_idx]).float())).to(X.dtype)
        res_logits = self.to_res(x_bar).view(B, T, n, n) + self.res_bias[step_idx]
        M = sinkhorn_knopp(res_logits, self.sinkhorn_iters).to(X.dtype)
        x_in = torch.einsum("btn,btnd->btd", pre, X)
        return x_in, M, post

    def combine(
        self,
        X: torch.Tensor,
        M: torch.Tensor,
        post: torch.Tensor,
        delta: torch.Tensor,
    ) -> torch.Tensor:
        """Mix residual streams via doubly stochastic `M` and scatter sublayer `delta` via `post`."""
        return torch.einsum("btij,btjd->btid", M, X) + post.unsqueeze(-1) * delta.unsqueeze(2)


class GlobalBoardStem(nn.Module):
    """Lc0 BT4-style bottlenecked global board stem added to initial 64 square tokens."""

    def __init__(self, width: int, hidden: int, sq_channels: int = 8) -> None:
        super().__init__()
        self.hidden = hidden
        self.sq_channels = sq_channels
        self.fc1 = nn.Linear(64 * 12, hidden)
        self.fc2 = nn.Linear(hidden, 64 * sq_channels)
        self.out = nn.Linear(sq_channels, width)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("piece_ids", torch.arange(1, 13, dtype=torch.long), persistent=False)

    def forward(self, pieces: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """`pieces`: int64 `[B, 64]` (0=empty, 1..12=pieces) -> `[B, 64, width]`."""
        B = pieces.shape[0]
        planes = (pieces.unsqueeze(-1) == self.piece_ids).to(dtype).reshape(B, 64 * 12)
        h = F.silu(self.fc1(planes))
        sq = self.fc2(h).view(B, 64, self.sq_channels)
        return self.out(sq)


class SoftPolicyAuxHead(nn.Module):
    """Train-only KataGo-style soft-policy auxiliary head (0 inference params / 0 saved bytes).

    Keep this module OUTSIDE `ChessFormerV2` so it never enters `model.state_dict()` or
    exported checkpoints.
    """

    def __init__(self, width: int, policy_dim: int = 32, policy_sq_bias: bool = True) -> None:
        super().__init__()
        self.policy_dim = policy_dim
        self.pq = nn.Linear(width, policy_dim)
        self.pk = nn.Linear(width, policy_dim)
        self.from_bias = nn.Linear(width, 1) if policy_sq_bias else None
        self.to_bias = nn.Linear(width, 1) if policy_sq_bias else None
        if self.from_bias is not None:
            nn.init.zeros_(self.from_bias.weight)
            nn.init.zeros_(self.from_bias.bias)
            nn.init.zeros_(self.to_bias.weight)
            nn.init.zeros_(self.to_bias.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """`h`: fp32 `[B, 64, width]` -> soft policy logits fp32 `[B, 4096]`."""
        h = h.float()
        pol = (self.pq(h) @ self.pk(h).transpose(1, 2)) * (self.policy_dim ** -0.5)
        if self.from_bias is not None:
            pol = pol + self.from_bias(h) + self.to_bias(h).transpose(1, 2)
        return pol.flatten(1)


class ChessBlockV2(nn.Module):
    """ChessFormer v2 block with Qwen3 G1 Gated Attention, 5x5 DWConv, and optional DeepSeek mHC."""

    def __init__(
        self,
        width: int,
        heads: int,
        mlp_mult: float = 2.0,
        gab_compress: int = 4,
        gab_hidden: int = 32,
        gab_templates: int = 16,
        use_gab: bool = True,
        learned_compress: bool = True,
        use_ray: bool = True,
        use_relpos: bool = True,
        use_vres: bool = True,
        conv_kernel: int = 0,
        num_steps: int = 1,
        attn_gate: str = "none",
        mhc_streams: int = 1,
        mhc_sinkhorn_iters: int = 4,
    ) -> None:
        super().__init__()
        if attn_gate not in ("none", "head", "full"):
            raise ValueError(f"attn_gate must be 'none', 'head', or 'full', got {attn_gate!r}")
        if mhc_streams < 1:
            raise ValueError(f"mhc_streams must be >= 1, got {mhc_streams}")

        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.num_steps = num_steps
        self.attn_gate_mode = attn_gate
        self.mhc_streams = mhc_streams

        self.n1 = nn.RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.qn = nn.RMSNorm(self.head_dim)
        self.kn = nn.RMSNorm(self.head_dim)
        if attn_gate == "head":
            self.attn_gate: nn.Linear | None = nn.Linear(width, heads, bias=True)
            nn.init.zeros_(self.attn_gate.weight)
            nn.init.constant_(self.attn_gate.bias, 2.0)
        elif attn_gate == "full":
            self.attn_gate = nn.Linear(width, width, bias=True)
            nn.init.zeros_(self.attn_gate.weight)
            nn.init.constant_(self.attn_gate.bias, 2.0)
        else:
            self.attn_gate = None

        self.proj = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.proj.weight)

        self.gab = (
            CompactGAB(
                width,
                heads,
                gab_compress,
                gab_hidden,
                gab_templates,
                ray_mod=use_ray,
                learned_compress=learned_compress,
            )
            if use_gab
            else None
        )
        self.rel_bias = nn.Parameter(torch.zeros(heads, 225)) if use_relpos else None
        self.ray_weight = nn.Parameter(torch.zeros(num_steps, heads, NUM_RAY_CHANNELS)) if use_ray else None
        self.v_lam = nn.Parameter(torch.full((num_steps, 1, heads, 1, 1), -2.2)) if use_vres else None

        self.n2 = nn.RMSNorm(width)
        hid = max(16, int(round(mlp_mult * width / 16)) * 16)
        self.up = nn.Linear(width, 2 * hid, bias=False)
        self.down = nn.Linear(hid, width, bias=False)
        nn.init.zeros_(self.down.weight)

        self.dwconv = (
            nn.Conv2d(hid, hid, kernel_size=conv_kernel, padding=conv_kernel // 2, groups=hid)
            if conv_kernel > 0
            else None
        )
        if self.dwconv is not None:
            nn.init.normal_(self.dwconv.weight, std=0.02)
            nn.init.zeros_(self.dwconv.bias)

        if num_steps > 1:
            self.step_scale1 = nn.Parameter(torch.zeros(num_steps, 1, 1, width))
            self.step_shift1 = nn.Parameter(torch.zeros(num_steps, 1, 1, width))
            self.step_scale2 = nn.Parameter(torch.zeros(num_steps, 1, 1, width))
            self.step_shift2 = nn.Parameter(torch.zeros(num_steps, 1, 1, width))
        else:
            self.step_scale1 = None

        if mhc_streams > 1:
            self.mhc_attn: MHCMix | None = MHCMix(width, mhc_streams, mhc_sinkhorn_iters, num_steps)
            self.mhc_mlp: MHCMix | None = MHCMix(width, mhc_streams, mhc_sinkhorn_iters, num_steps)
        else:
            self.mhc_attn = None
            self.mhc_mlp = None

    def _attn_branch(
        self,
        x: torch.Tensor,
        template_bank: nn.Linear | None,
        ray_flat: torch.Tensor | None,
        rel_index: torch.Tensor | None,
        v0: torch.Tensor | None,
        step_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        y = self.n1(x)
        if self.step_scale1 is not None:
            y = y * (1.0 + self.step_scale1[step_idx]) + self.step_shift1[step_idx]

        qkv = self.qkv(y).view(B, T, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = self.qn(qkv[0]), self.kn(qkv[1]), qkv[2]
        if v0 is None:
            v0 = v
        elif self.v_lam is not None:
            lam = torch.sigmoid(self.v_lam[step_idx]).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        bias: torch.Tensor | None = None
        delta_ray: torch.Tensor | None = None
        if self.gab is not None and template_bank is not None:
            bias, delta_ray = self.gab(y, template_bank)
        if self.rel_bias is not None and rel_index is not None:
            rb = self.rel_bias[:, rel_index].unsqueeze(0)
            bias = rb if bias is None else bias + rb
        if self.ray_weight is not None and ray_flat is not None:
            rw = self.ray_weight[step_idx].unsqueeze(0)
            if delta_ray is not None:
                rw = rw + delta_ray
                ray_b = torch.bmm(rw.to(ray_flat.dtype), ray_flat).view(B, self.heads, 64, 64)
            else:
                ray_b = torch.matmul(rw.to(ray_flat.dtype), ray_flat).view(B, self.heads, 64, 64)
            bias = ray_b if bias is None else bias + ray_b

        attn_mask = None if bias is None else bias.to(q.dtype)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

        # Qwen3 G1 Gated Attention applied right after SDPA before output projection
        if self.attn_gate is not None:
            if self.attn_gate_mode == "head":
                gate = torch.sigmoid(self.attn_gate(y)).transpose(1, 2).unsqueeze(-1).to(a.dtype)
                a = a * gate
                out = a.transpose(1, 2).reshape(B, T, D)
            else:  # "full"
                out = a.transpose(1, 2).reshape(B, T, D)
                out = out * torch.sigmoid(self.attn_gate(y)).to(out.dtype)
        else:
            out = a.transpose(1, 2).reshape(B, T, D)

        return self.proj(out), v0

    def _mlp_branch(self, x: torch.Tensor, step_idx: int) -> torch.Tensor:
        B = x.shape[0]
        z = self.n2(x)
        if self.step_scale1 is not None:
            z = z * (1.0 + self.step_scale2[step_idx]) + self.step_shift2[step_idx]
        g, u = self.up(z).chunk(2, dim=-1)
        act = F.silu(g) * u
        if self.dwconv is not None:
            act2d = act.transpose(1, 2).reshape(B, -1, 8, 8)
            act = act + self.dwconv(act2d).reshape(B, -1, 64).transpose(1, 2)
        return self.down(act)

    def forward(
        self,
        x: torch.Tensor,
        template_bank: nn.Linear | None,
        ray_flat: torch.Tensor | None,
        rel_index: torch.Tensor | None,
        v0: torch.Tensor | None,
        step_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mhc_attn is None:
            delta_a, v0 = self._attn_branch(x, template_bank, ray_flat, rel_index, v0, step_idx)
            x = x + delta_a
            x = x + self._mlp_branch(x, step_idx)
            return x, v0

        x_in, M_a, post_a = self.mhc_attn.prepare(x, step_idx)
        delta_a, v0 = self._attn_branch(x_in, template_bank, ray_flat, rel_index, v0, step_idx)
        x = self.mhc_attn.combine(x, M_a, post_a, delta_a)

        assert self.mhc_mlp is not None
        x_in2, M_m, post_m = self.mhc_mlp.prepare(x, step_idx)
        delta_m = self._mlp_branch(x_in2, step_idx)
        x = self.mhc_mlp.combine(x, M_m, post_m, delta_m)
        return x, v0


CHESSFORMER_V2_DEFAULTS = {
    **CHESSFORMER_DEFAULTS,
    "arch": "chessformer_v2",
    "attn_gate": "none",  # "none", "head", or "full"
    "mhc_streams": 1,  # 1 = standard residual, >1 = DeepSeek mHC
    "mhc_sinkhorn_iters": 4,
    "global_stem": 0,  # >0 = Lc0 BT4 bottlenecked global board stem
}


class ChessFormerV2(nn.Module):
    """ChessFormer v2: recurrent geometry-aware transformer with Qwen3 G1 gate & optional mHC."""

    arch = "chessformer_v2"

    def __init__(
        self,
        width: int = 128,
        layers: int = 4,
        heads: int = 8,
        mlp_mult: float = 2.0,
        loops: int = 4,
        stem_layers: int = 0,
        tail_layers: int = 0,
        use_gab: bool = True,
        learned_compress: bool = True,
        gab_compress: int = 4,
        gab_hidden: int = 32,
        gab_templates: int = 16,
        use_ray: bool = True,
        use_relpos: bool = True,
        use_vres: bool = True,
        conv_kernel: int = 5,
        policy_dim: int = 32,
        policy_sq_bias: bool = True,
        value_dim: int = 8,
        value_hidden: int = 64,
        value_bins: int = 32,
        attn_gate: str = "head",
        mhc_streams: int = 1,
        mhc_sinkhorn_iters: int = 4,
        global_stem: int = 0,
    ) -> None:
        super().__init__()
        if mhc_streams < 1:
            raise ValueError(f"mhc_streams must be >= 1, got {mhc_streams}")

        self.width = width
        self.layers = layers
        self.heads = heads
        self.loops = loops
        self.use_ray = use_ray
        self.use_relpos = use_relpos
        self.policy_dim = policy_dim
        self.value_bins = value_bins
        self.attn_gate = attn_gate
        self.mhc_streams = mhc_streams
        self.mhc_sinkhorn_iters = mhc_sinkhorn_iters
        self.global_stem_dim = global_stem

        # Input embeddings (all std=0.02 so piece/pos/castle/ep start balanced)
        self.piece = nn.Embedding(13, width)
        self.castle = nn.Embedding(16, width)
        self.ep = nn.Embedding(9, width)
        self.square = nn.Parameter(torch.randn(64, width) * 0.02)
        for emb in (self.piece, self.castle, self.ep):
            nn.init.normal_(emb.weight, std=0.02)

        # Deterministic chess geometry (persistent=False: 0 params, 0 bytes on disk)
        self.geom = RayGeometry() if (use_ray or use_relpos) else None
        self.tact_proj = nn.Linear(NUM_SQ_TACTICAL, width, bias=False) if use_ray else None
        if self.tact_proj is not None:
            nn.init.normal_(self.tact_proj.weight, std=0.02)

        # Optional Lc0 BT4 bottlenecked global board stem
        self.global_stem = GlobalBoardStem(width, global_stem) if global_stem > 0 else None

        # Multi-stream mHC expansion & collapse parameters
        if mhc_streams > 1:
            self.stream_init: nn.Parameter | None = nn.Parameter(torch.randn(1, 1, mhc_streams, width) * 0.01)
            self.stream_out: nn.Parameter | None = nn.Parameter(torch.zeros(mhc_streams))
        else:
            self.stream_init = None
            self.stream_out = None

        # Shared GAB template bank
        if use_gab:
            self.templates = nn.Linear(gab_templates, 64 * 64)
            nn.init.normal_(self.templates.weight, std=0.02)
            nn.init.zeros_(self.templates.bias)
        else:
            self.templates = None

        block_kw = dict(
            width=width,
            heads=heads,
            mlp_mult=mlp_mult,
            gab_compress=gab_compress,
            gab_hidden=gab_hidden,
            gab_templates=gab_templates,
            use_gab=use_gab,
            learned_compress=learned_compress,
            use_ray=use_ray,
            use_relpos=use_relpos,
            use_vres=use_vres,
            conv_kernel=conv_kernel,
            attn_gate=attn_gate,
            mhc_streams=mhc_streams,
            mhc_sinkhorn_iters=mhc_sinkhorn_iters,
        )
        self.stem = nn.ModuleList([ChessBlockV2(**block_kw, num_steps=1) for _ in range(stem_layers)])
        self.blocks = nn.ModuleList([ChessBlockV2(**block_kw, num_steps=loops) for _ in range(layers)])
        self.tail = nn.ModuleList([ChessBlockV2(**block_kw, num_steps=1) for _ in range(tail_layers)])

        if loops > 1:
            self.loop_step_emb = nn.Parameter(torch.zeros(loops, 1, 1, width))
            self.loop_x0_gate = nn.Parameter(torch.full((loops, 1, 1, width), -2.0))
        else:
            self.loop_step_emb = None
            self.loop_x0_gate = None

        # Output heads — always computed in fp32
        self.norm = nn.RMSNorm(width)
        self.pq = nn.Linear(width, policy_dim)
        self.pk = nn.Linear(width, policy_dim)
        self.policy_from_bias = nn.Linear(width, 1) if policy_sq_bias else None
        self.policy_to_bias = nn.Linear(width, 1) if policy_sq_bias else None
        if self.policy_from_bias is not None:
            nn.init.zeros_(self.policy_from_bias.weight)
            nn.init.zeros_(self.policy_from_bias.bias)
            nn.init.zeros_(self.policy_to_bias.weight)
            nn.init.zeros_(self.policy_to_bias.bias)
        self.policy_ray_bias = nn.Parameter(torch.zeros(NUM_RAY_CHANNELS)) if use_ray else None

        if value_bins > 1:
            self.value_head: nn.Module = HLGaussValueHead(width, value_dim, value_hidden, value_bins)
        else:
            self.value_head = ScalarValueHead(width, value_dim, value_hidden)

    def _collapse_streams(self, state: torch.Tensor) -> torch.Tensor:
        if self.stream_out is None:
            return state
        w = F.softmax(self.stream_out.float(), dim=0).to(state.dtype)
        return torch.einsum("n,btnd->btd", w, state)

    def _run_tail_and_collapse(
        self,
        state: torch.Tensor,
        v0: torch.Tensor | None,
        ray_flat: torch.Tensor | None,
        rel_index: torch.Tensor | None,
    ) -> torch.Tensor:
        x_out = state
        v_out = v0
        for blk in self.tail:
            x_out, v_out = blk(x_out, self.templates, ray_flat, rel_index, v_out, 0)
        return self._collapse_streams(x_out)

    def _trunk_states(
        self, tokens: torch.Tensor, return_all_loops: bool = False
    ) -> tuple[torch.Tensor | list[torch.Tensor], torch.Tensor | None]:
        """Run 64-square trunk; returns collapsed `[B, 64, D]` (or list per loop) and `ray_rel`."""
        pieces = tokens[:, :64]
        x = self.piece(pieces) + self.square.unsqueeze(0)
        x = x + (self.castle(tokens[:, 64]) + self.ep(tokens[:, 65])).unsqueeze(1)

        ray_rel: torch.Tensor | None = None
        ray_flat: torch.Tensor | None = None
        rel_index: torch.Tensor | None = None
        if self.geom is not None:
            if self.use_relpos:
                rel_index = self.geom.rel_index
            if self.use_ray:
                ray_rel, sq_tact = self.geom(pieces, x.dtype)
                x = x + self.tact_proj(sq_tact)
                ray_flat = ray_rel.flatten(2)

        if self.global_stem is not None:
            x = x + self.global_stem(pieces, x.dtype)

        x0 = x
        if self.stream_init is not None:
            state = x0.unsqueeze(2) + self.stream_init.to(x0.dtype)
        else:
            state = x0

        v0: torch.Tensor | None = None
        for blk in self.stem:
            state, v0 = blk(state, self.templates, ray_flat, rel_index, v0, 0)

        loop_xs: list[torch.Tensor] = []
        for r in range(self.loops):
            if self.loop_step_emb is not None:
                if self.stream_init is not None:
                    if r > 0:
                        state = state + torch.sigmoid(self.loop_x0_gate[r]).unsqueeze(2).to(state.dtype) * x0.unsqueeze(2)
                    state = state + self.loop_step_emb[r].unsqueeze(2).to(state.dtype)
                else:
                    if r > 0:
                        state = state + torch.sigmoid(self.loop_x0_gate[r]).to(state.dtype) * x0
                    state = state + self.loop_step_emb[r].to(state.dtype)
            for blk in self.blocks:
                state, v0 = blk(state, self.templates, ray_flat, rel_index, v0, r)
            if return_all_loops:
                loop_xs.append(self._run_tail_and_collapse(state, v0, ray_flat, rel_index))

        if return_all_loops:
            return loop_xs, ray_rel
        return self._run_tail_and_collapse(state, v0, ray_flat, rel_index), ray_rel

    def _heads_with_hidden(
        self, x: torch.Tensor, ray_rel: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Always run policy & value heads in fp32; returns `(pol_flat, val_raw, final_h_fp32)`."""
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            h = self.norm(x.float())
            pol = (self.pq(h) @ self.pk(h).transpose(1, 2)) * (self.policy_dim ** -0.5)
            if self.policy_from_bias is not None:
                pol = pol + self.policy_from_bias(h) + self.policy_to_bias(h).transpose(1, 2)
            if self.policy_ray_bias is not None and ray_rel is not None:
                pol = pol + torch.einsum("bkij,k->bij", ray_rel.float(), self.policy_ray_bias.float())
            pol_flat = pol.flatten(1)
            if isinstance(self.value_head, HLGaussValueHead):
                val_raw = self.value_head.forward_bins(h)
            else:
                val_raw = self.value_head(h)
        return pol_flat, val_raw, h

    def _heads(
        self, x: torch.Tensor, ray_rel: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pol_flat, val_raw, _ = self._heads_with_hidden(x, ray_rel)
        return pol_flat, val_raw

    def forward_train(
        self, tokens: torch.Tensor, return_all_loops: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]]:
        """Return `(pol, val_raw)` or, when `return_all_loops=True`, a list of `(pol_r, val_r)` per loop."""
        states, ray_rel = self._trunk_states(tokens, return_all_loops=return_all_loops)
        if return_all_loops:
            assert isinstance(states, list)
            return [self._heads(x_r, ray_rel) for x_r in states]
        assert isinstance(states, torch.Tensor)
        return self._heads(states, ray_rel)

    def forward_train_with_hidden(
        self, tokens: torch.Tensor, return_all_loops: bool = False
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]],
        torch.Tensor,
    ]:
        """Return `(outputs, final_h_fp32)` so train-only aux heads can attach without entering `state_dict`."""
        states, ray_rel = self._trunk_states(tokens, return_all_loops=return_all_loops)
        if return_all_loops:
            assert isinstance(states, list)
            outs: list[tuple[torch.Tensor, torch.Tensor]] = []
            final_h: torch.Tensor | None = None
            last_idx = len(states) - 1
            for idx, x_r in enumerate(states):
                if idx == last_idx:
                    pol_r, val_r, final_h = self._heads_with_hidden(x_r, ray_rel)
                else:
                    pol_r, val_r = self._heads(x_r, ray_rel)
                outs.append((pol_r, val_r))
            assert final_h is not None
            return outs, final_h
        assert isinstance(states, torch.Tensor)
        pol_flat, val_raw, final_h = self._heads_with_hidden(states, ray_rel)
        return (pol_flat, val_raw), final_h

    def forward_both(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Inference interface returning `(policy_logits fp32 [B, 4096], value_logit fp32 [B])`."""
        out = self.forward_train(tokens, return_all_loops=False)
        assert isinstance(out, tuple)
        pol_flat, val_raw = out
        if isinstance(self.value_head, HLGaussValueHead):
            val_logit = self.value_head.bins_to_logit(val_raw)
        else:
            val_logit = val_raw
        return pol_flat, val_logit

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.forward_both(tokens)[0]


def from_args(args: dict) -> ChessFormerV2:
    """Construct a `ChessFormerV2` instance from a config or checkpoint `args` dictionary."""
    kw = {k: args.get(k, v) for k, v in CHESSFORMER_V2_DEFAULTS.items() if k != "arch"}
    return ChessFormerV2(**kw)


def save_safetensors(model: nn.Module, path: Path | str, pure_bf16: bool = True) -> int:
    """Save model weights in safetensors format (`pure_bf16=True` or bf16 trunk + fp32 heads)."""
    from safetensors.torch import save_file

    out_path = Path(path)
    fp32_prefixes = ("norm.", "pq.", "pk.", "policy_", "value_head.")
    tensors = {}
    for name, p in model.state_dict().items():
        if not pure_bf16 and name.startswith(fp32_prefixes):
            tensors[name] = p.detach().cpu().float().contiguous()
        else:
            tensors[name] = p.detach().cpu().to(torch.bfloat16).contiguous()
    save_file(tensors, str(out_path))
    return out_path.stat().st_size


DEFAULT_HF_REPO = "mehulrao2/chessformer"
DEFAULT_VARIANT = "898k"
_VARIANT_ALIASES = {
    "898k": "898k",
    "1m": "898k",
    "898k-grpo": "898k-grpo",
    "898k_grpo": "898k-grpo",
    "grpo": "898k-grpo",
    "8.93m": "8.93m",
    "9m": "8.93m",
}
_REPO_WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"


def _normalize_variant(variant: str) -> str:
    v = variant.strip().lower()
    for prefix in ("chessformer-", "chessformer_"):
        if v.startswith(prefix):
            v = v[len(prefix) :]
    return _VARIANT_ALIASES.get(v, v)


def _hf_subfolder(variant: str) -> str:
    return f"chessformer-{_normalize_variant(variant)}"


def _resolve_safetensors_config(sf_path: Path) -> Path:
    """Locate the architecture JSON config accompanying a `.safetensors` weight file."""
    stem = sf_path.stem
    base_stem = re.sub(r"(_pure_bf16|_bf16|_fp16|_fp32)$", "", stem)
    candidates = [
        sf_path.with_suffix(".json"),
        sf_path.parent / f"{stem}_config.json",
        sf_path.parent / f"{base_stem}_config.json",
        sf_path.parent / f"{base_stem}.json",
        sf_path.parent / "config.json",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    tried = ", ".join(c.name for c in candidates)
    raise FileNotFoundError(
        f"No config JSON found alongside {sf_path}. Looked for: {tried}"
    )


def _resolve_checkpoint_file(path: Path) -> Path:
    """Resolve a file or directory path to a concrete `.safetensors` or `.pt` checkpoint file."""
    if path.is_file():
        return path
    if path.is_dir():
        model_pt = path / "model.pt"
        if model_pt.exists():
            return model_pt
        for preferred in ("model.safetensors", "model_pure_bf16.safetensors", "model_bf16.safetensors"):
            cand = path / preferred
            if cand.exists():
                return cand
        sf_files = sorted(path.glob("*.safetensors"))
        if sf_files:
            return sf_files[0]
        pt_files = sorted(path.glob("*.pt"))
        if pt_files:
            return pt_files[0]
        raise FileNotFoundError(f"No .safetensors or .pt checkpoint found in directory: {path}")
    raise FileNotFoundError(f"Checkpoint path does not exist: {path}")


def resolve_hf_weights(
    repo_id: str = DEFAULT_HF_REPO,
    variant: str = DEFAULT_VARIANT,
    cache_dir: str | Path | None = None,
    local_weights_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Return local `(weights_path, config_path)` for a ChessFormer variant.

    Checks `local_weights_dir` (defaulting to `<repo>/weights`) for
    `chessformer_<variant>_bf16.safetensors` before downloading
    `chessformer-<variant>/model.safetensors` and `chessformer-<variant>/config.json`
    from Hugging Face Hub.
    """
    var = _normalize_variant(variant)
    subfolder = _hf_subfolder(var)
    w_dir = Path(local_weights_dir) if local_weights_dir is not None else _REPO_WEIGHTS_DIR
    local_sf = w_dir / f"chessformer_{var}_bf16.safetensors"
    local_cfg = w_dir / f"chessformer_{var}_config.json"
    if local_sf.exists():
        cfg = local_cfg if local_cfg.exists() else _resolve_safetensors_config(local_sf)
        return local_sf, cfg

    from huggingface_hub import hf_hub_download

    cache_str = str(cache_dir) if cache_dir is not None else None
    weights_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=f"{subfolder}/model.safetensors",
            cache_dir=cache_str,
        )
    )
    config_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=f"{subfolder}/config.json",
            cache_dir=cache_str,
        )
    )
    return weights_path, config_path


def load_checkpoint_from_hf(
    repo_id: str = DEFAULT_HF_REPO,
    variant: str = DEFAULT_VARIANT,
    map_location: str | torch.device = "cpu",
    dtype: torch.dtype | None = torch.float32,
    cache_dir: str | Path | None = None,
    local_weights_dir: str | Path | None = None,
) -> tuple[ChessFormerV2, dict]:
    """Load `(ChessFormerV2, metadata)` from local `weights/` or Hugging Face Hub."""
    weights_path, config_path = resolve_hf_weights(
        repo_id=repo_id,
        variant=variant,
        cache_dir=cache_dir,
        local_weights_dir=local_weights_dir,
    )
    model, meta = load_checkpoint(
        weights_path,
        map_location=map_location,
        dtype=dtype,
        config_path=config_path,
    )
    meta["hf_repo"] = repo_id
    meta["variant"] = _normalize_variant(variant)
    meta["hf_subfolder"] = _hf_subfolder(variant)
    return model, meta


def load_from_hf(
    repo_id: str = DEFAULT_HF_REPO,
    variant: str = DEFAULT_VARIANT,
    map_location: str | torch.device = "cpu",
    dtype: torch.dtype | None = torch.float32,
    cache_dir: str | Path | None = None,
    local_weights_dir: str | Path | None = None,
) -> ChessFormerV2:
    """Download (if needed) and load a pretrained ChessFormer model from Hugging Face Hub.

    Checks `weights/chessformer_<variant>_bf16.safetensors` locally first; otherwise downloads
    `chessformer-<variant>/model.safetensors` and `chessformer-<variant>/config.json` from `repo_id`.
    """
    model, _ = load_checkpoint_from_hf(
        repo_id=repo_id,
        variant=variant,
        map_location=map_location,
        dtype=dtype,
        cache_dir=cache_dir,
        local_weights_dir=local_weights_dir,
    )
    return model


def _parse_hf_uri(uri: str) -> tuple[str, str]:
    """Parse `hf://<user>/<repo>/<variant>` (or `hf://<user>/<repo>` defaulting to `898k`)."""
    body = uri[len("hf://") :].strip("/")
    parts = body.split("/")
    if len(parts) < 2:
        raise ValueError(f"Invalid Hugging Face URI {uri!r}; expected 'hf://<user>/<repo>[/<variant>]'")
    repo_id = f"{parts[0]}/{parts[1]}"
    variant = parts[2] if len(parts) >= 3 else DEFAULT_VARIANT
    return repo_id, variant


def load_checkpoint(
    path: Path | str,
    map_location: str | torch.device = "cpu",
    dtype: torch.dtype | None = torch.float32,
    config_path: Path | str | None = None,
) -> tuple[ChessFormerV2, dict]:
    """Load a `ChessFormerV2` checkpoint and its metadata dictionary.

    Seamlessly accepts:
      1. A `.safetensors` file (reads `config_path` or sibling `<stem>_config.json` / `config.json`).
      2. A `.pt` checkpoint dict `{"args": ..., "state": ...}`.
      3. A directory containing `model.pt` or `*.safetensors`.
      4. A Hugging Face URI `hf://<user>/<repo>/<variant>` (e.g. `hf://mehulrao2/chessformer/898k`).

    Weights are upcast to `dtype` (default `torch.float32`, required for FP32 policy/value heads
    and CPU execution; GPU callers may still wrap inference in `torch.amp.autocast(..., dtype=torch.bfloat16)`).
    """
    if isinstance(path, str) and path.startswith("hf://"):
        repo_id, variant = _parse_hf_uri(path)
        return load_checkpoint_from_hf(repo_id=repo_id, variant=variant, map_location=map_location, dtype=dtype)

    resolved = _resolve_checkpoint_file(Path(path))

    if resolved.suffix == ".safetensors":
        from safetensors.torch import load_file

        cfg_path = Path(config_path) if config_path is not None else _resolve_safetensors_config(resolved)
        cfg = json.loads(cfg_path.read_text())
        raw_state = load_file(str(resolved), device="cpu")
        if dtype is not None:
            state = {
                k: (v.to(dtype) if v.is_floating_point() else v)
                for k, v in raw_state.items()
            }
        else:
            state = raw_state
        model = from_args(cfg)
        model.load_state_dict(state, strict=True)
        model = model.to(map_location)
        meta = {"args": cfg, "config_path": str(cfg_path), "weights_path": str(resolved)}
        return model, meta

    ckpt = torch.load(resolved, map_location="cpu", weights_only=False)
    args = ckpt["args"]
    raw_state = ckpt["state"]
    if dtype is not None:
        state = {
            k: (v.to(dtype) if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
            for k, v in raw_state.items()
        }
    else:
        state = raw_state
    model = from_args(args)
    model.load_state_dict(state, strict=True)
    model = model.to(map_location)
    return model, ckpt


def load_model(
    path: Path | str,
    map_location: str | torch.device = "cpu",
    dtype: torch.dtype | None = torch.float32,
    config_path: Path | str | None = None,
) -> ChessFormerV2:
    """Load a `ChessFormerV2` model from `.safetensors`, `.pt`, a directory, or `hf://<repo>/<variant>`."""
    model, _ = load_checkpoint(path, map_location=map_location, dtype=dtype, config_path=config_path)
    return model
