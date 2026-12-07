"""Chess-specific geometric primitives, attention bias modules, and value heads for ChessFormer.

Contains:
- `RayGeometry`: zero-parameter exact dynamic chess line-of-sight, 1-blocker X-ray/pin/skewer,
  direct piece attacks, and per-square tactical counts computed from the 64 piece tokens via a
  single static batched matmul (`persistent=False` buffers, 0 bytes saved on disk).
- `CompactGAB`: learned-compression board-conditioned dynamic attention bias over a shared
  64x64 template bank with optional per-position RayBias modulation.
- `HLGaussValueHead`: categorical HL-Gauss distributional value head over win probability [0, 1]
  (Farebrother et al., ICML 2024).
- `ScalarValueHead`: compact flat spatial scalar value head.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_RAY_CHANNELS = 12
NUM_SQ_TACTICAL = 6


def _build_chess_geometry() -> dict[str, torch.Tensor]:
    """Build deterministic 8x8 chessboard geometry buffers (never saved in checkpoints)."""
    ortho = torch.zeros(64, 64, dtype=torch.float32)
    diag = torch.zeros(64, 64, dtype=torch.float32)
    knight = torch.zeros(64, 64, dtype=torch.float32)
    king = torch.zeros(64, 64, dtype=torch.float32)
    pawn_own = torch.zeros(64, 64, dtype=torch.float32)
    pawn_opp = torch.zeros(64, 64, dtype=torch.float32)
    between = torch.zeros(64, 64 * 64, dtype=torch.float32)
    rel_index = torch.zeros(64, 64, dtype=torch.long)

    for i in range(64):
        ri, fi = divmod(i, 8)
        for j in range(64):
            rj, fj = divmod(j, 8)
            dr, df = rj - ri, fj - fi
            rel_index[i, j] = (dr + 7) * 15 + (df + 7)
            if i == j:
                continue
            adr, adf = abs(dr), abs(df)
            if dr == 0 or df == 0:
                ortho[i, j] = 1.0
                sr = 0 if dr == 0 else (1 if dr > 0 else -1)
                sf = 0 if df == 0 else (1 if df > 0 else -1)
                r, f = ri + sr, fi + sf
                while (r, f) != (rj, fj):
                    between[r * 8 + f, i * 64 + j] = 1.0
                    r += sr
                    f += sf
            elif adr == adf:
                diag[i, j] = 1.0
                sr = 1 if dr > 0 else -1
                sf = 1 if df > 0 else -1
                r, f = ri + sr, fi + sf
                while (r, f) != (rj, fj):
                    between[r * 8 + f, i * 64 + j] = 1.0
                    r += sr
                    f += sf
            if (adr == 1 and adf == 2) or (adr == 2 and adf == 1):
                knight[i, j] = 1.0
            if max(adr, adf) == 1:
                king[i, j] = 1.0
            if dr == 1 and adf == 1:
                pawn_own[i, j] = 1.0
            if dr == -1 and adf == 1:
                pawn_opp[i, j] = 1.0

    return {
        "ortho_mask": ortho,
        "diag_mask": diag,
        "knight_mask": knight,
        "king_mask": king,
        "pawn_own_mask": pawn_own,
        "pawn_opp_mask": pawn_opp,
        "between": between,
        "rel_index": rel_index,
    }


class RayGeometry(nn.Module):
    """Exact dynamic chess line-of-sight, X-ray, and piece-attack relation tensors via pure tensor ops."""

    def __init__(self) -> None:
        super().__init__()
        for name, tensor in _build_chess_geometry().items():
            self.register_buffer(name, tensor, persistent=False)

    def forward(self, pieces: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute dynamic geometric relations from `pieces: int64 [B, 64]`.

        Returns:
            ray_rel: `[B, 12, 64, 64]` in `dtype` (clear ortho/diag, 1-blocker own/opp X-rays,
                direct own/opp attacks and transposes, active own/opp slider X-rays)
            sq_tact: `[B, 64, 6]` in `dtype` (scaled per-square attack, mobility, and X-ray counts)
        """
        B = pieces.shape[0]
        own_occ = ((pieces >= 1) & (pieces <= 6)).to(dtype)
        opp_occ = (pieces >= 7).to(dtype)

        # Single batched matmul computes exact own & opp piece counts strictly between every square pair (i, j)
        occ_both = torch.stack([own_occ, opp_occ], dim=1)  # [B, 2, 64]
        between = self.between.to(dtype)  # [64, 4096]
        counts = torch.matmul(occ_both, between).view(B, 2, 64, 64)
        own_b, opp_b = counts[:, 0], counts[:, 1]
        tot_b = own_b + opp_b

        no_b = (tot_b < 0.5).to(dtype)
        one_own = ((own_b > 0.5) & (own_b < 1.5) & (opp_b < 0.5)).to(dtype)
        one_opp = ((opp_b > 0.5) & (opp_b < 1.5) & (own_b < 0.5)).to(dtype)

        ortho = self.ortho_mask.to(dtype)
        diag = self.diag_mask.to(dtype)
        clear_ortho = ortho * no_b
        clear_diag = diag * no_b
        xray_own_ortho = ortho * one_own
        xray_opp_ortho = ortho * one_opp
        xray_own_diag = diag * one_own
        xray_opp_diag = diag * one_opp

        # Active piece attack & 1-blocker X-ray maps (exact match to chess attack rules)
        own_rq = ((pieces == 4) | (pieces == 5)).to(dtype).unsqueeze(2)
        opp_rq = ((pieces == 10) | (pieces == 11)).to(dtype).unsqueeze(2)
        own_bq = ((pieces == 3) | (pieces == 5)).to(dtype).unsqueeze(2)
        opp_bq = ((pieces == 9) | (pieces == 11)).to(dtype).unsqueeze(2)
        own_n = (pieces == 2).to(dtype).unsqueeze(2)
        opp_n = (pieces == 8).to(dtype).unsqueeze(2)
        own_p = (pieces == 1).to(dtype).unsqueeze(2)
        opp_p = (pieces == 7).to(dtype).unsqueeze(2)
        own_k = (pieces == 6).to(dtype).unsqueeze(2)
        opp_k = (pieces == 12).to(dtype).unsqueeze(2)

        knight = self.knight_mask.to(dtype)
        king = self.king_mask.to(dtype)
        pawn_own = self.pawn_own_mask.to(dtype)
        pawn_opp = self.pawn_opp_mask.to(dtype)

        own_att = (
            own_rq * clear_ortho
            + own_bq * clear_diag
            + own_n * knight
            + own_k * king
            + own_p * pawn_own
        ).clamp(max=1.0)
        opp_att = (
            opp_rq * clear_ortho
            + opp_bq * clear_diag
            + opp_n * knight
            + opp_k * king
            + opp_p * pawn_opp
        ).clamp(max=1.0)

        one_ortho = xray_own_ortho + xray_opp_ortho
        one_diag = xray_own_diag + xray_opp_diag
        own_xray = (own_rq * one_ortho + own_bq * one_diag).clamp(max=1.0)
        opp_xray = (opp_rq * one_ortho + opp_bq * one_diag).clamp(max=1.0)

        ray_rel = torch.stack(
            [
                clear_ortho,
                clear_diag,
                xray_own_ortho,
                xray_opp_ortho,
                xray_own_diag,
                xray_opp_diag,
                own_att,
                opp_att,
                own_att.transpose(1, 2),
                opp_att.transpose(1, 2),
                own_xray,
                opp_xray,
            ],
            dim=1,
        )  # [B, 12, 64, 64]

        # Per-square tactical counts: attackers/defenders, piece mobility, X-ray pressure
        sq_tact = torch.stack(
            [
                own_att.sum(dim=1),
                opp_att.sum(dim=1),
                own_att.sum(dim=2),
                opp_att.sum(dim=2),
                own_xray.sum(dim=1),
                opp_xray.sum(dim=1),
            ],
            dim=-1,
        ) * 0.25  # [B, 64, 6]
        return ray_rel, sq_tact


class CompactGAB(nn.Module):
    """Board-conditioned attention bias (learned compression + shared template bank + optional RayBias modulation)."""

    def __init__(
        self,
        width: int,
        heads: int,
        compress: int,
        hidden: int,
        templates: int,
        ray_mod: bool = False,
        learned_compress: bool = True,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.templates = templates
        self.compress_dim = compress
        self.compress = nn.Linear(width, compress, bias=False) if learned_compress else None
        self.fc1 = nn.Linear(64 * compress, hidden)
        self.norm1 = nn.RMSNorm(hidden)
        self.fc2 = nn.Linear(hidden, heads * templates)
        self.norm2 = nn.RMSNorm(templates)
        self.ray_mod = nn.Linear(hidden, heads * NUM_RAY_CHANNELS) if ray_mod else None
        if self.ray_mod is not None:
            nn.init.zeros_(self.ray_mod.weight)
            nn.init.zeros_(self.ray_mod.bias)

    def forward(
        self,
        y: torch.Tensor,
        template_bank: nn.Linear,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B = y.shape[0]
        if self.compress is not None:
            z = self.compress(y).reshape(B, -1)
        else:
            z = y.reshape(B, 64, self.compress_dim, -1).mean(-1).reshape(B, -1)
        h = self.norm1(F.silu(self.fc1(z)))
        m = self.norm2(F.silu(self.fc2(h)).view(B, self.heads, self.templates))
        bias = template_bank(m).view(B, self.heads, 64, 64)
        delta_ray = self.ray_mod(h).view(B, self.heads, NUM_RAY_CHANNELS) if self.ray_mod is not None else None
        return bias, delta_ray


class HLGaussValueHead(nn.Module):
    """Categorical HL-Gauss value head over win probability [0, 1] (Farebrother et al., ICML 2024).

    During training, `forward_bins` returns `[B, bins]` for HL-Gauss cross-entropy loss.
    At inference (`forward` / `forward_both`), returns the scalar expected win-probability logit `[B]`.
    """

    def __init__(self, width: int, value_dim: int = 8, value_hidden: int = 64, bins: int = 32) -> None:
        super().__init__()
        self.bins = bins
        self.v1 = nn.Linear(width, value_dim)
        self.v2 = nn.Linear(64 * value_dim, value_hidden)
        self.v3 = nn.Linear(value_hidden, bins)
        centers = (torch.arange(bins, dtype=torch.float32) + 0.5) / bins
        edges = torch.linspace(0.0, 1.0, bins + 1, dtype=torch.float32)
        self.register_buffer("centers", centers, persistent=False)
        self.register_buffer("edges", edges, persistent=False)
        self.sigma = 0.75 / bins

    def forward_bins(self, h: torch.Tensor) -> torch.Tensor:
        B = h.shape[0]
        v = F.gelu(self.v2(F.gelu(self.v1(h)).reshape(B, -1)))
        return self.v3(v)

    def bins_to_logit(self, bin_logits: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(bin_logits.float(), dim=-1)
        wp = (probs * self.centers).sum(dim=-1).clamp(1e-6, 1.0 - 1e-6)
        return torch.log(wp / (1.0 - wp))

    def loss(self, bin_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Exact HL-Gauss cross-entropy against continuous win-probability targets in [0, 1]."""
        y = target.float().unsqueeze(-1)  # [B, 1]
        cdf = 0.5 * (1.0 + torch.erf((self.edges.unsqueeze(0) - y) / (math.sqrt(2.0) * self.sigma)))
        probs = (cdf[:, 1:] - cdf[:, :-1]).clamp(min=0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        log_p = F.log_softmax(bin_logits.float(), dim=-1)
        return -(probs * log_p).sum(dim=-1).mean()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.bins_to_logit(self.forward_bins(h))


class ScalarValueHead(nn.Module):
    """Compact flat spatial value head returning a scalar win-probability logit `[B]`."""

    def __init__(self, width: int, value_dim: int = 8, value_hidden: int = 64) -> None:
        super().__init__()
        self.v1 = nn.Linear(width, value_dim)
        self.v2 = nn.Linear(64 * value_dim, value_hidden)
        self.v3 = nn.Linear(value_hidden, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B = h.shape[0]
        v = F.gelu(self.v2(F.gelu(self.v1(h)).reshape(B, -1)))
        return self.v3(v).squeeze(-1)


CHESSFORMER_DEFAULTS = {
    "arch": "chessformer",
    "width": 128,
    "layers": 5,
    "heads": 8,
    "mlp_mult": 2.0,
    "loops": 1,
    "stem_layers": 0,
    "tail_layers": 0,
    "use_gab": True,
    "learned_compress": True,
    "gab_compress": 4,
    "gab_hidden": 32,
    "gab_templates": 16,
    "use_ray": True,
    "use_relpos": True,
    "use_vres": True,
    "conv_kernel": 0,
    "policy_dim": 32,
    "policy_sq_bias": True,
    "value_dim": 8,
    "value_hidden": 64,
    "value_bins": 32,  # 1 = scalar BCE, >1 = HL-Gauss categorical
}
