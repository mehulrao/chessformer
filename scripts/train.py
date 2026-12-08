"""Train ChessFormer v2 with Qwen3 Gated Attention, DeepSeek mHC, Deep Loop Supervision,
KataGo Soft-Policy Aux Head, Online Teacher Distillation, Muon + AdamW, WSD/Cosine, and leak-free exclusion.

Example (ChessFormer-898K configuration, 898,102 params / 1.81 MB bf16):
  python scripts/train.py --out runs/chessformer-898k \
      --data data/train/pool --val data/train/val50k \
      --exclude-tokens data/puzzles/exclude_tokens_all.npy \
      --puzzles-csv data/puzzles/deepmind_puzzles_10k.csv \
      --width 128 --layers 4 --heads 8 --loops 4 --mlp-mult 2.0 \
      --conv-kernel 5 --attn-gate head --mhc-streams 1 \
      --loop-aux-weight 0.35 --loop-aux-decay 0.4 \
      --soft-policy-weight 0.5 --soft-policy-temp 3.0 \
      --batch 512 --grad-accum 2 --positions 180000000 --compile
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chessformer.encoding import legal_log_probs
from chessformer.geometry import HLGaussValueHead
from chessformer.model import (
    CHESSFORMER_V2_DEFAULTS,
    SoftPolicyAuxHead,
    from_args,
    load_checkpoint,
    save_safetensors,
)
from scripts.eval_puzzles import evaluate_puzzles, load_puzzles


def resolve_path(p: str) -> Path:
    path = Path(p)
    if path.is_absolute() or path.exists():
        return path
    return ROOT / path


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    if path.is_dir():
        return {file.stem: np.load(file) for file in sorted(path.glob("*.npy"))}
    data = np.load(path)
    return {key: data[key] for key in data.files}


def shard_paths(data: Path) -> tuple[list[Path], int]:
    if data.is_dir():
        manifest = json.loads((data / "manifest.json").read_text())
        return [data / shard["file"] for shard in manifest["shards"]], manifest["total"]
    return [data], 0


def pooled_shard_paths(data: str) -> tuple[list[Path], int]:
    paths, total = [], 0
    for part in data.split(","):
        part_paths, part_total = shard_paths(resolve_path(part))
        paths += part_paths
        total += part_total
    return paths, total


class CleanSource:
    """Deterministic resumable shard stream with background prefetch and exact puzzle-token exclusion."""

    def __init__(
        self,
        paths: list[Path],
        batch: int,
        device: torch.device,
        cursor: tuple[int, int, int],
        exclude_void: np.ndarray | None = None,
        seed_offset: int = 0,
    ) -> None:
        self.paths = paths
        self.batch = batch
        self.device = device
        self.cursor = tuple(cursor)
        self.exclude_void = exclude_void
        self.seed_offset = seed_offset
        self.excluded_total = 0
        self.stream = self.batches()

    def shard_order(self, epoch: int) -> list[int]:
        g = torch.Generator().manual_seed(epoch + self.seed_offset)
        return torch.randperm(len(self.paths), generator=g).tolist()

    def load_shard(self, epoch: int, position: int) -> dict[str, torch.Tensor]:
        shard_idx = self.shard_order(epoch)[position]
        raw = load_arrays(self.paths[shard_idx])
        if self.exclude_void is not None:
            tok_view = np.ascontiguousarray(raw["tokens"]).view(np.dtype((np.void, 66))).ravel()
            keep = ~np.isin(tok_view, self.exclude_void)
            dropped = int((~keep).sum())
            if dropped > 0:
                self.excluded_total += dropped
                raw = {k: v[keep] for k, v in raw.items()}
        arrays = {k: torch.from_numpy(v) for k, v in raw.items()}
        seed = 1 + epoch * 1_000_003 + shard_idx + self.seed_offset
        order = torch.randperm(len(arrays["tokens"]), generator=torch.Generator().manual_seed(seed))
        arrays["order"] = order
        return arrays

    def batches(self):
        epoch, position, start_batch = self.cursor
        count = len(self.paths)
        to_dev = lambda arrs: {k: v.to(self.device) for k, v in arrs.items()}
        current = to_dev(self.load_shard(epoch, position))
        while True:
            following = (epoch, position + 1) if position + 1 < count else (epoch + 1, 0)
            prefetch: dict = {}
            loader = threading.Thread(
                target=lambda: prefetch.update(arrays=self.load_shard(*following)),
                daemon=True,
            )
            loader.start()
            order = current["order"]
            for index in range(start_batch, len(order) // self.batch):
                idx = order[index * self.batch : (index + 1) * self.batch]
                self.cursor = (epoch, position, index + 1)
                yield {k: t[idx] for k, t in current.items() if k != "order"}
            loader.join()
            current, (epoch, position), start_batch = None, following, 0
            current = to_dev(prefetch["arrays"])
            self.cursor = (epoch, position, 0)


def lr_mult(step: int, total_steps: int, warmup: int, schedule: str, decay_frac: float) -> float:
    if step <= warmup:
        return step / max(1, warmup)
    if schedule == "cosine":
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    decay_start = int(total_steps * (1.0 - decay_frac))
    if step <= decay_start:
        return 1.0
    return max(0.0, (total_steps - step) / max(1, total_steps - decay_start))


def loop_step_weights(loops: int, aux_weight: float, aux_decay: float) -> list[float]:
    """Compute per-loop loss weights: exponentially ramped intermediate weights summing to `aux_weight`, final = 1.0."""
    if loops <= 1 or aux_weight <= 0.0:
        return [0.0] * max(0, loops - 1) + [1.0]
    raw = [aux_decay ** ((loops - 2) - r) for r in range(loops - 1)]
    norm = sum(raw)
    inter = [aux_weight * (w / norm) for w in raw]
    return inter + [1.0]


def compute_gt_policy_loss(
    pol_logits: torch.Tensor,
    legal: torch.Tensor,
    target: torch.Tensor,
    mode: str = "legal",
) -> torch.Tensor:
    pol_logits = pol_logits.float()
    if mode == "legal":
        log_p = legal_log_probs(pol_logits, legal)
        return -(target * log_p).sum(-1).mean()
    if mode == "full":
        log_all = F.log_softmax(pol_logits, dim=-1)
        gathered = log_all.gather(1, legal.clamp(min=0)).masked_fill(legal < 0, 0.0)
        return -(target * gathered).sum(-1).mean()
    log_p = legal_log_probs(pol_logits, legal)
    l_loss = -(target * log_p).sum(-1).mean()
    log_all = F.log_softmax(pol_logits, dim=-1)
    gathered = log_all.gather(1, legal.clamp(min=0)).masked_fill(legal < 0, 0.0)
    f_loss = -(target * gathered).sum(-1).mean()
    return l_loss + 0.15 * f_loss


def compute_policy_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    legal: torch.Tensor,
    temp: float = 1.5,
    mode: str = "legal",
) -> torch.Tensor:
    """Compute `T^2 * KL(softmax(z_t / T) || softmax(z_s / T))` over legal moves or all 4096 slots."""
    s = student_logits.float()
    t = teacher_logits.float()
    if mode == "legal":
        mask = legal >= 0
        idx = legal.clamp(min=0)
        t_g = t.gather(1, idx).masked_fill(~mask, float("-inf"))
        s_g = s.gather(1, idx).masked_fill(~mask, float("-inf"))
        t_log_p = torch.log_softmax(t_g / temp, dim=-1).masked_fill(~mask, 0.0)
        t_p = torch.softmax(t_g / temp, dim=-1).masked_fill(~mask, 0.0)
        s_log_p = torch.log_softmax(s_g / temp, dim=-1).masked_fill(~mask, 0.0)
        kl = (t_p * (t_log_p - s_log_p)).sum(dim=-1).mean()
    else:
        t_log_p = F.log_softmax(t / temp, dim=-1)
        t_p = torch.softmax(t / temp, dim=-1)
        s_log_p = F.log_softmax(s / temp, dim=-1)
        kl = (t_p * (t_log_p - s_log_p)).sum(dim=-1).mean()
    return (temp * temp) * kl


def compute_value_loss_with_kd(
    student_value_head: nn.Module,
    student_val_raw: torch.Tensor,
    gt_val: torch.Tensor,
    teacher_value_head: nn.Module | None = None,
    teacher_val_raw: torch.Tensor | None = None,
    distill_val_weight: float = 0.0,
) -> torch.Tensor:
    """Compute value loss, optionally blending teacher HL-Gauss KL or expected win probability."""
    s_is_hl = isinstance(student_value_head, HLGaussValueHead)
    if teacher_val_raw is None or distill_val_weight <= 0.0:
        if s_is_hl:
            return student_value_head.loss(student_val_raw, gt_val)
        return F.binary_cross_entropy_with_logits(student_val_raw.float(), gt_val)

    t_is_hl = isinstance(teacher_value_head, HLGaussValueHead)
    if s_is_hl and t_is_hl and student_value_head.bins == teacher_value_head.bins:
        gt_loss = student_value_head.loss(student_val_raw, gt_val)
        t_log_p = F.log_softmax(teacher_val_raw.float(), dim=-1)
        t_p = torch.softmax(teacher_val_raw.float(), dim=-1)
        s_log_p = F.log_softmax(student_val_raw.float(), dim=-1)
        kd_loss = (t_p * (t_log_p - s_log_p)).sum(dim=-1).mean()
        return (1.0 - distill_val_weight) * gt_loss + distill_val_weight * kd_loss

    if t_is_hl:
        t_probs = torch.softmax(teacher_val_raw.float(), dim=-1)
        t_wp = (t_probs * teacher_value_head.centers).sum(dim=-1).clamp(1e-6, 1.0 - 1e-6)
    else:
        t_wp = torch.sigmoid(teacher_val_raw.float()).clamp(1e-6, 1.0 - 1e-6)
    blended_target = (1.0 - distill_val_weight) * gt_val + distill_val_weight * t_wp
    if s_is_hl:
        return student_value_head.loss(student_val_raw, blended_target)
    return F.binary_cross_entropy_with_logits(student_val_raw.float(), blended_target)


def compute_soft_policy_loss(
    soft_head: SoftPolicyAuxHead,
    final_h: torch.Tensor,
    legal: torch.Tensor,
    raw_target: torch.Tensor,
    temp: float = 3.0,
) -> torch.Tensor:
    """KataGo soft-policy aux loss against `p^(1/T) / Z` over legal moves."""
    soft_t = raw_target.clamp(min=0.0).pow(1.0 / temp)
    soft_t = soft_t.masked_fill(legal < 0, 0.0)
    soft_t = soft_t / soft_t.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    soft_logits = soft_head(final_h)
    soft_log_p = legal_log_probs(soft_logits, legal)
    return -(soft_t * soft_log_p).sum(-1).mean()


def save_bf16_safetensors(model: nn.Module, path: Path) -> int:
    return save_safetensors(model, path, pure_bf16=False)


def save_pure_bf16_safetensors(model: nn.Module, path: Path) -> int:
    return save_safetensors(model, path, pure_bf16=True)


def split_optimizer_params(
    model: nn.Module,
    optimizer_name: str,
    attn_gate_mode: str,
    soft_head: SoftPolicyAuxHead | None = None,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split parameters cleanly into Muon (2D trunk Linear matrices) and AdamW (everything else)."""
    muon_params: list[nn.Parameter] = []
    adam_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_mhc = ".mhc_attn." in name or ".mhc_mlp." in name
        is_head_gate = ".attn_gate." in name and attn_gate_mode == "head"
        is_block_2d = (
            optimizer_name == "muon"
            and name.startswith(("stem.", "blocks.", "tail."))
            and p.ndim == 2
            and not name.endswith("rel_bias")
            and not is_mhc
            and not is_head_gate
        )
        if is_block_2d:
            muon_params.append(p)
        else:
            adam_params.append(p)
    if soft_head is not None:
        for p in soft_head.parameters():
            if p.requires_grad:
                adam_params.append(p)
    return muon_params, adam_params


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train ChessFormer v2")
    parser.add_argument("--out", required=True)
    parser.add_argument("--data", default="data/train/pool380m-shuf")
    parser.add_argument("--val", default="data/train/val50k")
    parser.add_argument("--val-extra", action="append", default=[])
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument(
        "--exclude-tokens",
        default="data/puzzles/exclude_tokens_all.npy",
        help="encoded [N, 66] uint8 array of puzzle positions to exclude ('' to disable)",
    )
    parser.add_argument("--puzzles-csv", default="data/puzzles/deepmind_puzzles_10k.csv")
    parser.add_argument("--puzzles-every", type=int, default=0)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--positions", type=int)
    parser.add_argument("--stop-positions", type=int)
    parser.add_argument("--minutes", type=float, default=600)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--muon-lr", type=float, default=0.02)
    parser.add_argument("--adam-lr", type=float, default=3e-3)
    parser.add_argument("--muon-wd", type=float, default=0.0)
    parser.add_argument("--adam-wd", type=float, default=0.0)
    parser.add_argument("--muon-adjust-lr", choices=["original", "match_rms_adamw", "none"], default="original")
    parser.add_argument("--schedule", choices=["wsd", "cosine"], default="wsd")
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--decay-frac", type=float, default=0.25)
    parser.add_argument("--value-weight", type=float, default=0.5)
    parser.add_argument("--policy-loss", choices=["legal", "full", "hybrid"], default="legal")
    parser.add_argument("--target-pow", type=float, default=1.0)
    parser.add_argument("--prune-floor", type=float, default=0.0)
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--fp8", action="store_true")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data-device", default="cpu")
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--state-minutes", type=float, default=5.0)
    parser.add_argument("--init", help="initialize weights from a .pt or .safetensors checkpoint")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start-shard", type=int, default=0)
    parser.add_argument("--seed-offset", type=int, default=0)

    # Architecture flags
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--mlp-mult", type=float, default=2.0)
    parser.add_argument("--loops", type=int, default=4)
    parser.add_argument("--stem-layers", type=int, default=0)
    parser.add_argument("--tail-layers", type=int, default=0)
    parser.add_argument("--no-gab", action="store_true")
    parser.add_argument("--no-learned-compress", action="store_true")
    parser.add_argument("--gab-compress", type=int, default=4)
    parser.add_argument("--gab-hidden", type=int, default=32)
    parser.add_argument("--gab-templates", type=int, default=16)
    parser.add_argument("--no-ray", action="store_true")
    parser.add_argument("--no-relpos", action="store_true")
    parser.add_argument("--no-vres", action="store_true")
    parser.add_argument("--conv-kernel", type=int, default=5)
    parser.add_argument("--policy-dim", type=int, default=32)
    parser.add_argument("--no-policy-sq-bias", action="store_true")
    parser.add_argument("--value-dim", type=int, default=8)
    parser.add_argument("--value-hidden", type=int, default=64)
    parser.add_argument("--value-bins", type=int, default=32)
    parser.add_argument("--attn-gate", choices=["none", "head", "full"], default="head")
    parser.add_argument("--mhc-streams", type=int, default=1)
    parser.add_argument("--mhc-sinkhorn-iters", type=int, default=4)
    parser.add_argument("--global-stem", type=int, default=0)

    # Deep Loop Supervision
    parser.add_argument("--loop-aux-weight", type=float, default=0.0)
    parser.add_argument("--loop-aux-decay", type=float, default=0.4)

    # Train-only KataGo Soft-Policy Aux Head
    parser.add_argument("--soft-policy-weight", type=float, default=0.0)
    parser.add_argument("--soft-policy-temp", type=float, default=3.0)

    # Online Teacher Distillation
    parser.add_argument("--teacher", default=None, help="path to frozen teacher checkpoint (.pt/.safetensors)")
    parser.add_argument("--distill-alpha", type=float, default=0.5)
    parser.add_argument("--distill-temp", type=float, default=1.5)
    parser.add_argument("--distill-val-weight", type=float, default=0.5)
    parser.add_argument("--distill-mode", choices=["legal", "full"], default="legal")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    init_model = None
    if args.init:
        init_model, init_meta = load_checkpoint(resolve_path(args.init), map_location="cpu")
        model_args = {k: init_meta["args"].get(k, v) for k, v in CHESSFORMER_V2_DEFAULTS.items()}
        model_args["arch"] = "chessformer_v2"
    else:
        model_args = {
            "arch": "chessformer_v2",
            "width": args.width,
            "layers": args.layers,
            "heads": args.heads,
            "mlp_mult": args.mlp_mult,
            "loops": args.loops,
            "stem_layers": args.stem_layers,
            "tail_layers": args.tail_layers,
            "use_gab": not args.no_gab,
            "learned_compress": not args.no_learned_compress,
            "gab_compress": args.gab_compress,
            "gab_hidden": args.gab_hidden,
            "gab_templates": args.gab_templates,
            "use_ray": not args.no_ray,
            "use_relpos": not args.no_relpos,
            "use_vres": not args.no_vres,
            "conv_kernel": args.conv_kernel,
            "policy_dim": args.policy_dim,
            "policy_sq_bias": not args.no_policy_sq_bias,
            "value_dim": args.value_dim,
            "value_hidden": args.value_hidden,
            "value_bins": args.value_bins,
            "attn_gate": args.attn_gate,
            "mhc_streams": args.mhc_streams,
            "mhc_sinkhorn_iters": args.mhc_sinkhorn_iters,
            "global_stem": args.global_stem,
        }
    save_args = vars(args) | model_args

    stop_requested = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop_requested.set())

    device = torch.device(args.device)
    paths, total = pooled_shard_paths(args.data)
    val_paths, _ = shard_paths(resolve_path(args.val))
    val_raw = load_arrays(val_paths[0])
    if args.val_limit > 0:
        val_raw = {k: v[: args.val_limit] for k, v in val_raw.items()}
    val = {k: torch.from_numpy(v) for k, v in val_raw.items()}

    extra_vals = {}
    for spec in args.val_extra:
        name, path = spec.split("=", 1)
        ev_raw = load_arrays(shard_paths(resolve_path(path))[0][0])
        if args.val_limit > 0:
            ev_raw = {k: v[: args.val_limit] for k, v in ev_raw.items()}
        extra_vals[name] = {k: torch.from_numpy(v) for k, v in ev_raw.items()}

    exclude_void = None
    if args.exclude_tokens:
        ex_arr = np.ascontiguousarray(np.load(resolve_path(args.exclude_tokens)))
        exclude_void = ex_arr.view(np.dtype((np.void, 66))).ravel()
        print(f"Leak-free exclusion active: {len(exclude_void):,} puzzle positions", flush=True)

    torch.manual_seed(args.seed)
    model = from_args(model_args).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    eff_layers = model_args["stem_layers"] + model_args["layers"] * model_args["loops"] + model_args["tail_layers"]
    print(
        f"ChessFormerV2 params={n_params:,} ({n_params / 1e6:.3f}M) eff_L={eff_layers} "
        f"gate={model_args['attn_gate']} mhc={model_args['mhc_streams']} gstem={model_args['global_stem']} "
        f"bf16≈{n_params * 2 / 1e6:.2f}MB train_pool={total:,}",
        flush=True,
    )

    soft_head: SoftPolicyAuxHead | None = None
    if args.soft_policy_weight > 0.0:
        soft_head = SoftPolicyAuxHead(
            model_args["width"],
            model_args["policy_dim"],
            policy_sq_bias=model_args["policy_sq_bias"],
        ).to(device)
        soft_params = sum(p.numel() for p in soft_head.parameters())
        print(
            f"KataGo SoftPolicyAuxHead active: weight={args.soft_policy_weight} temp={args.soft_policy_temp} "
            f"(train-only {soft_params:,} params, 0 inference bytes)",
            flush=True,
        )

    teacher: nn.Module | None = None
    run_teacher = None
    if args.teacher:
        teacher, teacher_meta = load_checkpoint(resolve_path(args.teacher), map_location=device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        t_params = sum(p.numel() for p in teacher.parameters())
        t_arch = teacher_meta["args"].get("arch", "chessformer_v2")

        def _run_teacher(tokens: torch.Tensor):
            return teacher.forward_train(tokens)

        run_teacher = torch.compile(_run_teacher) if args.compile else _run_teacher
        print(
            f"Online Teacher loaded: {args.teacher} (arch={t_arch}, params={t_params:,}, compiled={args.compile}) "
            f"alpha={args.distill_alpha} T={args.distill_temp} val_w={args.distill_val_weight} mode={args.distill_mode}",
            flush=True,
        )

    use_loop_aux = args.loop_aux_weight > 0.0 and model.loops > 1
    l_weights = loop_step_weights(model.loops, args.loop_aux_weight, args.loop_aux_decay)
    if use_loop_aux:
        print(f"Deep Loop Supervision active: weights={[round(w, 4) for w in l_weights]}", flush=True)

    if args.fp8:
        from torchao.float8 import convert_to_float8_training

        def _fp8_filter(mod: nn.Module, name: str) -> bool:
            if not isinstance(mod, nn.Linear):
                return False
            if not name.startswith(("stem.", "blocks.", "tail.")):
                return False
            if not any(name.endswith(s) for s in ("qkv", "proj", "up", "down", "gate")):
                return False
            return (mod.in_features % 16 == 0) and (mod.out_features % 16 == 0)

        convert_to_float8_training(model, module_filter_fn=_fp8_filter)

    muon_params, adam_params = split_optimizer_params(model, args.optimizer, model_args["attn_gate"], soft_head)
    all_train_params = list(model.parameters()) + (list(soft_head.parameters()) if soft_head is not None else [])

    optimizers: list[tuple[torch.optim.Optimizer, float]] = []
    if muon_params:
        adj = None if args.muon_adjust_lr == "none" else args.muon_adjust_lr
        opt_muon = torch.optim.Muon(
            muon_params,
            lr=args.muon_lr,
            weight_decay=args.muon_wd,
            momentum=0.95,
            nesterov=True,
            adjust_lr_fn=adj,
        )
        optimizers.append((opt_muon, args.muon_lr))
    opt_adam = torch.optim.AdamW(adam_params, lr=args.adam_lr, weight_decay=args.adam_wd, betas=(0.9, 0.95))
    optimizers.append((opt_adam, args.adam_lr))
    print(
        f"Optimizers: muon={sum(p.numel() for p in muon_params):,} params (lr={args.muon_lr}), "
        f"adamw={sum(p.numel() for p in adam_params):,} params (lr={args.adam_lr})",
        flush=True,
    )

    eff_batch = args.batch * args.grad_accum
    target_positions = args.positions if args.positions else int(args.epochs * total)
    total_steps = max(1, target_positions // eff_batch)
    last_step = min(total_steps, math.ceil(args.stop_positions / eff_batch)) if args.stop_positions else total_steps

    use_soft_head = soft_head is not None

    def _run_student(tokens: torch.Tensor):
        if use_soft_head:
            return model.forward_train_with_hidden(tokens, return_all_loops=use_loop_aux)
        return model.forward_train(tokens, return_all_loops=use_loop_aux), None

    run_student = torch.compile(_run_student) if args.compile else _run_student

    out = resolve_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.pt"
    (out / "STOP").unlink(missing_ok=True)

    start_step, elapsed, next_save = 0, 0.0, args.save_every
    cursor = (0, args.start_shard % len(paths), 0)
    if state_path.exists() and not args.fresh:
        saved = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["state"])
        if soft_head is not None and saved.get("soft_head") is not None:
            soft_head.load_state_dict(saved["soft_head"])
        for (opt, _), sd in zip(optimizers, saved["optimizers"]):
            opt.load_state_dict(sd)
        start_step = saved["step"]
        elapsed = saved["elapsed"]
        next_save = saved["next_save"]
        cursor = tuple(saved["cursor"])
        print(f"Resuming at step {start_step} ({start_step * eff_batch:,} positions)", flush=True)
    elif init_model is not None:
        model.load_state_dict(init_model.state_dict())
        print(f"Initialized weights from {args.init}", flush=True)

    log_path = out / "log.jsonl"
    kept = (
        [line for line in log_path.read_text().splitlines() if json.loads(line)["step"] <= start_step]
        if start_step and log_path.exists()
        else []
    )
    log_path.write_text("".join(line + "\n" for line in kept))
    log = log_path.open("a")

    puzzles_path = resolve_path(args.puzzles_csv) if args.puzzles_csv else None
    dm_rows = load_puzzles(puzzles_path) if puzzles_path is not None and puzzles_path.exists() else []

    def transform_targets(target: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        if args.prune_floor <= 0.0 and args.target_pow == 1.0:
            return target
        t = target.clone()
        if args.prune_floor > 0.0:
            thresh = t.max(dim=-1, keepdim=True).values * args.prune_floor
            t = t.masked_fill(t < thresh, 0.0)
        if args.target_pow != 1.0:
            t = t.clamp(min=0.0).pow(args.target_pow)
        t = t.masked_fill(legal < 0, 0.0)
        return t / t.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    def _step_loss(
        pol_logits: torch.Tensor,
        val_raw: torch.Tensor,
        legal: torch.Tensor,
        target: torch.Tensor,
        val_t: torch.Tensor,
        t_pol: torch.Tensor | None,
        t_val_raw: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sf_p_loss = compute_gt_policy_loss(pol_logits, legal, target, mode=args.policy_loss)
        if t_pol is not None and args.distill_alpha > 0.0:
            kd_p_loss = compute_policy_kd_loss(
                pol_logits, t_pol, legal, temp=args.distill_temp, mode=args.distill_mode
            )
            p_loss = (1.0 - args.distill_alpha) * sf_p_loss + args.distill_alpha * kd_p_loss
        else:
            p_loss = sf_p_loss

        t_vh = getattr(teacher, "value_head", None) if teacher is not None else None
        v_loss = compute_value_loss_with_kd(
            model.value_head,
            val_raw,
            val_t,
            teacher_value_head=t_vh,
            teacher_val_raw=t_val_raw,
            distill_val_weight=args.distill_val_weight if teacher is not None else 0.0,
        )
        return p_loss, v_loss

    def compute_train_loss(batch: dict[str, torch.Tensor]) -> torch.Tensor:
        tokens = batch["tokens"].to(device, non_blocking=True).long()
        legal = batch["legal"].to(device, non_blocking=True).long()
        raw_target = batch["target"].to(device, non_blocking=True).float()
        target = transform_targets(raw_target, legal)
        val_t = batch["value"].to(device, non_blocking=True).float()

        t_pol: torch.Tensor | None = None
        t_val_raw: torch.Tensor | None = None
        if run_teacher is not None:
            with torch.no_grad():
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16"):
                    tp, tv = run_teacher(tokens)
                t_pol = tp.float().detach()
                t_val_raw = tv.float().detach() if tv is not None else None

        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16"):
            student_out, final_h = run_student(tokens)

        if use_loop_aux:
            assert isinstance(student_out, list)
            total_loss = torch.zeros((), device=device, dtype=torch.float32)
            for (pol_r, val_r), w_r in zip(student_out, l_weights):
                if w_r <= 0.0:
                    continue
                p_r, v_r = _step_loss(pol_r, val_r, legal, target, val_t, t_pol, t_val_raw)
                total_loss = total_loss + w_r * (p_r + args.value_weight * v_r)
        else:
            assert isinstance(student_out, tuple)
            pol_logits, val_raw = student_out
            p_loss, v_loss = _step_loss(pol_logits, val_raw, legal, target, val_t, t_pol, t_val_raw)
            total_loss = p_loss + args.value_weight * v_loss

        if soft_head is not None:
            assert final_h is not None
            soft_loss = compute_soft_policy_loss(soft_head, final_h, legal, raw_target, temp=args.soft_policy_temp)
            total_loss = total_loss + args.soft_policy_weight * soft_loss

        return total_loss

    @torch.inference_mode()
    def evaluate_split(arrays: dict[str, torch.Tensor]) -> tuple[float, float, float]:
        model.eval()
        sums = torch.zeros(3, device=device)
        n = len(arrays["tokens"])
        for i in range(0, n, 2048):
            tokens = arrays["tokens"][i : i + 2048].to(device).long()
            legal = arrays["legal"][i : i + 2048].to(device).long()
            target = arrays["target"][i : i + 2048].to(device).float()
            val_t = arrays["value"][i : i + 2048].to(device).float()
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16"):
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
        model.train()
        return tuple((sums / n).tolist())

    def save_ckpt(name: str) -> None:
        torch.save({"args": save_args, "state": model.state_dict()}, out / name)

    def save_state(step: int) -> None:
        state = {
            "args": save_args,
            "state": model.state_dict(),
            "soft_head": soft_head.state_dict() if soft_head is not None else None,
            "optimizers": [opt.state_dict() for opt, _ in optimizers],
            "step": step,
            "cursor": source.cursor,
            "elapsed": elapsed + time.time() - started,
            "next_save": next_save,
        }
        torch.save(state, out / "state.pt.tmp")
        os.replace(out / "state.pt.tmp", state_path)

    def validate(step: int, run_puzzles: int = 0) -> None:
        ce, vbce, top1 = evaluate_split(val)
        mins = (elapsed + time.time() - started) / 60.0
        pos_seen = step * eff_batch
        rec = {
            "step": step,
            "positions_seen": pos_seen,
            "val_ce": round(ce, 5),
            "val_top1": round(top1, 5),
            "val_value_bce": round(vbce, 5),
            "minutes": round(mins, 2),
            "pos_s": round(pos_seen / max(1e-3, mins * 60.0)),
        }
        for name, arrays in extra_vals.items():
            ece, evbce, etop1 = evaluate_split(arrays)
            rec[f"{name}_ce"] = round(ece, 5)
            rec[f"{name}_top1"] = round(etop1, 5)
            rec[f"{name}_value_bce"] = round(evbce, 5)
        if run_puzzles and dm_rows:
            model.eval()
            pz = evaluate_puzzles(model, dm_rows[:run_puzzles], device, batch_size=512, precision=args.precision)
            model.train()
            rec[f"dm{run_puzzles}_solved"] = pz["solved"]
            if run_puzzles == len(dm_rows):
                rec["dm_bands"] = pz["bands"]
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    source = CleanSource(
        paths,
        args.batch,
        torch.device(args.data_device),
        cursor,
        exclude_void=exclude_void,
        seed_offset=args.seed_offset,
    )
    started = time.time()
    deadline = started + args.minutes * 60.0 - elapsed
    last_state = started
    step = start_step
    paused = False

    if init_model is not None and start_step == 0:
        validate(0)

    for step in range(start_step + 1, last_step + 1):
        mult = lr_mult(step, total_steps, args.warmup, args.schedule, args.decay_frac)
        for opt, base_lr in optimizers:
            for group in opt.param_groups:
                group["lr"] = base_lr * mult

        for opt, _ in optimizers:
            opt.zero_grad(set_to_none=True)

        for _ in range(args.grad_accum):
            loss = compute_train_loss(next(source.stream)) / args.grad_accum
            loss.backward()

        torch.nn.utils.clip_grad_norm_(all_train_params, 1.0)
        for opt, _ in optimizers:
            opt.step()

        is_final = step == last_step or time.time() > deadline
        if step % args.val_every == 0 or is_final:
            pz_n = 0
            if is_final and dm_rows:
                pz_n = len(dm_rows)
            elif args.puzzles_every and step % args.puzzles_every == 0:
                pz_n = 1000
            validate(step, run_puzzles=pz_n)
        if next_save and step * eff_batch >= next_save:
            save_ckpt(f"ckpt-{step * eff_batch}.pt")
            next_save += args.save_every
        if stop_requested.is_set() or (out / "STOP").exists():
            paused = True
            break
        if time.time() - last_state > args.state_minutes * 60.0:
            save_state(step)
            last_state = time.time()
        if time.time() > deadline:
            break

    save_state(step)
    if paused:
        print(f"Paused at step {step}; excluded {source.excluded_total} rows so far", flush=True)
        raise SystemExit(75)
    save_ckpt("model.pt")
    sf_size = save_bf16_safetensors(model, out / "model_bf16.safetensors")
    pure_size = save_pure_bf16_safetensors(model, out / "model_pure_bf16.safetensors")
    (out / "config.json").write_text(json.dumps(model_args | {"params": n_params, "size_bytes": pure_size}, indent=2) + "\n")
    print(
        f"Finished at step {step} ({step * eff_batch:,} pos), excluded={source.excluded_total}, "
        f"params={n_params:,} ({n_params / 1e6:.4f}M), "
        f"model_bf16.safetensors={sf_size / 1e6:.4f} MB ({sf_size:,} B), "
        f"model_pure_bf16.safetensors={pure_size / 1e6:.4f} MB ({pure_size:,} B)",
        flush=True,
    )


if __name__ == "__main__":
    main()
