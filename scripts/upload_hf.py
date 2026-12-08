"""Stage and publish ChessFormer weights + Model Card to Hugging Face Hub.

Repository layout created on Hugging Face (`mehulrao2/chessformer`):
  README.md                           <- docs/HF_MODEL_CARD.md
  assets/*.png                        <- editorial benchmark & architecture figures
  chessformer-898k/model.safetensors  <- ChessFormer-898K (898,102 params, 1.81 MB bf16)
  chessformer-898k/config.json        <- architecture & benchmark metadata
  chessformer-8.93m/model.safetensors <- ChessFormer-8.93M (8,929,998 params, 17.88 MB bf16)
  chessformer-8.93m/config.json       <- architecture & benchmark metadata

Examples:
  # Verify staged files without uploading:
  python scripts/upload_hf.py --dry-run \
      --ckpt-898k /path/to/chessformer_898k_bf16.safetensors \
      --ckpt-8.93m /path/to/chessformer_8.93m_bf16.safetensors

  # Publish both checkpoints after `hf auth login`:
  python scripts/upload_hf.py --repo mehulrao2/chessformer \
      --ckpt-898k /path/to/chessformer_898k_bf16.safetensors \
      --ckpt-8.93m /path/to/chessformer_8.93m_bf16.safetensors
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chessformer.model import (
    CHESSFORMER_V2_DEFAULTS,
    DEFAULT_HF_REPO,
    load_checkpoint,
    save_safetensors,
)


def _stage_variant(
    stage_root: Path,
    variant: str,
    ckpt_path: Path,
    repo_id: str,
    pure_bf16: bool = True,
) -> dict:
    """Validate a checkpoint and stage `chessformer-<variant>/model.safetensors` + `config.json`."""
    subfolder = f"chessformer-{variant}"
    default_cfg_path = ROOT / "weights" / f"chessformer_{variant}_config.json"
    cfg_override = default_cfg_path if (ckpt_path.suffix == ".safetensors" and default_cfg_path.exists()) else None

    model, meta = load_checkpoint(ckpt_path, map_location="cpu", config_path=cfg_override)
    n_params = sum(p.numel() for p in model.parameters())

    if default_cfg_path.exists():
        cfg = json.loads(default_cfg_path.read_text())
    else:
        cfg = {k: meta["args"].get(k, v) for k, v in CHESSFORMER_V2_DEFAULTS.items()}
    cfg["arch"] = "chessformer_v2"
    cfg["params"] = n_params
    cfg["hf_repo"] = repo_id
    cfg["hf_subfolder"] = subfolder

    var_dir = stage_root / subfolder
    var_dir.mkdir(parents=True, exist_ok=True)
    out_sf = var_dir / "model.safetensors"
    out_cfg = var_dir / "config.json"

    if ckpt_path.suffix == ".safetensors" and pure_bf16:
        shutil.copy2(ckpt_path, out_sf)
        size_bytes = out_sf.stat().st_size
    else:
        size_bytes = save_safetensors(model, out_sf, pure_bf16=pure_bf16)

    cfg["size_bytes"] = size_bytes
    out_cfg.write_text(json.dumps(cfg, indent=2) + "\n")

    # Roundtrip verification on CPU before uploading
    reloaded, _ = load_checkpoint(out_sf, map_location="cpu", config_path=out_cfg)
    reloaded_params = sum(p.numel() for p in reloaded.parameters())
    assert reloaded_params == n_params, f"Param mismatch after staging {variant}: {reloaded_params} != {n_params}"

    return {
        "variant": variant,
        "subfolder": subfolder,
        "params": n_params,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / 1e6, 3),
        "weights": str(out_sf.relative_to(stage_root)),
        "config": str(out_cfg.relative_to(stage_root)),
    }


def stage_release(
    stage_root: Path,
    repo_id: str,
    ckpt_898k: Path | None,
    ckpt_898k_grpo: Path | None,
    ckpt_893m: Path | None,
    card_path: Path,
    pure_bf16: bool = True,
) -> list[dict]:
    """Populate `stage_root` with Model Card, assets, and validated model folders."""
    stage_root.mkdir(parents=True, exist_ok=True)
    if card_path.exists():
        card_text = card_path.read_text().replace("mehulrao2/chessformer", repo_id)
        (stage_root / "README.md").write_text(card_text)

    assets_src = ROOT / "assets"
    if assets_src.is_dir():
        assets_dst = stage_root / "assets"
        assets_dst.mkdir(parents=True, exist_ok=True)
        for png in sorted(assets_src.glob("*.png")):
            shutil.copy2(png, assets_dst / png.name)

    staged: list[dict] = []
    if ckpt_898k is not None:
        staged.append(_stage_variant(stage_root, "898k", ckpt_898k, repo_id, pure_bf16=pure_bf16))
    if ckpt_898k_grpo is not None:
        staged.append(_stage_variant(stage_root, "898k-grpo", ckpt_898k_grpo, repo_id, pure_bf16=pure_bf16))
    if ckpt_893m is not None:
        staged.append(_stage_variant(stage_root, "8.93m", ckpt_893m, repo_id, pure_bf16=pure_bf16))
    if not staged:
        raise ValueError("Provide at least one checkpoint via --ckpt-898k, --ckpt-898k-grpo, and/or --ckpt-8.93m.")
    return staged


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage and upload ChessFormer models to Hugging Face Hub.")
    parser.add_argument("--repo", default=DEFAULT_HF_REPO, help=f"Hugging Face repo ID (default: {DEFAULT_HF_REPO})")
    parser.add_argument(
        "--ckpt-898k",
        "--ckpt-1m",
        dest="ckpt_898k",
        default=None,
        help="path to ChessFormer-898K .safetensors or .pt checkpoint",
    )
    parser.add_argument(
        "--ckpt-898k-grpo",
        dest="ckpt_898k_grpo",
        default=None,
        help="optional path to ChessFormer-898K-KD + Regret-GRPO .safetensors or .pt checkpoint",
    )
    parser.add_argument(
        "--ckpt-8.93m",
        "--ckpt-9m",
        dest="ckpt_893m",
        default=None,
        help="path to ChessFormer-8.93M .safetensors or .pt checkpoint",
    )
    parser.add_argument("--card", default=str(ROOT / "docs" / "HF_MODEL_CARD.md"), help="Model Card markdown path")
    parser.add_argument("--private", action="store_true", help="create private HF repo if it does not exist")
    parser.add_argument("--dry-run", action="store_true", help="stage and verify files locally without uploading")
    parser.add_argument("--stage-dir", default=None, help="optional persistent staging directory (default: temp dir)")
    args = parser.parse_args()

    ckpt_898k = Path(args.ckpt_898k).expanduser().resolve() if args.ckpt_898k else None
    ckpt_898k_grpo = Path(args.ckpt_898k_grpo).expanduser().resolve() if args.ckpt_898k_grpo else None
    ckpt_893m = Path(args.ckpt_893m).expanduser().resolve() if args.ckpt_893m else None
    card_path = Path(args.card).expanduser().resolve()

    def _run(stage_root: Path) -> None:
        staged = stage_release(
            stage_root=stage_root,
            repo_id=args.repo,
            ckpt_898k=ckpt_898k,
            ckpt_898k_grpo=ckpt_898k_grpo,
            ckpt_893m=ckpt_893m,
            card_path=card_path,
        )
        summary = {"repo": args.repo, "dry_run": args.dry_run, "staged": staged}
        print(json.dumps(summary, indent=2))
        if args.dry_run:
            print("\nDry run complete — files validated locally (nothing uploaded).")
            return

        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.repo, repo_type="model", private=args.private, exist_ok=True)
        api.upload_folder(
            repo_id=args.repo,
            repo_type="model",
            folder_path=str(stage_root),
            commit_message="Upload ChessFormer v0.2 weights (898K-KD 80.05%, 898K-GRPO 2227 Elo, 8.93M)",
        )
        print(f"\nPublished to https://huggingface.co/{args.repo}")

    if args.stage_dir:
        _run(Path(args.stage_dir).expanduser().resolve())
    else:
        with tempfile.TemporaryDirectory(prefix="chessformer_hf_") as td:
            _run(Path(td))


if __name__ == "__main__":
    main()
