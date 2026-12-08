"""Comprehensive CPU test suite for the standalone `chessformer` repository.

Always runs on CPU only:
    CUDA_VISIBLE_DEVICES="" python tests/test_chessformer.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path
from unittest import mock

import chess
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chessformer import (
    ChessFormerV2,
    MHCMix,
    RayGeometry,
    SoftPolicyAuxHead,
    encode_board,
    legal_slots,
    load_checkpoint,
    load_from_hf,
    load_model,
    oriented,
    save_safetensors,
    sinkhorn_knopp,
)
from chessformer.reasoner import (
    TRACE_LEN,
    VOCAB_SIZE,
    ChessFormerR1,
    encode_trace,
    parse_trace_on_board,
)
from scripts.play import create_server
from scripts.train import (
    compute_gt_policy_loss,
    compute_soft_policy_loss,
    compute_value_loss_with_kd,
    loop_step_weights,
)

DIVERSE_FENS = [
    chess.STARTING_FEN,
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 4",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1",
    "r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 w - - 4 8",
    "r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 b - - 4 8",
    "4r1k1/1p3ppp/p1n5/3pP3/3P1P2/P1P2N2/1P4PP/R4RK1 w - - 0 20",
    "2r3k1/5ppp/p3p3/1p1n4/3P4/P3PN2/1P3PPP/2R3K1 b - - 0 24",
    "r1b2rk1/pp1nqppp/2pbpn2/8/2BP4/2N1PN2/PPQ2PPP/R1B2RK1 w - - 2 10",
    "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R b KQkq - 0 5",
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 8",
    "6k1/5ppp/8/8/3Q4/8/5PPP/4R1K1 b - - 0 30",
]

# Optional paths via environment variables for pretrained parity & full puzzle checks
_ref_ckpt_env = os.environ.get("CHESSFORMER_REF_CKPT_DIR", "")
_ref_puzzles_env = os.environ.get("CHESSFORMER_PUZZLES_CSV", "")
REF_CHAMP_DIR = Path(_ref_ckpt_env) if _ref_ckpt_env else None
REF_DM10K_CSV = Path(_ref_puzzles_env) if _ref_puzzles_env else None


def _http_json(url: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=15) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def test_ray_geometry_exact_vs_python_chess() -> None:
    print("[1/8] Verifying RayGeometry exact 0-mismatch parity against python-chess...")
    geom = RayGeometry()
    assert sum(p.numel() for p in geom.parameters()) == 0
    assert len(geom.state_dict()) == 0, "RayGeometry must have zero persistent state_dict entries"

    toks = torch.from_numpy(np.stack([encode_board(chess.Board(f)) for f in DIVERSE_FENS], axis=0)).long()
    ray_rel, sq_tact = geom(toks[:, :64], torch.float32)
    assert ray_rel.shape == (len(DIVERSE_FENS), 12, 64, 64)
    assert sq_tact.shape == (len(DIVERSE_FENS), 64, 6)

    mismatches = 0
    for bi, fen in enumerate(DIVERSE_FENS):
        canon_board, _ = oriented(chess.Board(fen))
        own_att_exp = np.zeros((64, 64), dtype=np.float32)
        opp_att_exp = np.zeros((64, 64), dtype=np.float32)
        for sq, piece in canon_board.piece_map().items():
            for tgt in canon_board.attacks(sq):
                if piece.color == chess.WHITE:
                    own_att_exp[sq, tgt] = 1.0
                else:
                    opp_att_exp[sq, tgt] = 1.0

        own_att_got = ray_rel[bi, 6].numpy()
        opp_att_got = ray_rel[bi, 7].numpy()
        mismatches += int(np.sum(np.abs(own_att_got - own_att_exp) > 1e-5))
        mismatches += int(np.sum(np.abs(opp_att_got - opp_att_exp) > 1e-5))

        # Check transpose channels
        assert np.allclose(ray_rel[bi, 8].numpy(), own_att_exp.T, atol=1e-5)
        assert np.allclose(ray_rel[bi, 9].numpy(), opp_att_exp.T, atol=1e-5)

        # Check 1-blocker X-ray channel against brute-force ray walk for all own/opp sliders
        own_xray_exp = np.zeros((64, 64), dtype=np.float32)
        opp_xray_exp = np.zeros((64, 64), dtype=np.float32)
        for sq, piece in canon_board.piece_map().items():
            dirs = []
            if piece.piece_type in (chess.ROOK, chess.QUEEN):
                dirs += [(1, 0), (-1, 0), (0, 1), (0, -1)]
            if piece.piece_type in (chess.BISHOP, chess.QUEEN):
                dirs += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
            r0, f0 = divmod(sq, 8)
            for dr, df in dirs:
                blockers = 0
                r, f = r0 + dr, f0 + df
                while 0 <= r < 8 and 0 <= f < 8:
                    t_sq = r * 8 + f
                    if blockers == 1:
                        if piece.color == chess.WHITE:
                            own_xray_exp[sq, t_sq] = 1.0
                        else:
                            opp_xray_exp[sq, t_sq] = 1.0
                    if canon_board.piece_at(t_sq) is not None:
                        blockers += 1
                        if blockers > 1:
                            break
                    r += dr
                    f += df
        mismatches += int(np.sum(np.abs(ray_rel[bi, 10].numpy() - own_xray_exp) > 1e-5))
        mismatches += int(np.sum(np.abs(ray_rel[bi, 11].numpy() - opp_xray_exp) > 1e-5))

        # Check per-square tactical summary counts
        tact_exp = np.stack(
            [
                own_att_exp.sum(axis=0),
                opp_att_exp.sum(axis=0),
                own_att_exp.sum(axis=1),
                opp_att_exp.sum(axis=1),
                own_xray_exp.sum(axis=0),
                opp_xray_exp.sum(axis=0),
            ],
            axis=-1,
        ) * 0.25
        assert np.allclose(sq_tact[bi].numpy(), tact_exp, atol=1e-5)

    assert mismatches == 0, f"RayGeometry had {mismatches} mismatches vs python-chess!"
    print(f"  PASS: 0 mismatches across all {len(DIVERSE_FENS)} diverse positions (attacks, transposes, X-rays, sq_tact).")


def test_chessformer_v2_features_and_backward() -> None:
    print("[2/8] Testing ChessFormerV2 forward/backward (Deep Loop Sup, Qwen3 G1 Gate, DeepSeek mHC-2/4)...")
    torch.manual_seed(0)

    # Sinkhorn-Knopp doubly stochastic invariants
    for n in (2, 4):
        mhc = MHCMix(width=64, n_streams=n, sinkhorn_iters=4, num_steps=4)
        X = torch.randn(3, 64, n, 64)
        x_in, M, post = mhc.prepare(X, step_idx=0)
        assert (M.sum(dim=-1) - 1.0).abs().max().item() < 1e-5
        assert (M.sum(dim=-2) - 1.0).abs().max().item() < 1e-5
        assert torch.allclose(x_in, X.mean(dim=2), atol=1e-5)
        assert torch.allclose(post, torch.ones_like(post), atol=1e-5)
        M_ext = sinkhorn_knopp(torch.randn(4, 16, n, n) * 40.0, iters=6)
        assert torch.isfinite(M_ext).all()

    # Build a small batch from real boards
    boards = [chess.Board(f) for f in DIVERSE_FENS[:4]]
    tokens = torch.from_numpy(np.stack([encode_board(b) for b in boards], axis=0)).long()
    legal = torch.full((4, 64), -1, dtype=torch.long)
    target = torch.zeros(4, 64, dtype=torch.float32)
    for i, b in enumerate(boards):
        sl, _ = legal_slots(b)
        sl = sl[:64]
        legal[i, : len(sl)] = torch.tensor(sl, dtype=torch.long)
        target[i, : len(sl)] = 1.0 / len(sl)
    val_t = torch.tensor([0.5, 0.48, 0.55, 0.62], dtype=torch.float32)

    configs = [
        dict(name="898k_like_head_gate", width=64, layers=2, heads=4, loops=4, conv_kernel=5, attn_gate="head", mhc_streams=1),
        dict(name="full_gate_mhc2", width=64, layers=2, heads=4, loops=3, conv_kernel=5, attn_gate="full", mhc_streams=2),
        dict(name="head_gate_mhc4_gstem", width=64, layers=2, heads=4, loops=2, conv_kernel=3, attn_gate="head", mhc_streams=4, global_stem=16),
        dict(name="scalar_val_no_gate", width=64, layers=2, heads=4, loops=1, conv_kernel=0, attn_gate="none", mhc_streams=1, value_bins=1),
    ]

    for cfg in configs:
        name = cfg.pop("name")
        model = ChessFormerV2(**cfg)
        soft_head = SoftPolicyAuxHead(width=model.width, policy_dim=model.policy_dim)

        model.eval()
        with torch.no_grad():
            pol_s, val_s = model.forward_train(tokens, return_all_loops=False)
            all_loops = model.forward_train(tokens, return_all_loops=True)
            assert len(all_loops) == model.loops
            assert torch.allclose(pol_s, all_loops[-1][0], atol=1e-5)
            assert torch.allclose(val_s, all_loops[-1][1], atol=1e-5)
            pol_inf, val_inf = model.forward_both(tokens)
            assert pol_inf.shape == (4, 4096) and val_inf.shape == (4,)

        model.train()
        model.zero_grad(set_to_none=True)
        soft_head.zero_grad(set_to_none=True)
        outs, final_h = model.forward_train_with_hidden(tokens, return_all_loops=True)
        assert final_h.dtype == torch.float32 and final_h.shape == (4, 64, model.width)
        weights = loop_step_weights(model.loops, 0.35, 0.4)
        loss = torch.zeros(())
        for (pr, vr), wr in zip(outs, weights):
            loss = loss + wr * (
                compute_gt_policy_loss(pr, legal, target) + 0.5 * compute_value_loss_with_kd(model.value_head, vr, val_t)
            )
        loss = loss + 0.5 * compute_soft_policy_loss(soft_head, final_h, legal, target, temp=3.0)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert all("soft" not in k for k in model.state_dict().keys())
        print(f"  PASS: {name} (loss={loss.item():.4f})")


def test_safetensors_and_hf_loader_roundtrip() -> None:
    print("[3/8] Testing safetensors, .pt, directory, and load_from_hf loading paths...")
    cfg_898k = json.loads((ROOT / "weights" / "chessformer_898k_config.json").read_text())
    cfg_893m = json.loads((ROOT / "weights" / "chessformer_8.93m_config.json").read_text())

    # Exact parameter counts from configs
    torch.manual_seed(123)
    m_898k = ChessFormerV2(**{k: cfg_898k[k] for k in cfg_898k if k in (
        "width", "layers", "heads", "mlp_mult", "loops", "stem_layers", "tail_layers",
        "use_gab", "learned_compress", "gab_compress", "gab_hidden", "gab_templates",
        "use_ray", "use_relpos", "use_vres", "conv_kernel", "policy_dim", "policy_sq_bias",
        "value_dim", "value_hidden", "value_bins", "attn_gate", "mhc_streams",
        "mhc_sinkhorn_iters", "global_stem",
    )})
    n_898k = sum(p.numel() for p in m_898k.parameters())
    assert n_898k == 898_102, f"Expected 898,102 params, got {n_898k}"

    m_893m = ChessFormerV2(**{k: cfg_893m[k] for k in cfg_893m if k in (
        "width", "layers", "heads", "mlp_mult", "loops", "stem_layers", "tail_layers",
        "use_gab", "learned_compress", "gab_compress", "gab_hidden", "gab_templates",
        "use_ray", "use_relpos", "use_vres", "conv_kernel", "policy_dim", "policy_sq_bias",
        "value_dim", "value_hidden", "value_bins", "attn_gate", "mhc_streams",
        "mhc_sinkhorn_iters", "global_stem",
    )})
    n_893m = sum(p.numel() for p in m_893m.parameters())
    assert n_893m == 8_929_998, f"Expected 8,929,998 params, got {n_893m}"

    tok = torch.from_numpy(encode_board(chess.Board())).unsqueeze(0).long()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        sf_path = tmp / "chessformer_898k_bf16.safetensors"
        cfg_path = tmp / "chessformer_898k_config.json"
        size_bytes = save_safetensors(m_898k, sf_path, pure_bf16=True)
        cfg_path.write_text(json.dumps(cfg_898k, indent=2))
        assert size_bytes < 1_850_000, f"Expected < 1.85 MB, got {size_bytes}"

        # 1) Load .safetensors directly
        loaded_sf = load_model(sf_path, map_location="cpu").eval()
        assert sum(p.numel() for p in loaded_sf.parameters()) == 898_102

        # 2) Load directory containing .safetensors
        loaded_dir = load_model(tmp, map_location="cpu").eval()

        # 3) Load .pt checkpoint
        pt_path = tmp / "model.pt"
        torch.save({"args": cfg_898k, "state": loaded_sf.state_dict()}, pt_path)
        loaded_pt = load_model(pt_path, map_location="cpu").eval()

        with torch.inference_mode():
            p_sf, v_sf = loaded_sf.forward_both(tok)
            p_dir, v_dir = loaded_dir.forward_both(tok)
            p_pt, v_pt = loaded_pt.forward_both(tok)
            assert torch.allclose(p_sf, p_dir, atol=1e-6)
            assert torch.allclose(p_sf, p_pt, atol=1e-6)
            assert torch.allclose(v_sf, v_pt, atol=1e-6)

        # 4) load_from_hf local weights dir fallback (no network needed)
        loaded_local_hf = load_from_hf("mehulrao2/chessformer", variant="898k", local_weights_dir=tmp).eval()
        with torch.inference_mode():
            p_hf_loc, _ = loaded_local_hf.forward_both(tok)
            assert torch.allclose(p_sf, p_hf_loc, atol=1e-6)

        # 5) load_from_hf Hugging Face Hub path (mocked hf_hub_download)
        hf_sub = tmp / "hf_cache" / "chessformer-898k"
        hf_sub.mkdir(parents=True)
        (hf_sub / "model.safetensors").write_bytes(sf_path.read_bytes())
        (hf_sub / "config.json").write_text(json.dumps(cfg_898k))
        empty_w = tmp / "empty_weights"
        empty_w.mkdir()

        requested: list[tuple[str, str]] = []

        def fake_download(repo_id: str, filename: str, cache_dir=None) -> str:
            requested.append((repo_id, filename))
            return str(tmp / "hf_cache" / filename)

        with mock.patch("huggingface_hub.hf_hub_download", side_effect=fake_download):
            loaded_hub = load_from_hf("mehulrao2/chessformer", variant="898k", local_weights_dir=empty_w).eval()
            with torch.inference_mode():
                p_hub, _ = loaded_hub.forward_both(tok)
                assert torch.allclose(p_sf, p_hub, atol=1e-6)
        assert requested == [
            ("mehulrao2/chessformer", "chessformer-898k/model.safetensors"),
            ("mehulrao2/chessformer", "chessformer-898k/config.json"),
        ], f"Unexpected HF download paths: {requested}"

    print(f"  PASS: Exact param counts (898,102 & 8,929,998), {size_bytes:,} B safetensors, & HF loader verified.")


def test_pretrained_898k_parity_if_available() -> None:
    print("[4/8] Verifying pretrained ChessFormer-898K bf16 safetensors vs .pt parity on 16 positions...")
    if REF_CHAMP_DIR is None:
        print("  SKIP: Set CHESSFORMER_REF_CKPT_DIR to run local bf16 vs .pt parity check.")
        return
    sf_src = REF_CHAMP_DIR / "model_pure_bf16.safetensors"
    pt_src = REF_CHAMP_DIR / "model.pt"
    if not (sf_src.exists() and pt_src.exists()):
        print("  SKIP: Local checkpoint files not present.")
        return

    assert sf_src.stat().st_size < 1_850_000, f"bf16 file too large: {sf_src.stat().st_size}"
    cfg_path = ROOT / "weights" / "chessformer_898k_config.json"

    m_sf = load_model(sf_src, map_location="cpu", config_path=cfg_path).eval()
    m_pt = load_model(pt_src, map_location="cpu").eval()
    assert sum(p.numel() for p in m_sf.parameters()) == 898_102
    assert sum(p.numel() for p in m_pt.parameters()) == 898_102

    boards = [chess.Board(f) for f in DIVERSE_FENS]
    toks = torch.from_numpy(np.stack([encode_board(b) for b in boards], axis=0)).long()
    with torch.inference_mode():
        pol_sf, val_sf = m_sf.forward_both(toks)
        pol_pt, val_pt = m_pt.forward_both(toks)

    top1_matches = 0
    max_wp_diff = 0.0
    for i, b in enumerate(boards):
        slots, slot_moves = legal_slots(b)
        mv_sf = slot_moves[slots[int(pol_sf[i, slots].argmax())]]
        mv_pt = slot_moves[slots[int(pol_pt[i, slots].argmax())]]
        assert mv_sf in b.legal_moves and mv_pt in b.legal_moves
        if mv_sf == mv_pt:
            top1_matches += 1
        wp_sf = float(torch.sigmoid(val_sf[i]).item())
        wp_pt = float(torch.sigmoid(val_pt[i]).item())
        max_wp_diff = max(max_wp_diff, abs(wp_sf - wp_pt))

    # Startpos sanity check (should play a mainline opening move like e4/d4/Nf3/c4)
    sp_slots, sp_moves = legal_slots(boards[0])
    sp_best = sp_moves[sp_slots[int(pol_sf[0, sp_slots].argmax())]].uci()
    assert sp_best in {"e2e4", "d2d4", "g1f3", "c2c4", "e2e3"}, f"Unexpected startpos move: {sp_best}"
    assert top1_matches >= 15, f"Expected >=15/16 bf16 vs fp32 top-1 agreement, got {top1_matches}/16"
    assert max_wp_diff < 0.03, f"Win-prob drift too high: {max_wp_diff:.4f}"
    print(
        f"  PASS: {sf_src.stat().st_size:,} B bf16 vs fp32 .pt -> {top1_matches}/16 exact top-1 match, "
        f"max win-prob diff={max_wp_diff:.4f}, startpos={sp_best}."
    )


def test_eval_puzzles_cli_smoke() -> None:
    print("[5/8] Running scripts/eval_puzzles.py CLI smoke test on 20 puzzles (CPU)...")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        has_ref_sf = REF_CHAMP_DIR is not None and (REF_CHAMP_DIR / "model_pure_bf16.safetensors").exists()
        if has_ref_sf:
            ckpt_arg = str(REF_CHAMP_DIR / "model_pure_bf16.safetensors")
            cfg_args = ["--config", str(ROOT / "weights" / "chessformer_898k_config.json")]
        else:
            m = ChessFormerV2(width=64, layers=2, heads=4, loops=2, conv_kernel=3, attn_gate="head")
            ckpt_arg = str(tmp / "tiny.pt")
            torch.save(
                {
                    "args": {
                        "arch": "chessformer_v2",
                        "width": 64,
                        "layers": 2,
                        "heads": 4,
                        "loops": 2,
                        "conv_kernel": 3,
                        "attn_gate": "head",
                    },
                    "state": m.state_dict(),
                },
                ckpt_arg,
            )
            cfg_args = []

        has_ref_csv = REF_DM10K_CSV is not None and REF_DM10K_CSV.exists()
        if has_ref_csv:
            puzzles_arg = str(REF_DM10K_CSV)
        else:
            # Standalone fallback CSV with 20 valid mate-in-1 / simple puzzles
            csv_path = tmp / "puzzles_20.csv"
            rows = ["PuzzleId,FEN,Moves,Rating"]
            for i in range(20):
                rows.append(
                    f"p{i},r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 4 4,g7g6 h5f7,1000"
                )
            csv_path.write_text("\n".join(rows) + "\n")
            puzzles_arg = str(csv_path)

        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "eval_puzzles.py"),
            ckpt_arg,
            *cfg_args,
            "--puzzles",
            puzzles_arg,
            "--limit",
            "20",
            "--batch",
            "20",
            "--precision",
            "fp32",
            "--device",
            "cpu",
        ]
        res = subprocess.run(cmd, env=env, cwd=ROOT, capture_output=True, text=True, check=True)
        out = json.loads(res.stdout)
        assert out["n"] == 20
        assert 0.0 <= out["solved"] <= 1.0
        assert 0.0 <= out["first_correct"] <= 1.0
        assert isinstance(out["bands"], dict) and len(out["bands"]) >= 1
        if has_ref_csv and has_ref_sf:
            assert out["params"] == 898_102
            assert out["solved"] >= 0.50, f"Unexpectedly low 20-puzzle solve rate: {out['solved']}"
        print(f"  PASS: eval_puzzles.py solved={out['solved']:.1%} (n={out['n']}, params={out['params']:,}, {out['seconds']}s).")


def test_play_server_http_api() -> None:
    print("[6/8] Testing scripts/play.py HTTP API (/api/models, /api/state, /api/move) on CPU...")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if REF_CHAMP_DIR is not None and (REF_CHAMP_DIR / "model_pure_bf16.safetensors").exists():
            model_path = REF_CHAMP_DIR / "model_pure_bf16.safetensors"
            cfg_path = ROOT / "weights" / "chessformer_898k_config.json"
        else:
            m = ChessFormerV2(width=64, layers=2, heads=4, loops=2, conv_kernel=3, attn_gate="head")
            model_path = tmp / "tiny_bf16.safetensors"
            cfg_path = tmp / "tiny_config.json"
            save_safetensors(m, model_path, pure_bf16=True)
            cfg_path.write_text(
                json.dumps(
                    {
                        "name": "TinyTest",
                        "arch": "chessformer_v2",
                        "width": 64,
                        "layers": 2,
                        "heads": 4,
                        "loops": 2,
                        "conv_kernel": 3,
                        "attn_gate": "head",
                        "params": sum(p.numel() for p in m.parameters()),
                    }
                )
            )

        server, _ = create_server(
            host="127.0.0.1",
            port=0,
            device="cpu",
            explicit_model=model_path,
            explicit_config=cfg_path,
        )
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # Index HTML & vendor JS
            with urllib.request.urlopen(f"{base}/", timeout=10) as r:
                assert r.status == 200 and b"ChessFormer" in r.read()
            with urllib.request.urlopen(f"{base}/vendor/chessground.min.js", timeout=10) as r:
                assert r.status == 200 and len(r.read()) > 1000

            models = _http_json(f"{base}/api/models")
            assert models["device"] == "cpu"
            assert models["default_id"].startswith("file:")
            assert len(models["models"]) >= 1
            model_ids = {m["id"] for m in models["models"]}
            assert {"hf:898k", "hf:898k-grpo", "hf:8.93m"}.issubset(model_ids), f"Missing HF variants: {model_ids}"

            st0 = _http_json(f"{base}/api/state", {"moves": ["e2e4"]})
            assert st0["ply"] == 1 and st0["turn"] == "black" and st0["sans"] == ["e4"]

            mv_res = _http_json(
                f"{base}/api/move",
                {"moves": ["e2e4"], "model_id": models["default_id"], "temperature": 0.0, "avoid_repetition": True},
            )
            assert mv_res["ply"] == 2 and mv_res["turn"] == "white"
            eng = mv_res["engine"]
            assert eng is not None
            assert len(eng["top_moves"]) == 5
            assert 0.0 <= eng["white_win"] <= 100.0
            assert eng["ms"] >= 0.0
            # Verify the returned move is genuinely legal after e2e4
            b = chess.Board()
            b.push_uci("e2e4")
            assert chess.Move.from_uci(eng["move"]) in b.legal_moves

            peek_res = _http_json(
                f"{base}/api/move",
                {"moves": ["e2e4"], "model_id": models["default_id"], "play_move": False},
            )
            assert peek_res["ply"] == 1 and peek_res["engine"] is not None
            print(f"  PASS: play.py HTTP API responded to 1.e4 with {eng['san']} ({eng['ms']:.1f} ms CPU, White {eng['white_win']}%).")
        finally:
            server.shutdown()
            server.server_close()


def test_upload_hf_dry_run() -> None:
    print("[7/8] Testing scripts/upload_hf.py --dry-run staging layout...")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        stage_dir = tmp / "staged"
        if REF_CHAMP_DIR is not None and (REF_CHAMP_DIR / "model_pure_bf16.safetensors").exists():
            ckpt_898k = str(REF_CHAMP_DIR / "model_pure_bf16.safetensors")
        else:
            cfg = json.loads((ROOT / "weights" / "chessformer_898k_config.json").read_text())
            m = ChessFormerV2(width=128, layers=4, heads=8, loops=4, conv_kernel=5, attn_gate="head")
            ckpt_898k = str(tmp / "tmp_898k.pt")
            torch.save({"args": cfg, "state": m.state_dict()}, ckpt_898k)

        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "upload_hf.py"),
            "--dry-run",
            "--repo",
            "mehulrao2/chessformer",
            "--ckpt-898k",
            ckpt_898k,
            "--stage-dir",
            str(stage_dir),
        ]
        subprocess.run(cmd, env=env, cwd=ROOT, capture_output=True, text=True, check=True)
        assert (stage_dir / "README.md").exists()
        assert (stage_dir / "chessformer-898k" / "model.safetensors").exists()
        assert (stage_dir / "chessformer-898k" / "config.json").exists()
        assert (stage_dir / "assets" / "01_pawn_vs_chessformer.png").exists()
        staged_cfg = json.loads((stage_dir / "chessformer-898k" / "config.json").read_text())
        assert staged_cfg["params"] == 898_102
        assert staged_cfg["hf_subfolder"] == "chessformer-898k"
    print("  PASS: upload_hf.py --dry-run staged README.md, assets, and validated chessformer-898k/.")


def test_reasoner_smoke() -> None:
    print("[8/8] Testing chessformer.reasoner (ChessFormerR1 trace generation & exact logprob parity)...")
    torch.manual_seed(7)
    enc = ChessFormerV2(width=64, layers=2, heads=4, loops=2, conv_kernel=3, attn_gate="head")
    r1 = ChessFormerR1(encoder=enc, dec_layers=2, dec_width=64, dec_heads=4).eval()

    boards = [
        chess.Board(),
        chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"),
    ]
    traces = r1.generate_trace(None, boards, temp=0.0, enforce_line_legality=True)
    assert isinstance(traces, list) and len(traces) == 2

    trace_ids = torch.tensor([t["trace_ids"] for t in traces], dtype=torch.long)
    assert trace_ids.shape == (2, TRACE_LEN)
    for b, t in zip(boards, traces):
        assert t["move"] in b.legal_moves
        reparsed = parse_trace_on_board(b, t["trace_ids"])
        assert reparsed["uci"] == t["uci"]

    toks = torch.from_numpy(np.stack([encode_board(b) for b in boards], axis=0)).long()
    logits = r1.forward_sft(toks, trace_ids)
    assert logits.shape == (2, TRACE_LEN - 1, VOCAB_SIZE)

    scored_lp = r1.score_traces(toks, trace_ids, boards=boards, enforce_line_legality=True)
    gen_lp = torch.tensor([t["logprobs"] for t in traces], dtype=torch.float32)
    assert torch.allclose(scored_lp, gen_lp, atol=1e-4), (
        f"Logprob mismatch between generate_trace and score_traces: max diff={(scored_lp - gen_lp).abs().max().item()}"
    )

    # Check encode_trace roundtrip
    b0 = chess.Board()
    m1 = [chess.Move.from_uci("e2e4"), chess.Move.from_uci("e7e5"), chess.Move.from_uci("g1f3")]
    m2 = [chess.Move.from_uci("d2d4"), chess.Move.from_uci("d7d5"), chess.Move.from_uci("c2c4")]
    enc_t = encode_trace(b0, m1, 0.55, m2, 0.52, m1[0], backtracked=False)
    assert len(enc_t) == TRACE_LEN
    assert parse_trace_on_board(b0, enc_t)["uci"] == "e2e4"
    print(f"  PASS: ChessFormerR1 trace={traces[0]['formatted']}")


def main() -> None:
    test_ray_geometry_exact_vs_python_chess()
    test_chessformer_v2_features_and_backward()
    test_safetensors_and_hf_loader_roundtrip()
    test_pretrained_898k_parity_if_available()
    test_eval_puzzles_cli_smoke()
    test_play_server_http_api()
    test_upload_hf_dry_run()
    test_reasoner_smoke()
    print("\nALL 8 CHESSFORMER TESTS PASSED!")


if __name__ == "__main__":
    main()
