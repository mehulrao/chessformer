"""Board and move encoding for ChessFormer.

Positions are canonicalized to the side to move (the board is mirrored vertically when
Black is to move). Each board is encoded as 66 uint8 tokens:
  - tokens[0..63]: piece ID per square (0 = empty, 1..6 = own P/N/B/R/Q/K, 7..12 = opp P/N/B/R/Q/K)
  - tokens[64]:    4-bit castling rights mask (own K/Q, opp K/Q)
  - tokens[65]:    legal en-passant file + 1 (0 if no legal en-passant capture exists)

Moves are indexed into 4096 (from_square * 64 + to_square) slots in the side-to-move frame.
Promotions collapse onto their (from, to) slot and default to queen promotion at inference.
"""

from __future__ import annotations

import chess
import numpy as np
import torch

MAX_LEGAL = 128
TOKENS = 66


def oriented(board: chess.Board) -> tuple[chess.Board, bool]:
    """Return `(canonical_board, flipped)` where the side to move is always White."""
    flipped = board.turn == chess.BLACK
    return (board.mirror() if flipped else board), flipped


def encode_board(board: chess.Board) -> np.ndarray:
    """Encode a `chess.Board` into a `[66]` uint8 array in side-to-move orientation."""
    board, _ = oriented(board)
    tokens = np.zeros(TOKENS, dtype=np.uint8)
    for square, piece in board.piece_map().items():
        tokens[square] = piece.piece_type + (0 if piece.color == chess.WHITE else 6)
    tokens[64] = (
        board.has_kingside_castling_rights(chess.WHITE)
        | board.has_queenside_castling_rights(chess.WHITE) << 1
        | board.has_kingside_castling_rights(chess.BLACK) << 2
        | board.has_queenside_castling_rights(chess.BLACK) << 3
    )
    # Only legally capturable en-passant squares are encoded (matching FEN convention).
    tokens[65] = chess.square_file(board.ep_square) + 1 if board.has_legal_en_passant() else 0
    return tokens


def decode_tokens_to_board(tokens: np.ndarray) -> chess.Board:
    """Reconstruct the side-to-move (White-oriented) `chess.Board` from `[66]` uint8 tokens."""
    board = chess.Board(None)
    board.turn = chess.WHITE
    for sq in range(64):
        v = int(tokens[sq])
        if v == 0:
            continue
        if v <= 6:
            board.set_piece_at(sq, chess.Piece(v, chess.WHITE))
        else:
            board.set_piece_at(sq, chess.Piece(v - 6, chess.BLACK))
    cr = int(tokens[64])
    castling_bb = 0
    if cr & 1:
        castling_bb |= chess.BB_H1
    if cr & 2:
        castling_bb |= chess.BB_A1
    if cr & 4:
        castling_bb |= chess.BB_H8
    if cr & 8:
        castling_bb |= chess.BB_A8
    board.castling_rights = castling_bb
    ep = int(tokens[65])
    if ep > 0:
        board.ep_square = chess.square(ep - 1, 5)
    return board


def move_slot(move: chess.Move, flipped: bool) -> int:
    """Map a `chess.Move` to its `0..4095` from-to slot in the oriented frame."""
    from_square, to_square = move.from_square, move.to_square
    if flipped:
        from_square, to_square = chess.square_mirror(from_square), chess.square_mirror(to_square)
    return from_square * 64 + to_square


def legal_slots(board: chess.Board) -> tuple[list[int], dict[int, chess.Move]]:
    """Return `(slot_list, {slot: chess.Move})` for all legal moves on `board`."""
    flipped = board.turn == chess.BLACK
    slots: dict[int, chess.Move] = {}
    for move in board.legal_moves:
        slot = move_slot(move, flipped)
        if slot not in slots or move.promotion == chess.QUEEN:
            slots[slot] = move
    return list(slots), slots


def legal_log_probs(logits: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    """Compute masked log-softmax over padded legal move slots `[B, MAX_LEGAL]` (`-1` = pad)."""
    mask = legal >= 0
    gathered = logits.gather(1, legal.clamp(min=0).long())
    return torch.log_softmax(gathered.masked_fill(~mask, float("-inf")), dim=-1).masked_fill(~mask, 0.0)
