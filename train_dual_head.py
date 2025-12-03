#!/usr/bin/env python3
"""
Dual-head chess policy/value training script.

Mirrors the model.ipynb notebook but runs as a standalone CLI so you can launch it
under SLURM (or locally) without the notebook overhead.
"""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset, IterableDataset
from tqdm import tqdm
import chess

TORCH_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_BOARD_PLANES = 18  # 12 pieces + stm + castling + ep
POLICY_PROMO_OPTIONS = 5  # none, N, B, R, Q
POLICY_DIM = 64 * 64 * POLICY_PROMO_OPTIONS
VALUE_SCALE = 1000.0

PROMOTION_TO_INDEX = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}
INDEX_TO_PROMOTION = {v: k for k, v in PROMOTION_TO_INDEX.items()}


def _open_jsonl(path: Path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return open(path, "r")


def normalize_eval(entry: dict) -> float:
    pv = entry["evals"][0]["pvs"][0]
    if "mate" in pv:
        cp = 32000 if pv["mate"] > 0 else -32000
    else:
        cp = pv.get("cp", 0)
    cp = max(-VALUE_SCALE, min(VALUE_SCALE, float(cp)))
    return cp / VALUE_SCALE


def extract_move(entry: dict) -> str:
    return entry["evals"][0]["pvs"][0]["line"].split()[0]


def encode_board(fen: str) -> np.ndarray:
    board = chess.Board(fen)
    planes = np.zeros((NUM_BOARD_PLANES, 8, 8), dtype=np.float32)
    piece_order = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]

    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if not piece:
            continue
        rank = chess.square_rank(square)
        file = chess.square_file(square)
        base = 0 if piece.color == chess.WHITE else 6
        planes[base + piece_order.index(piece.piece_type), rank, file] = 1.0

    planes[12, :, :] = 1.0 if board.turn == chess.WHITE else 0.0
    planes[13, :, :] = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
    planes[14, :, :] = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
    planes[15, :, :] = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
    planes[16, :, :] = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0
    if board.ep_square is not None:
        planes[17, chess.square_rank(board.ep_square), chess.square_file(board.ep_square)] = 1.0
    return planes


def move_to_policy_index(move: chess.Move) -> int:
    promo_idx = PROMOTION_TO_INDEX.get(move.promotion, 0)
    return (move.from_square * 64 + move.to_square) * POLICY_PROMO_OPTIONS + promo_idx


class LichessEvalDataset(Dataset):
    """Materialized dataset for validation/eval (keeps samples in memory)."""

    def __init__(self, path: Path, max_samples: Optional[int] = None):
        self.samples = []
        with _open_jsonl(path) as handle:
            for i, line in enumerate(handle):
                if max_samples is not None and i >= max_samples:
                    break
                try:
                    entry = json.loads(line)
                    fen = entry["fen"]
                    move = extract_move(entry)
                    value = normalize_eval(entry)
                    board = chess.Board(fen)
                    move_obj = chess.Move.from_uci(move)
                    if move_obj not in board.legal_moves:
                        continue
                    self.samples.append((fen, move_obj, value))
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
        if not self.samples:
            raise ValueError("Dataset is empty; check the source file")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fen, move_obj, value = self.samples[idx]
        board_tensor = encode_board(fen)
        policy_idx = move_to_policy_index(move_obj)
        return {
            "board": torch.from_numpy(board_tensor),
            "policy_target": torch.tensor(policy_idx, dtype=torch.long),
            "value_target": torch.tensor(value, dtype=torch.float32),
        }


class StreamingLichessDataset(IterableDataset):
    """Streams positions from disk so we don't materialize the full JSONL."""

    def __init__(self, path: Path, max_positions: Optional[int] = None):
        self.path = Path(path)
        self.max_positions = max_positions

    def _iter_lines(self):
        opener = gzip.open if self.path.suffix in {".gz", ".zst"} else open
        with opener(self.path, "rt") as handle:
            for line in handle:
                try:
                    entry = json.loads(line)
                    fen = entry["fen"]
                    move = extract_move(entry)
                    value = normalize_eval(entry)
                    board_tensor = encode_board(fen)
                    policy_idx = move_to_policy_index(chess.Move.from_uci(move))
                    yield {
                        "board": torch.from_numpy(board_tensor),
                        "policy_target": torch.tensor(policy_idx, dtype=torch.long),
                        "value_target": torch.tensor(value, dtype=torch.float32),
                    }
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        iterator = self._iter_lines()
        if worker_info is None:
            if self.max_positions is None:
                yield from iterator
            else:
                yield from itertools.islice(iterator, self.max_positions)
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
            limit = None
            if self.max_positions is not None:
                limit = math.ceil(self.max_positions / num_workers)
            yielded = 0
            for idx, sample in enumerate(iterator):
                if idx % num_workers != worker_id:
                    continue
                if limit is not None and yielded >= limit:
                    break
                yielded += 1
                yield sample


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return self.relu(out)


class DualHeadChessNet(nn.Module):
    def __init__(self, num_blocks: int = 10, num_channels: int = 256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(NUM_BOARD_PLANES, num_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(num_channels),
            nn.ReLU(inplace=True),
        )
        self.body = nn.Sequential(*[ResidualBlock(num_channels) for _ in range(num_blocks)])

        self.policy_head = nn.Sequential(
            nn.Conv2d(num_channels, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.policy_fc = nn.Linear(32 * 8 * 8, POLICY_DIM)

        self.value_head = nn.Sequential(
            nn.Conv2d(num_channels, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.value_fc1 = nn.Linear(32 * 8 * 8, 256)
        self.value_fc2 = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        x = self.body(x)

        policy = self.policy_head(x)
        policy = policy.view(policy.size(0), -1)
        policy_logits = self.policy_fc(policy)

        value = self.value_head(x)
        value = value.view(value.size(0), -1)
        value = torch.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value)).squeeze(-1)

        return policy_logits, value


policy_loss_fn = nn.CrossEntropyLoss()
value_loss_fn = nn.MSELoss()


def forward_batch(model: nn.Module, batch: dict, lambda_value: float):
    boards = batch["board"].to(TORCH_DEVICE)
    policy_targets = batch["policy_target"].to(TORCH_DEVICE)
    value_targets = batch["value_target"].to(TORCH_DEVICE)

    policy_logits, value_pred = model(boards)
    policy_loss = policy_loss_fn(policy_logits, policy_targets)
    value_loss = value_loss_fn(value_pred, value_targets)
    total_loss = policy_loss + lambda_value * value_loss

    with torch.no_grad():
        policy_acc = (policy_logits.argmax(dim=1) == policy_targets).float().mean()
    metrics = {
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "policy_acc": policy_acc.item(),
    }
    return total_loss, metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Dual-head chess model training")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to lichess JSONL(.gz/.zst) file")
    parser.add_argument("--train-samples", type=int, default=3_000_000,
                        help="Number of streamed positions per epoch (None for full file)")
    parser.add_argument("--val-samples", type=int, default=100000,
                        help="Number of validation samples to materialize")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=24)
    parser.add_argument("--lambda-value", type=float, default=0.2, help="Weight for value loss")
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpointsmall"))
    parser.add_argument("--save-best", type=Path, default=Path("dual_head_chessnet.pth"),
                        help="Where to save the best checkpoint")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device_type = TORCH_DEVICE.type
    num_gpus = torch.cuda.device_count() if device_type == "cuda" else 0
    if num_gpus > 0:
        gpu_names = ", ".join(torch.cuda.get_device_name(i) for i in range(num_gpus))
        print(f"Using CUDA on {num_gpus} GPU(s): {gpu_names}")
    else:
        print("Using CPU (CUDA not available).")

    if not args.dataset.exists():
        raise FileNotFoundError(f"Dataset file {args.dataset} not found")

    steps_per_epoch = None if args.train_samples is None else math.ceil(args.train_samples / args.batch_size)

    train_dataset = StreamingLichessDataset(args.dataset, max_positions=args.train_samples)
    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": True,
        "persistent_workers": args.num_workers > 0,
        "prefetch_factor": args.prefetch_factor if args.num_workers > 0 else None,
    }
    train_loader = DataLoader(train_dataset, **{k: v for k, v in loader_kwargs.items() if v is not None})

    print(f"Building validation split with {args.val_samples:,} samples...")
    val_dataset = LichessEvalDataset(args.dataset, max_samples=args.val_samples)
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(4, args.num_workers // 2),
        pin_memory=True,
    )

    model = DualHeadChessNet()
    if num_gpus > 1:
        print("Wrapping model with DataParallel for multi-GPU training")
        model = nn.DataParallel(model)
    model = model.to(TORCH_DEVICE)

    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", patience=2, factor=0.5)
    scaler = GradScaler(enabled=(device_type == "cuda"))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_policy_acc = 0.0
        train_iter = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [train]", total=steps_per_epoch)
        step = 0
        for step, batch in enumerate(train_iter, start=1):
            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=device_type, enabled=(device_type == "cuda")):
                total_loss, metrics = forward_batch(model, batch, lambda_value=args.lambda_value)
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += total_loss.item()
            running_policy_acc += metrics["policy_acc"]
            train_iter.set_postfix({
                "loss": f"{running_loss / step:.3f}",
                "policy_acc": f"{running_policy_acc / step:.3f}",
            })
            if steps_per_epoch is not None and step >= steps_per_epoch:
                break

        effective_steps = max(1, step if steps_per_epoch is None else min(step, steps_per_epoch))
        avg_train_loss = running_loss / effective_steps
        avg_train_acc = running_policy_acc / effective_steps

        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} [val]", leave=False):
                total_loss, metrics = forward_batch(model, batch, lambda_value=args.lambda_value)
                val_loss += total_loss.item()
                val_acc += metrics["policy_acc"]
                val_batches += 1
        avg_val_loss = val_loss / val_batches
        avg_val_acc = val_acc / val_batches

        scheduler.step(avg_val_acc)
        print(
            f"Epoch {epoch}/{args.epochs} - "
            f"train_loss: {avg_train_loss:.4f} train_acc: {avg_train_acc:.3f} | "
            f"val_loss: {avg_val_loss:.4f} val_acc: {avg_val_acc:.3f}"
        )

        ckpt_path = args.output_dir / f"checkpoint_epoch_{epoch}.pth"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "train_loss": avg_train_loss,
                "train_acc": avg_train_acc,
                "val_loss": avg_val_loss,
                "val_acc": avg_val_acc,
            },
            ckpt_path,
        )
        print(f"Saved checkpoint: {ckpt_path}")

        if avg_val_acc > best_val_acc:
            best_val_acc = avg_val_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(),
                    "val_acc": avg_val_acc,
                },
                args.save_best,
            )
            print(f"✓ New best model saved to {args.save_best} (val_acc={avg_val_acc:.3f})")

    print(f"Training complete. Best validation accuracy: {best_val_acc:.3f}")


if __name__ == "__main__":
    main()

