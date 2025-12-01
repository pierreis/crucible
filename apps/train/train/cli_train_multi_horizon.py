#!/usr/bin/env python3
"""Multi-horizon return prediction training CLI."""

import argparse
import gc
import time
from pathlib import Path
from queue import Queue, Empty
from threading import Thread, Event
from typing import Iterator

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from train.util.dataset import (
    MmapDataset,
    HORIZON_NAMES,
    NUM_HORIZONS,
    NUM_COINS,
    COINS,
)
from train.model.tcn import MultiHorizonTCN, GaussianNLLLoss, compile_model


def gpu_prefetch(dataloader, device: torch.device, prefetch_batches: int = 2) -> Iterator:
    """Prefetch batches to GPU with background CPU loading.

    Uses a thread to load batches on CPU while GPU processes current batch.
    Keeps `prefetch_batches` batches queued on GPU.

    IMPORTANT: Always fully consume this iterator or break cleanly to avoid GPU memory leaks.
    """
    if prefetch_batches <= 0 or device.type != 'cuda':
        for batch in dataloader:
            yield batch[0].to(device), batch[1].to(device)
        return

    # Queue for CPU->GPU pipeline
    # Items are (x_gpu, y_gpu, cuda_event) or None for end
    gpu_queue: Queue = Queue(maxsize=prefetch_batches)
    stop_event = Event()
    thread_done = Event()

    def loader_thread():
        stream = torch.cuda.Stream()
        try:
            for x, y in dataloader:
                if stop_event.is_set():
                    break
                # Transfer to GPU on separate stream
                with torch.cuda.stream(stream):
                    x_gpu = x.to(device, non_blocking=True)
                    y_gpu = y.to(device, non_blocking=True)
                # Record event to know when transfer is done
                event = stream.record_event()
                try:
                    gpu_queue.put((x_gpu, y_gpu, event), timeout=1.0)
                except:
                    # Queue full and we're stopping
                    del x_gpu, y_gpu
                    break
        finally:
            gpu_queue.put(None)  # Signal end
            thread_done.set()

    thread = Thread(target=loader_thread, daemon=True)
    thread.start()

    try:
        while True:
            item = gpu_queue.get()
            if item is None:
                break
            x_gpu, y_gpu, event = item
            # Wait for this batch's transfer to complete
            event.wait()
            yield x_gpu, y_gpu
            # Explicitly delete after yield returns (caller consumed them)
            del x_gpu, y_gpu
    finally:
        # Signal thread to stop
        stop_event.set()
        # Wait for thread to finish (so it stops adding to queue)
        thread_done.wait(timeout=2.0)
        # Now drain queue completely - thread is done adding
        while True:
            try:
                item = gpu_queue.get_nowait()
                if item is None:
                    break
                # Explicitly delete GPU tensors
                x_gpu, y_gpu, _ = item
                del x_gpu, y_gpu
            except Empty:
                break
        thread.join(timeout=1.0)
        # Force GPU memory cleanup
        torch.cuda.empty_cache()


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def train_epoch(
    model: nn.Module,
    dataset: MmapDataset,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float = 1.0,
    log_interval: int = 100,
    prefetch_batches: int = 2,
) -> dict:
    model.train()
    total_loss = 0.0
    total_samples = 0
    num_batches = 0
    interval_loss = 0.0
    interval_samples = 0
    start_time = time.time()

    for x, y in gpu_prefetch(dataset, device, prefetch_batches):

        optimizer.zero_grad()
        means, log_stds = model(x)
        loss = criterion(means, log_stds, y)

        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        batch_loss = loss.item()
        batch_size = x.shape[0]

        total_loss += batch_loss * batch_size
        total_samples += batch_size
        num_batches += 1
        interval_loss += batch_loss * batch_size
        interval_samples += batch_size

        if num_batches % log_interval == 0:
            elapsed = time.time() - start_time
            avg_loss = interval_loss / interval_samples if interval_samples > 0 else 0
            throughput = total_samples / elapsed if elapsed > 0 else 0
            print(f"  batch {num_batches}: loss={avg_loss:.6f}, "
                  f"samples={total_samples:,}, {throughput:.0f} samples/s")
            interval_loss = 0.0
            interval_samples = 0

    return {
        'loss': total_loss / total_samples if total_samples > 0 else 0.0,
        'samples': total_samples,
        'batches': num_batches,
    }


def evaluate(
    model: nn.Module,
    dataset: MmapDataset,
    criterion: nn.Module,
    device: torch.device,
    prefetch_batches: int = 14,
) -> dict:
    """Evaluate model and compute MSE, R², and directional accuracy per (coin, horizon) pair."""
    model.eval()
    total_loss = 0.0
    total_samples = 0

    # Full matrix: (num_coins, num_horizons)
    mse_matrix = torch.zeros(NUM_COINS, NUM_HORIZONS, device=device)
    target_sq_matrix = torch.zeros(NUM_COINS, NUM_HORIZONS, device=device)  # For variance (assuming mean ~0)
    dir_correct_matrix = torch.zeros(NUM_COINS, NUM_HORIZONS, device=device)
    dir_total_matrix = torch.zeros(NUM_COINS, NUM_HORIZONS, device=device)
    avg_std_matrix = torch.zeros(NUM_COINS, NUM_HORIZONS, device=device)

    with torch.no_grad():
        for x, y in gpu_prefetch(dataset, device, prefetch_batches):

            means, log_stds = model(x)
            loss = criterion(means, log_stds, y)

            # MSE per (coin, horizon)
            mse = (means - y) ** 2  # (batch, coins, horizons)
            mse_matrix += mse.sum(dim=0)  # sum over batch

            # Target variance (for R² calculation) - assuming mean ~0 for returns
            target_sq_matrix += (y ** 2).sum(dim=0)

            # Directional accuracy: did we predict the sign correctly?
            # Only count samples where target is not ~zero
            pred_sign = torch.sign(means)
            target_sign = torch.sign(y)
            correct = (pred_sign == target_sign)
            # Exclude near-zero targets (ambiguous direction)
            valid = y.abs() > 1e-8
            dir_correct_matrix += (correct & valid).sum(dim=0).float()
            dir_total_matrix += valid.sum(dim=0).float()

            # Average predicted std
            avg_std_matrix += torch.exp(log_stds).sum(dim=0)

            total_loss += loss.item() * x.shape[0]
            total_samples += x.shape[0]

    if total_samples == 0:
        return {'loss': 0.0, 'samples': 0}

    # Normalize
    mse_matrix /= total_samples
    target_var_matrix = target_sq_matrix / total_samples  # Var(y) ≈ E[y²] when E[y] ≈ 0
    avg_std_matrix /= total_samples
    dir_acc_matrix = dir_correct_matrix / dir_total_matrix.clamp(min=1)

    # R² = 1 - MSE / Var(y)
    r2_matrix = 1 - mse_matrix / target_var_matrix.clamp(min=1e-12)

    return {
        'loss': total_loss / total_samples,
        'samples': total_samples,
        'mse_matrix': mse_matrix.cpu(),  # (coins, horizons)
        'target_var_matrix': target_var_matrix.cpu(),  # (coins, horizons) - baseline
        'r2_matrix': r2_matrix.cpu(),  # (coins, horizons)
        'dir_acc_matrix': dir_acc_matrix.cpu(),  # (coins, horizons)
        'avg_std_matrix': avg_std_matrix.cpu(),  # (coins, horizons)
    }


def print_metrics_matrix(metrics: dict, label: str = "Validation"):
    """Print a formatted matrix of metrics per (coin, horizon)."""
    mse_matrix = metrics.get('mse_matrix')
    target_var_matrix = metrics.get('target_var_matrix')
    r2_matrix = metrics.get('r2_matrix')
    dir_acc_matrix = metrics.get('dir_acc_matrix')
    avg_std_matrix = metrics.get('avg_std_matrix')

    if mse_matrix is None:
        return

    # Short coin names and horizon names
    coin_names = [c.split('-')[0] for c in COINS]
    short_horizons = ['10s', '30s', '1m', '2m', '5m', '15m', '30m']

    # Print R² matrix (most important - shows explained variance)
    if r2_matrix is not None:
        print(f"\n{label} R² (explained variance, target: 0.05-0.15 for 60-65%% dir acc):")
        header = "         " + " ".join(f"{h:>7}" for h in short_horizons)
        print(header)
        print("-" * len(header))
        for i, coin in enumerate(coin_names):
            row = f"{coin:>8} "
            row += " ".join(f"{r2_matrix[i, j].item():>7.3f}" for j in range(NUM_HORIZONS))
            print(row)

    # Print directional accuracy matrix
    print(f"\n{label} Directional Accuracy (%%, target: 60-65%%):")
    header = "         " + " ".join(f"{h:>7}" for h in short_horizons)
    print(header)
    print("-" * len(header))
    for i, coin in enumerate(coin_names):
        row = f"{coin:>8} "
        row += " ".join(f"{dir_acc_matrix[i, j].item() * 100:>7.1f}" for j in range(NUM_HORIZONS))
        print(row)

    # Print target std (sqrt of variance) - shows actual volatility per horizon
    if target_var_matrix is not None:
        print(f"\n{label} Target Std (actual volatility, ×1e-4):")
        header = "         " + " ".join(f"{h:>7}" for h in short_horizons)
        print(header)
        print("-" * len(header))
        for i, coin in enumerate(coin_names):
            row = f"{coin:>8} "
            row += " ".join(f"{target_var_matrix[i, j].item() ** 0.5 * 1e4:>7.2f}" for j in range(NUM_HORIZONS))
            print(row)

    # Print model's predicted std
    print(f"\n{label} Predicted Std (model uncertainty, ×1e-4):")
    header = "         " + " ".join(f"{h:>7}" for h in short_horizons)
    print(header)
    print("-" * len(header))
    for i, coin in enumerate(coin_names):
        row = f"{coin:>8} "
        row += " ".join(f"{avg_std_matrix[i, j].item() * 1e4:>7.2f}" for j in range(NUM_HORIZONS))
        print(row)


def train_multi_horizon_cli():
    parser = argparse.ArgumentParser(description='Train multi-horizon return prediction model')

    # Data arguments
    parser.add_argument('--data-dir', type=str, default='/data/okx',
                        help='Path to feature parquet directory')
    parser.add_argument('--start-date', type=str, default=None,
                        help='Start date inclusive (YYYYMMDD). Default: earliest available')
    parser.add_argument('--end-date', type=str, default=None,
                        help='End date inclusive (YYYYMMDD). Default: latest available')
    parser.add_argument('--val-pct', type=float, default=0.15,
                        help='Percentage of days for validation (default: 0.15 = 15%%)')
    parser.add_argument('--test-pct', type=float, default=0.15,
                        help='Percentage of days for test (default: 0.15 = 15%%)')

    # Model arguments
    parser.add_argument('--hidden-dim', type=int, default=128,
                        help='Hidden dimension for TCN')
    parser.add_argument('--tcn-layers', type=int, default=4,
                        help='Number of TCN layers')
    parser.add_argument('--kernel-size', type=int, default=3,
                        help='TCN kernel size')
    parser.add_argument('--head-hidden-dim', type=int, default=64,
                        help='Hidden dimension for prediction heads')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout rate')

    # Training arguments
    parser.add_argument('--window-size', type=int, default=100,
                        help='Input window size in ticks (100 = 10 seconds)')
    parser.add_argument('--batch-size', type=int, default=256,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-4,
                        help='Weight decay')
    parser.add_argument('--grad-clip', type=float, default=1.0,
                        help='Gradient clipping norm (0 to disable)')
    parser.add_argument('--subsample-rate', type=float, default=1.0,
                        help='Subsample rate for training data (0.1 = 10%%)')
    parser.add_argument('--prefetch-batches', type=int, default=14,
                        help='Number of batches to prefetch on GPU (0 to disable)')
    parser.add_argument('--compile', action='store_true',
                        help='Use torch.compile for faster training (requires compatible system)')

    # Output arguments
    parser.add_argument('--output-dir', type=str, default='./checkpoints',
                        help='Directory to save model checkpoints')
    parser.add_argument('--save-every', type=int, default=1,
                        help='Save checkpoint every N epochs')

    args = parser.parse_args()

    # Enable TF32 for faster float32 matmul on Ampere+ GPUs
    torch.set_float32_matmul_precision("high")

    # Setup device
    device = get_device()
    print(f"Using device: {device}")

    # Discover available dates from data directory
    data_dir = Path(args.data_dir)
    all_dates = sorted([
        d.name for d in data_dir.iterdir()
        if d.is_dir() and d.name.isdigit()
    ])

    if not all_dates:
        print(f"Error: No date directories found in {data_dir}")
        return

    print(f"Available dates: {all_dates[0]} to {all_dates[-1]} ({len(all_dates)} days)")

    # Apply date filters
    start_date = args.start_date or all_dates[0]
    end_date = args.end_date or all_dates[-1]
    dates = [d for d in all_dates if start_date <= d <= end_date]

    if not dates:
        print(f"Error: No dates found in range {start_date} to {end_date}")
        return

    print(f"Selected dates: {dates[0]} to {dates[-1]} ({len(dates)} days)")

    # Split into train/val/test by percentage
    n_days = len(dates)
    n_test = max(1, int(n_days * args.test_pct)) if args.test_pct > 0 else 0
    n_val = max(1, int(n_days * args.val_pct)) if args.val_pct > 0 else 0
    n_train = n_days - n_val - n_test

    if n_train < 1:
        print(f"Error: Not enough days for training. Have {n_days}, need at least 1 for train")
        return

    # Chronological split: train | val | test
    train_dates = dates[:n_train]
    val_dates = dates[n_train:n_train + n_val]
    test_dates = dates[n_train + n_val:]

    print(f"Train: {len(train_dates)} days ({train_dates[0]} to {train_dates[-1]})")
    if val_dates:
        print(f"Val:   {len(val_dates)} days ({val_dates[0]} to {val_dates[-1]})")
    if test_dates:
        print(f"Test:  {len(test_dates)} days ({test_dates[0]} to {test_dates[-1]})")

    # Helper to create dataset with consistent params
    def make_dataset(start_date: str, end_date: str, subsample_rate: float = 1.0, shuffle: bool = True):
        return MmapDataset(
            data_dir=args.data_dir,
            window_size=args.window_size,
            batch_size=args.batch_size,
            subsample_rate=subsample_rate,
            start_date=start_date,
            end_date=end_date,
            shuffle_days=shuffle,
        )

    # Create dataset to get num_features
    train_dataset = make_dataset(train_dates[0], train_dates[-1], args.subsample_rate)

    # Wait for first batch to determine feature count
    print("Loading first batch to determine feature count...")
    for x, y in train_dataset:
        num_features = x.shape[2]
        print(f"Features: {num_features}, Coins: {x.shape[1]}, Window: {x.shape[3]}")
        break

    # Create model
    model = MultiHorizonTCN(
        num_features=num_features,
        num_coins=NUM_COINS,
        num_horizons=NUM_HORIZONS,
        hidden_dim=args.hidden_dim,
        tcn_layers=args.tcn_layers,
        kernel_size=args.kernel_size,
        head_hidden_dim=args.head_hidden_dim,
        dropout=args.dropout,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # Optionally compile model for faster training
    if args.compile:
        model = compile_model(model)
        print("Model compiled with torch.compile")

    # Create optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Create loss function with horizon weighting
    # Longer horizons have larger target variance, so weight them to equalize impact
    # These weights are roughly proportional to sqrt(horizon_time) to normalize variance
    # IMPORTANT: Normalize so weights average to 1, otherwise negative log_std gets amplified
    raw_weights = [1.0, 1.7, 2.4, 3.5, 5.5, 9.5, 13.4]  # sqrt ratio of horizon times
    weight_sum = sum(raw_weights)
    horizon_weights = [w / weight_sum for w in raw_weights]
    criterion = GaussianNLLLoss(horizon_weights=horizon_weights)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Training loop
    best_val_loss = float('inf')

    for epoch in range(1, args.epochs + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"{'='*60}")

        # Train - create fresh dataset each epoch for shuffling
        train_dataset = make_dataset(train_dates[0], train_dates[-1], args.subsample_rate)
        start_time = time.time()
        train_metrics = train_epoch(model, train_dataset, optimizer, criterion, device, args.grad_clip, prefetch_batches=args.prefetch_batches)
        train_time = time.time() - start_time

        print(f"Train: loss={train_metrics['loss']:.6f}, "
              f"samples={train_metrics['samples']:,}, "
              f"time={train_time:.1f}s, "
              f"throughput={train_metrics['samples']/train_time:.0f} samples/s")

        # Validate
        if val_dates:
            val_dataset = make_dataset(val_dates[0], val_dates[-1], min(1.0, args.subsample_rate * 2), shuffle=False)

            start_time = time.time()
            val_metrics = evaluate(model, val_dataset, criterion, device, args.prefetch_batches)
            val_time = time.time() - start_time

            print(f"Val:   loss={val_metrics['loss']:.6f}, "
                  f"samples={val_metrics['samples']:,}, "
                  f"time={val_time:.1f}s")

            # Print metrics matrix
            print_metrics_matrix(val_metrics, "Val")

            # Check for best model
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_metrics['loss'],
                    'args': vars(args),
                }, output_dir / 'best_model.pt')
                print(f"  -> New best model saved!")

        # Update learning rate
        scheduler.step()
        print(f"LR: {scheduler.get_last_lr()[0]:.2e}")

        # Save checkpoint
        if epoch % args.save_every == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'args': vars(args),
            }, output_dir / f'checkpoint_epoch_{epoch}.pt')

        # Clear caches between epochs to prevent memory buildup
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    print(f"\nTraining complete. Best validation loss: {best_val_loss:.6f}")

    # Final test evaluation (only once, using best model)
    if test_dates:
        print(f"\n{'='*60}")
        print("Final Test Evaluation (using best model)")
        print(f"{'='*60}")

        # Load best model
        best_ckpt = torch.load(output_dir / 'best_model.pt', weights_only=False)
        model.load_state_dict(best_ckpt['model_state_dict'])

        test_dataset = make_dataset(test_dates[0], test_dates[-1], 1.0, shuffle=False)  # Use all test data

        start_time = time.time()
        test_metrics = evaluate(model, test_dataset, criterion, device, args.prefetch_batches)
        test_time = time.time() - start_time

        print(f"Test:  loss={test_metrics['loss']:.6f}, "
              f"samples={test_metrics['samples']:,}, "
              f"time={test_time:.1f}s")

        # Print full metrics matrix for test set
        print_metrics_matrix(test_metrics, "Test")


if __name__ == '__main__':
    train_multi_horizon_cli()
