"""Optuna hyperparameter tuning for multi-horizon model.

Usage:
    uv run tune-multi-horizon --n-trials 50 --max-batches 500
"""

import argparse
import gc
import time
from pathlib import Path
from typing import Iterator

import optuna
import torch
import torch.nn as nn
from torch.optim import AdamW

from train.util.dataset import MmapDataset, NUM_HORIZONS, NUM_COINS
from train.model.tcn import MultiHorizonTCN, GaussianNLLLoss, compile_model


def gpu_prefetch(dataloader, device: torch.device, prefetch_batches: int = 2) -> Iterator:
    """Prefetch batches to GPU with background CPU loading.

    Uses a thread to load batches on CPU while GPU processes current batch.
    Keeps `prefetch_batches` batches queued on GPU.

    IMPORTANT: Always fully consume this iterator or break cleanly to avoid GPU memory leaks.
    """
    from queue import Queue, Empty
    from threading import Thread, Event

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
    max_batches: int,
    grad_clip: float,
    prefetch_batches: int = 1,
) -> float:
    """Train for one epoch (or max_batches)."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    prefetcher = gpu_prefetch(dataset, device, prefetch_batches)
    try:
        for i, (x, y) in enumerate(prefetcher):
            if i >= max_batches:
                break

            batch_size = x.shape[0]
            optimizer.zero_grad()
            means, log_stds = model(x)
            loss = criterion(means, log_stds, y)

            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            # Explicit cleanup of batch tensors
            del x, y, means, log_stds, loss
    finally:
        # Ensure prefetcher cleanup runs even on early break
        prefetcher.close()

    return total_loss / total_samples if total_samples > 0 else float('inf')


def evaluate(
    model: nn.Module,
    dataset: MmapDataset,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int,
    prefetch_batches: int = 2,
) -> float:
    """Evaluate model."""
    model.eval()
    total_loss = 0.0
    total_samples = 0

    prefetcher = gpu_prefetch(dataset, device, prefetch_batches)
    try:
        with torch.no_grad():
            for i, (x, y) in enumerate(prefetcher):
                if i >= max_batches:
                    break

                batch_size = x.shape[0]
                means, log_stds = model(x)
                loss = criterion(means, log_stds, y)

                total_loss += loss.item() * batch_size
                total_samples += batch_size

                # Explicit cleanup of batch tensors
                del x, y, means, log_stds, loss
    finally:
        # Ensure prefetcher cleanup runs even on early break
        prefetcher.close()

    return total_loss / total_samples if total_samples > 0 else float('inf')


def create_objective(
    data_dir: str,
    train_dates: list[str],
    val_dates: list[str],
    num_features: int,
    device: torch.device,
    max_batches_train: int,
    max_batches_val: int,
    epochs_per_trial: int,
    batch_size: int,
    window_size: int,
    subsample_rate: float,
    prefetch_batches: int = 2,
    verbose: bool = False,
    use_compile: bool = False,
):
    """Create an Optuna objective function."""

    # Criterion (same for all trials)
    raw_weights = [1.0, 1.7, 2.4, 3.5, 5.5, 9.5, 13.4]
    weight_sum = sum(raw_weights)
    horizon_weights = [w / weight_sum for w in raw_weights]
    criterion = GaussianNLLLoss(horizon_weights=horizon_weights)

    def objective(trial: optuna.Trial) -> float:
        trial_start = time.time()
        if verbose:
            print(f"\n[Trial {trial.number}] Starting...")

        # Sample hyperparameters
        hidden_dim = trial.suggest_categorical('hidden_dim', [64, 128, 256])
        tcn_layers = trial.suggest_int('tcn_layers', 2, 6)
        kernel_size = trial.suggest_categorical('kernel_size', [3, 5, 7])
        head_hidden_dim = trial.suggest_categorical('head_hidden_dim', [32, 64, 128])
        dropout = trial.suggest_float('dropout', 0.0, 0.3)
        lr = trial.suggest_float('lr', 1e-5, 1e-2, log=True)
        weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-2, log=True)
        grad_clip = trial.suggest_float('grad_clip', 0.5, 2.0)

        # Create model
        model = MultiHorizonTCN(
            num_features=num_features,
            num_coins=NUM_COINS,
            num_horizons=NUM_HORIZONS,
            hidden_dim=hidden_dim,
            tcn_layers=tcn_layers,
            kernel_size=kernel_size,
            head_hidden_dim=head_hidden_dim,
            dropout=dropout,
        ).to(device)

        # Optionally compile model for faster training
        if use_compile:
            model = compile_model(model)

        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        if verbose:
            print(f"  hidden_dim={hidden_dim}, tcn_layers={tcn_layers}, kernel={kernel_size}, "
                  f"lr={lr:.2e}, dropout={dropout:.2f}")

        # Train for a few epochs
        best_val_loss = float('inf')
        for epoch in range(epochs_per_trial):
            # Create fresh datasets each epoch (mmap is instant)
            train_ds = MmapDataset(
                data_dir=data_dir,
                window_size=window_size,
                batch_size=batch_size,
                subsample_rate=subsample_rate,
                start_date=train_dates[0],
                end_date=train_dates[-1],
                shuffle_days=True,
            )
            val_ds = MmapDataset(
                data_dir=data_dir,
                window_size=window_size,
                batch_size=batch_size,
                subsample_rate=1.0,  # Full validation
                start_date=val_dates[0],
                end_date=val_dates[-1],
                shuffle_days=False,
            )

            train_loss = train_epoch(model, train_ds, optimizer, criterion, device, max_batches_train, grad_clip, prefetch_batches)
            val_loss = evaluate(model, val_ds, criterion, device, max_batches_val, prefetch_batches)

            best_val_loss = min(best_val_loss, val_loss)

            # Report for pruning
            trial.report(val_loss, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

            if verbose:
                print(f"  [Trial {trial.number}] Epoch {epoch+1} train={train_loss:.4f} val={val_loss:.4f}")

        if verbose:
            elapsed = time.time() - trial_start
            print(f"[Trial {trial.number}] Finished in {elapsed:.1f}s, best_val_loss={best_val_loss:.4f}")

        # Clean up memory between trials
        del model, optimizer
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        return best_val_loss

    return objective


def tune_cli():
    parser = argparse.ArgumentParser(description='Tune multi-horizon model hyperparameters')

    # Data arguments
    parser.add_argument('--data-dir', type=str, default='/data/okx',
                        help='Path to data directory')
    parser.add_argument('--start-date', type=str, default=None,
                        help='Start date (YYYYMMDD)')
    parser.add_argument('--end-date', type=str, default=None,
                        help='End date (YYYYMMDD)')
    parser.add_argument('--val-split', type=float, default=0.15,
                        help='Fraction of data for validation')

    # Tuning arguments
    parser.add_argument('--n-trials', type=int, default=50,
                        help='Number of Optuna trials')
    parser.add_argument('--epochs-per-trial', type=int, default=3,
                        help='Epochs per trial')
    parser.add_argument('--max-batches-train', type=int, default=1000,
                        help='Max batches per training epoch')
    parser.add_argument('--max-batches-val', type=int, default=200,
                        help='Max batches for validation')
    parser.add_argument('--verbose', action='store_true',
                        help='Enable verbose logging during trials')
    parser.add_argument('--study-name', type=str, default='multi_horizon_tcn',
                        help='Optuna study name')
    parser.add_argument('--storage', type=str, default=None,
                        help='Optuna storage URL (e.g., sqlite:///tuning.db)')

    # Fixed hyperparameters
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--window-size', type=int, default=100)
    parser.add_argument('--subsample-rate', type=float, default=0.1)
    parser.add_argument('--prefetch-batches', type=int, default=2,
                        help='Number of batches to prefetch on GPU (0 to disable)')
    parser.add_argument('--compile', action='store_true',
                        help='Use torch.compile for faster training (requires compatible system)')

    args = parser.parse_args()

    # Enable TF32 for faster float32 matmul on Ampere+ GPUs
    torch.set_float32_matmul_precision("high")

    device = get_device()
    print(f"Using device: {device}")

    # Discover dates
    data_dir = Path(args.data_dir)
    all_dates = sorted([
        d.name for d in data_dir.iterdir()
        if d.is_dir() and d.name.isdigit()
    ])

    if args.start_date:
        all_dates = [d for d in all_dates if d >= args.start_date]
    if args.end_date:
        all_dates = [d for d in all_dates if d <= args.end_date]

    if len(all_dates) < 3:
        print(f"Error: Need at least 3 days of data, found {len(all_dates)}")
        return

    # Split dates
    n_val = max(1, int(len(all_dates) * args.val_split))
    train_dates = all_dates[:-n_val]
    val_dates = all_dates[-n_val:]

    print(f"Train: {len(train_dates)} days ({train_dates[0]} to {train_dates[-1]})")
    print(f"Val:   {len(val_dates)} days ({val_dates[0]} to {val_dates[-1]})")

    # Get num_features
    temp_ds = MmapDataset(
        data_dir=args.data_dir,
        start_date=train_dates[0],
        end_date=train_dates[0],
    )
    num_features = temp_ds.num_features
    print(f"Features: {num_features}")

    # Create study
    sampler = optuna.samplers.TPESampler(seed=42)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)

    study = optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        direction='minimize',
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    objective = create_objective(
        data_dir=args.data_dir,
        train_dates=train_dates,
        val_dates=val_dates,
        num_features=num_features,
        device=device,
        max_batches_train=args.max_batches_train,
        max_batches_val=args.max_batches_val,
        epochs_per_trial=args.epochs_per_trial,
        batch_size=args.batch_size,
        window_size=args.window_size,
        subsample_rate=args.subsample_rate,
        prefetch_batches=args.prefetch_batches,
        verbose=args.verbose,
        use_compile=args.compile,
    )

    print(f"\nStarting {args.n_trials} trials...")
    print(f"  {args.max_batches_train} train batches/epoch")
    print(f"  {args.max_batches_val} val batches")
    print(f"  {args.epochs_per_trial} epochs/trial")
    print()

    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=True)

    # Print results
    print("\n" + "=" * 60)
    print("Tuning Complete")
    print("=" * 60)

    print(f"\nBest trial: {study.best_trial.number}")
    print(f"Best val loss: {study.best_value:.6f}")
    print("\nBest hyperparameters:")
    for key, value in study.best_params.items():
        print(f"  --{key.replace('_', '-')}={value}")

    # Print command to run with best params
    print("\nRun full training with:")
    cmd_parts = ["uv run train-multi-horizon"]
    for key, value in study.best_params.items():
        cmd_parts.append(f"--{key.replace('_', '-')}={value}")
    print(" ".join(cmd_parts))


if __name__ == '__main__':
    tune_cli()
