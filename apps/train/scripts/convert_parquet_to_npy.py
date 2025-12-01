#!/usr/bin/env python3
"""Parallel parquet-to-npy conversion for mmap-based data loading."""

import numpy as np
import polars as pl
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time
import os

# Same coin list as dataset.py
COINS = ['BTC-USDT', 'ETH-USDT', 'SOL-USDT', 'XRP-USDT', 'LINK-USDT', 'LTC-USDT', 'BNB-USDT']
COIN_TO_IDX = {coin: idx for idx, coin in enumerate(COINS)}

SRC_ROOT = Path.home() / "mnt/truenas/work/Block7/Data/okx/features.regen"
DST_ROOT = Path("/data/okx")
MIN_DATE = "20250601"


def convert_one(src_path: Path, dst_path: Path) -> tuple[str, float, float]:
    """Convert a single parquet file to npy."""
    start = time.perf_counter()

    df = pl.read_parquet(src_path)
    src_mb = src_path.stat().st_size / 1e6

    # Convert timestamp to epoch ns, instrument to coin_id, drop exchange
    df = df.with_columns([
        pl.col('timestamp').dt.epoch('ns').alias('timestamp'),
        pl.col('instrument').replace_strict(COIN_TO_IDX).cast(pl.Float32).alias('coin_id'),
    ]).drop(['exchange', 'instrument'])

    arr = df.to_numpy().astype(np.float32)
    np.nan_to_num(arr, copy=False, nan=0.0)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(dst_path, arr)

    elapsed = time.perf_counter() - start
    return str(src_path), elapsed, src_mb


def main():
    # Find all dates >= MIN_DATE
    dates = sorted([
        d.name for d in SRC_ROOT.iterdir()
        if d.is_dir() and d.name.isdigit() and d.name >= MIN_DATE
    ])

    print(f"Found {len(dates)} dates >= {MIN_DATE}")

    # Build task list: (src_path, dst_path)
    tasks = []
    skipped = 0
    for date in dates:
        for coin in COINS:
            src = SRC_ROOT / date / f"{coin}.parquet"
            dst = DST_ROOT / date / f"{coin}.npy"
            if not src.exists():
                continue
            if dst.exists():
                skipped += 1
                continue
            tasks.append((src, dst))

    print(f"Tasks: {len(tasks)} to convert, {skipped} already exist")

    if not tasks:
        print("Nothing to do.")
        return

    # Parallel conversion
    num_workers = min(os.cpu_count() or 4, 8)  # Cap at 8 to avoid memory pressure
    print(f"Using {num_workers} workers")

    total_mb = 0.0
    total_time = 0.0
    completed = 0
    start_all = time.perf_counter()

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(convert_one, src, dst): (src, dst) for src, dst in tasks}

        for future in as_completed(futures):
            src, dst = futures[future]
            try:
                path, elapsed, mb = future.result()
                total_mb += mb
                total_time += elapsed
                completed += 1
                # Log every file
                print(f"[{completed}/{len(tasks)}] {Path(path).parent.name}/{Path(path).name} -> {elapsed:.2f}s ({mb:.1f} MB)")
            except Exception as e:
                print(f"ERROR: {src} -> {e}")

    wall = time.perf_counter() - start_all
    print(f"\nDone: {completed} files, {total_mb:.0f} MB in {wall:.1f}s ({total_mb/wall:.1f} MB/s)")


if __name__ == "__main__":
    main()
