"""Mmap-based dataset for npy files.

Uses memory-mapped numpy arrays for near-instant loading.
The OS handles paging from SSD as needed.
"""

import gc
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import IterableDataset

COINS = ['BTC-USDT', 'ETH-USDT', 'SOL-USDT', 'XRP-USDT', 'LINK-USDT', 'LTC-USDT', 'BNB-USDT']
COIN_TO_IDX = {coin: idx for idx, coin in enumerate(COINS)}
NUM_COINS = len(COINS)

# Tick rate: 100ms per tick = 10 ticks/second
TICK_MS = 100
TICKS_PER_SECOND = 1000 // TICK_MS

# Forward horizon targets in ticks
HORIZON_OFFSETS = np.array([
    10 * TICKS_PER_SECOND,    # 10s  = 100 ticks
    30 * TICKS_PER_SECOND,    # 30s  = 300 ticks
    60 * TICKS_PER_SECOND,    # 1m   = 600 ticks
    120 * TICKS_PER_SECOND,   # 2m   = 1200 ticks
    300 * TICKS_PER_SECOND,   # 5m   = 3000 ticks
    900 * TICKS_PER_SECOND,   # 15m  = 9000 ticks
    1800 * TICKS_PER_SECOND,  # 30m  = 18000 ticks
], dtype=np.int32)
HORIZON_NAMES = ['fwd_10s', 'fwd_30s', 'fwd_1m', 'fwd_2m', 'fwd_5m', 'fwd_15m', 'fwd_30m']
NUM_HORIZONS = len(HORIZON_OFFSETS)
MAX_HORIZON = int(HORIZON_OFFSETS.max())

# Column indices in npy files (after conversion from parquet)
# Order: timestamp, coin_id, hour_sin, hour_cos, day_sin, day_cos, log_ret_1s, ...
COL_TIMESTAMP = 0
COL_COIN_ID = 1
COL_LOG_RET_1S = 6  # log_ret_1s for target computation
FEATURE_START_COL = 2  # Features start after timestamp and coin_id


def mmap_day(date_dir: Path) -> dict[str, np.memmap] | None:
    """Memory-map all coin files for a day.

    Returns dict mapping coin name to mmap array, or None if no files exist.
    """
    mmaps = {}
    for coin in COINS:
        path = date_dir / f"{coin}.npy"
        if path.exists():
            mmaps[coin] = np.load(str(path), mmap_mode='r')
    return mmaps if mmaps else None


def compute_targets_from_mmap(
    log_rets: np.ndarray,
    target_noise: float = 1e-6,
) -> np.ndarray:
    """Compute forward returns using cumsum.

    Args:
        log_rets: (rows,) array of log returns
        target_noise: small noise to add to targets

    Returns:
        targets: (rows, num_horizons) array
    """
    rows = len(log_rets)
    cumsum = np.zeros(rows + 1, dtype=np.float32)
    cumsum[1:] = np.cumsum(log_rets)

    targets = np.zeros((rows, NUM_HORIZONS), dtype=np.float32)

    for h_idx, offset in enumerate(HORIZON_OFFSETS):
        valid_end = rows - offset - 1
        if valid_end > 0:
            targets[:valid_end, h_idx] = cumsum[1 + offset:1 + offset + valid_end] - cumsum[1:1 + valid_end]

    if target_noise > 0:
        targets = targets + np.random.randn(*targets.shape).astype(np.float32) * target_noise

    return targets


class MmapDataset(IterableDataset):
    """Memory-mapped dataset for npy files.

    Each day has 7 coin files. Features are loaded via mmap (near-instant).
    Targets are computed on-the-fly from log_ret_1s column.
    """

    def __init__(
        self,
        data_dir: str = '/data/okx',
        window_size: int = 100,
        batch_size: int = 256,
        subsample_rate: float = 1.0,
        start_date: str | None = None,
        end_date: str | None = None,
        shuffle_days: bool = True,
    ):
        self.data_dir = Path(data_dir)
        self.window_size = window_size
        self.batch_size = batch_size
        self.subsample_rate = subsample_rate
        self.shuffle_days = shuffle_days

        # Discover dates
        self.dates = sorted([
            d.name for d in self.data_dir.iterdir()
            if d.is_dir() and d.name.isdigit()
        ])

        if start_date:
            self.dates = [d for d in self.dates if d >= start_date]
        if end_date:
            self.dates = [d for d in self.dates if d <= end_date]

        # Get num_features from first file
        self._num_features = None
        if self.dates:
            for coin in COINS:
                path = self.data_dir / self.dates[0] / f"{coin}.npy"
                if path.exists():
                    arr = np.load(str(path), mmap_mode='r')
                    # Total columns minus timestamp and coin_id
                    self._num_features = arr.shape[1] - FEATURE_START_COL
                    break

    @property
    def num_features(self) -> int:
        return self._num_features or 0

    @property
    def num_coins(self) -> int:
        return NUM_COINS

    @property
    def num_horizons(self) -> int:
        return NUM_HORIZONS

    def _yield_day_batches(self, date: str):
        """Yield batches from a single day using mmap."""
        mmaps = mmap_day(self.data_dir / date)
        if mmaps is None:
            return

        try:
            # Get row count from first coin
            first_coin = next(iter(mmaps.values()))
            num_rows = first_coin.shape[0]
            num_features = first_coin.shape[1] - FEATURE_START_COL

            num_samples = num_rows - self.window_size - MAX_HORIZON
            if num_samples <= 0:
                return

            stride = max(1, int(1.0 / self.subsample_rate)) if self.subsample_rate < 1.0 else 1

            # Compute targets for all coins (batch compute once per day)
            # Shape: (coins, rows, horizons)
            all_targets = np.zeros((NUM_COINS, num_rows, NUM_HORIZONS), dtype=np.float32)
            for coin_idx, coin in enumerate(COINS):
                if coin in mmaps:
                    log_rets = mmaps[coin][:, COL_LOG_RET_1S]
                    all_targets[coin_idx] = compute_targets_from_mmap(log_rets)

            # Yield batches
            for start in range(0, num_samples, self.batch_size * stride):
                end = min(start + self.batch_size * stride, num_samples)
                indices = np.arange(start, end, stride)
                actual_batch_size = len(indices)

                if actual_batch_size == 0:
                    continue

                # Build windows: (batch, coins, features, window)
                batch_x = np.zeros((actual_batch_size, NUM_COINS, num_features, self.window_size), dtype=np.float32)
                batch_y = np.zeros((actual_batch_size, NUM_COINS, NUM_HORIZONS), dtype=np.float32)

                for coin_idx, coin in enumerate(COINS):
                    if coin not in mmaps:
                        continue

                    arr = mmaps[coin]
                    features = arr[:, FEATURE_START_COL:]  # Skip timestamp and coin_id

                    for batch_idx, sample_idx in enumerate(indices):
                        # Window: [sample_idx : sample_idx + window_size]
                        window_end = sample_idx + self.window_size
                        batch_x[batch_idx, coin_idx] = features[sample_idx:window_end].T

                        # Target at window end
                        batch_y[batch_idx, coin_idx] = all_targets[coin_idx, window_end - 1]

                yield torch.from_numpy(batch_x), torch.from_numpy(batch_y)

            # Explicitly free the large targets array after yielding all batches
            del all_targets
        finally:
            # Explicitly delete mmap references to allow file handles to close
            for mmap in mmaps.values():
                del mmap
            mmaps.clear()

    def __iter__(self):
        dates = self.dates.copy()
        if self.shuffle_days:
            np.random.shuffle(dates)

        # Partition across workers
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            dates = dates[worker_info.id::worker_info.num_workers]

        for date in dates:
            yield from self._yield_day_batches(date)
            # Force garbage collection after each day to reclaim large arrays
            gc.collect()


# Backwards compatibility alias
StreamingDataset = MmapDataset
PrefetchingDataset = MmapDataset


if __name__ == '__main__':
    import time as time_mod

    print("Testing MmapDataset with /data/okx...")

    ds = MmapDataset(
        data_dir='/data/okx',
        window_size=100,
        batch_size=2048,
        subsample_rate=0.1,
        start_date='20250601',
        end_date='20250603',
    )

    print(f"Dates: {ds.dates[:5]}... ({len(ds.dates)} total)")
    print(f"Features: {ds.num_features}")

    print("\nIterating...")
    start = time_mod.time()
    total_samples = 0
    first_batch = None

    for i, (x, y) in enumerate(ds):
        total_samples += x.shape[0]
        if first_batch is None:
            first_batch = (x, y)
        if i < 3:
            print(f"Batch {i}: x={x.shape}, y={y.shape}")
        elif i == 3:
            print("...")

    elapsed = time_mod.time() - start
    print(f"\nTotal: {total_samples:,} samples in {elapsed:.1f}s ({total_samples/elapsed:,.0f} samples/s)")

    if first_batch is not None:
        x, y = first_batch
        print(f"\nSample shapes: x={x.shape}, y={y.shape}")
        print(f"x range: [{x.min():.4f}, {x.max():.4f}]")
        print(f"y range: [{y.min():.6f}, {y.max():.6f}]")
