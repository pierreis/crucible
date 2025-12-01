# Train App

Multi-horizon training application for time series forecasting with N-HiTS and ResNet-1D models.

## Installation

The app is installed as part of the Crucible workspace:

```bash
cd /home/pmatri/Documents/Work/crucible
uv sync --all-packages
```

## Usage

### Command Line Interface

```bash
# Show help
uv run train-multi-horizon --help

# Train on a single parquet file
uv run train-multi-horizon --data /path/to/data.parquet --save-path model.pt

# Train with pattern-based loading (multiple files)
uv run train-multi-horizon \
  --pattern "data/[YYYYMMDD]/[instrument].parquet" \
  --target-instrument BTC-USDT \
  --reference-instrument BTC-USDT \
  --train-start 20230101 \
  --train-end 20230630 \
  --val-start 20230701 \
  --val-end 20230831 \
  --test-start 20230901 \
  --test-end 20230930 \
  --save-path btc_model.pt
```

### Python API

```python
from train.multi_horizon_nhits import MultiHorizonConfig
from train.train_multi_horizon import train_multi_horizon

# Configure model
config = MultiHorizonConfig(
    input_size=512,
    horizons=[10, 20, 30, 45, 60, 120, 300, 600, 900],  # seconds
    data_interval_seconds=5,
    hidden_size=512,
    batch_size=64,
    learning_rate=1e-3,
    max_epochs=20
)

# Train
history = train_multi_horizon(
    data_path="data.parquet",
    config=config,
    save_path="model.pt"
)
```

## Features

- **Multi-Horizon Forecasting**: Predict at multiple time horizons simultaneously
- **Two Model Architectures**:
  - N-HiTS with quantile prediction (default)
  - ResNet-1D with Gaussian head (`--use-gaussian-head`)
- **Cross-Coin Features**: Add reference instrument features for better predictions
- **Data Caching**: Preprocessed data caching for faster training iterations
- **Memory-Mapped Files**: Low RAM usage with `--use-memmap`
- **Multi-Instrument Training**: Fair sampling across multiple instruments
- **GPU Acceleration**: Automatic CUDA/MPS detection

## Model Architectures

### N-HiTS (Quantile Head)
- Multi-stack hierarchical interpolation
- Quantile regression for uncertainty estimation
- Default configuration

### ResNet-1D (Gaussian Head)
- Causal 1D convolutions with residual connections
- Predicts mean and variance
- Use with `--use-gaussian-head` flag

## Testing

```bash
# Test imports
uv run python -c "from train.multi_horizon_nhits import MultiHorizonConfig; print('✓ OK')"

# Test CLI
uv run train-multi-horizon --help

# Run model test
uv run python -c "
from train.multi_horizon_nhits import MultiHorizonConfig, MultiHorizonNHITS
import torch

config = MultiHorizonConfig(input_size=128)
model = MultiHorizonNHITS(config)
batch = torch.randn(4, 128)
output = model(batch)
print(f'✓ Model works: {len(output)} horizons')
"
```

## Project Structure

```
train/
├── __init__.py                  # Package initialization
├── cli_train_multi_horizon.py   # CLI interface
├── data_loader.py               # Data loading utilities
├── multi_horizon_nhits.py       # Model architectures and configs
├── train_multi_horizon.py       # Training logic
└── utils.py                     # Utility functions
```

## Dependencies

- PyTorch >= 2.0.0
- NumPy >= 1.24.0
- Polars >= 0.19.0

All dependencies are automatically installed with `uv sync`.


