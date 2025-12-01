import torch
import torch.nn as nn
from torch import Tensor


class CausalConv1d(nn.Module):
    """Causal convolution: output at time t only depends on inputs at time <= t.

    Uses depthwise separable convolution for parameter efficiency:
    1. Depthwise conv: looks at time, doesn't mix channels (groups=in_channels)
    2. Pointwise conv: mixes channels, doesn't look at time (kernel_size=1)

    This allows doubling network depth/width for the same parameter cost.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        use_depthwise_separable: bool = True,
    ):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.use_depthwise_separable = use_depthwise_separable

        if use_depthwise_separable:
            # Depthwise separable convolution
            self.conv = nn.Sequential(
                # 1. Depthwise: spatial conv, doesn't mix channels
                nn.Conv1d(
                    in_channels,
                    in_channels,
                    kernel_size,
                    dilation=dilation,
                    padding=self.padding,
                    groups=in_channels,
                ),
                # 2. Pointwise: mixes channels, doesn't look at time
                nn.Conv1d(in_channels, out_channels, 1),
            )
        else:
            # Standard convolution
            self.conv = nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                dilation=dilation,
                padding=self.padding,
            )

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch, channels, seq_len)
        out = self.conv(x)
        # Remove future padding to maintain causality
        if self.padding > 0:
            out = out[:, :, :-self.padding].contiguous()
        return out


class TemporalBlock(nn.Module):
    """A single TCN block with residual connection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.norm1 = nn.LayerNorm(out_channels)
        self.norm2 = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

        # Residual connection with 1x1 conv if dimensions change
        self.residual = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch, channels, seq_len)
        residual = self.residual(x)

        out = self.conv1(x)
        out = out.transpose(1, 2).contiguous()  # (batch, seq_len, channels) for LayerNorm
        out = self.norm1(out)
        out = out.transpose(1, 2).contiguous()  # back to (batch, channels, seq_len)
        out = self.activation(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = out.transpose(1, 2).contiguous()
        out = self.norm2(out)
        out = out.transpose(1, 2).contiguous()
        out = self.activation(out)
        out = self.dropout(out)

        return out + residual


class TCNEncoder(nn.Module):
    """Temporal Convolutional Network encoder."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_layers: int,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        layers = []
        for i in range(num_layers):
            dilation = 2 ** i
            in_ch = in_channels if i == 0 else hidden_channels
            layers.append(
                TemporalBlock(in_ch, hidden_channels, kernel_size, dilation, dropout)
            )
        self.network = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch, in_channels, seq_len)
        # returns: (batch, hidden_channels, seq_len)
        return self.network(x)


class VectorizedGaussianHead(nn.Module):
    """Predicts ALL horizons for all coins in a single pass.

    This replaces the previous approach of having separate heads for each
    (coin, horizon) pair, reducing 84 operations to 1 matrix multiplication.
    """

    def __init__(
        self,
        in_features: int,
        num_horizons: int,
        head_hidden_dim: int = 64,
        dropout: float = 0.1,
        min_std: float = 1e-4,
        max_std: float = 1.0,
    ):
        super().__init__()
        self.num_horizons = num_horizons
        # Store as plain floats to avoid graph breaks in torch.compile
        import math
        self.min_log_std = math.log(min_std)
        self.max_log_std = math.log(max_std)

        # Predict (Mean + LogStd) for every horizon at once
        # Output dim = num_horizons * 2
        self.net = nn.Sequential(
            nn.Linear(in_features, head_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, num_horizons * 2),
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        # x shape: (batch, num_coins, hidden_dim)

        # 1. Project to output
        out = self.net(x)  # (batch, num_coins, num_horizons * 2)

        # 2. Reshape to separate horizons and stats
        # Shape: (batch, num_coins, num_horizons, 2)
        out = out.reshape(x.shape[0], x.shape[1], self.num_horizons, 2)

        # 3. Split into mean and log_std
        mean = out[..., 0]  # (batch, num_coins, num_horizons)
        log_std = out[..., 1]  # (batch, num_coins, num_horizons)

        # 4. Clamp log_std to reasonable range
        log_std = torch.clamp(log_std, self.min_log_std, self.max_log_std)

        return mean, log_std


class MultiHorizonTCN(nn.Module):
    """Multi-horizon return prediction model using TCN with Gaussian outputs.

    Architecture:
    1. Per-coin TCN encoders (shared weights across coins)
    2. Cross-coin attention/fusion
    3. Separate Gaussian prediction heads for each (coin, horizon) pair
       Total heads = num_coins × num_horizons
    """

    def __init__(
        self,
        num_features: int,
        num_coins: int,
        num_horizons: int,
        hidden_dim: int = 128,
        tcn_layers: int = 4,
        kernel_size: int = 3,
        head_hidden_dim: int = 64,
        dropout: float = 0.1,
        share_encoder: bool = True,
        min_std: float = 1e-4,
        max_std: float = 1.0,
    ):
        super().__init__()
        self.num_features = num_features
        self.num_coins = num_coins
        self.num_horizons = num_horizons
        self.hidden_dim = hidden_dim
        self.share_encoder = share_encoder

        # Input projection
        self.input_proj = nn.Linear(num_features, hidden_dim)

        # TCN encoder(s)
        if share_encoder:
            self.encoder = TCNEncoder(
                hidden_dim, hidden_dim, tcn_layers, kernel_size, dropout
            )
        else:
            self.encoders = nn.ModuleList([
                TCNEncoder(hidden_dim, hidden_dim, tcn_layers, kernel_size, dropout)
                for _ in range(num_coins)
            ])

        # Cross-coin attention
        self.cross_coin_attn = nn.MultiheadAttention(
            hidden_dim, num_heads=4, dropout=dropout, batch_first=True
        )
        self.cross_coin_norm = nn.LayerNorm(hidden_dim)

        # Vectorized Gaussian head: predicts all horizons in one pass
        # By sharing weights across coins, the model learns universal market patterns
        self.head = VectorizedGaussianHead(
            in_features=hidden_dim,
            num_horizons=num_horizons,
            head_hidden_dim=head_hidden_dim,
            dropout=dropout,
            min_std=min_std,
            max_std=max_std,
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """
        Args:
            x: (batch, num_coins, num_features, window_size)

        Returns:
            means: (batch, num_coins, num_horizons)
            log_stds: (batch, num_coins, num_horizons)
        """
        batch_size, num_coins, num_features, window_size = x.shape

        # Reshape for processing: (batch * num_coins, num_features, window_size)
        x = x.reshape(batch_size * num_coins, num_features, window_size)

        # Project input features
        # (batch * num_coins, window_size, num_features) -> (batch * num_coins, window_size, hidden_dim)
        x = x.transpose(1, 2).contiguous()  # (batch * coins, window, features)
        x = self.input_proj(x)  # (batch * coins, window, hidden)
        x = x.transpose(1, 2).contiguous()  # (batch * coins, hidden, window)

        # Apply TCN encoder
        if self.share_encoder:
            x = self.encoder(x)  # (batch * coins, hidden, window)
        else:
            # Apply per-coin encoders
            x = x.reshape(batch_size, num_coins, self.hidden_dim, window_size)
            encoded = []
            for i in range(num_coins):
                coin_x = x[:, i]  # (batch, hidden, window)
                encoded.append(self.encoders[i](coin_x))
            x = torch.stack(encoded, dim=1)  # (batch, coins, hidden, window)
            x = x.reshape(batch_size * num_coins, self.hidden_dim, window_size)

        # Take the last timestep output (most recent)
        x = x[:, :, -1]  # (batch * coins, hidden)

        # Reshape for cross-coin attention: (batch, num_coins, hidden)
        x = x.reshape(batch_size, num_coins, self.hidden_dim)

        # Cross-coin attention
        attn_out, _ = self.cross_coin_attn(x, x, x)
        x = self.cross_coin_norm(x + attn_out)  # (batch, num_coins, hidden)

        # Apply vectorized Gaussian head (single pass for all coins and horizons)
        means, log_stds = self.head(x)  # (batch, num_coins, num_horizons)

        return means, log_stds


class GaussianNLLLoss(nn.Module):
    """Gaussian negative log-likelihood loss for multi-horizon prediction.

    Uses horizon weights to equalize loss impact across different horizons.
    Longer horizons have larger variance in targets, so we weight them higher
    to balance their contribution to the total loss.
    """

    def __init__(
        self,
        horizon_weights: list[float] | None = None,
        coin_weights: list[float] | None = None,
    ):
        super().__init__()
        self.register_buffer(
            'horizon_weights',
            torch.tensor(horizon_weights) if horizon_weights is not None else None
        )
        self.register_buffer(
            'coin_weights',
            torch.tensor(coin_weights) if coin_weights is not None else None
        )

    def forward(
        self,
        means: Tensor,
        log_stds: Tensor,
        targets: Tensor,
    ) -> Tensor:
        """
        Args:
            means: (batch, num_coins, num_horizons)
            log_stds: (batch, num_coins, num_horizons)
            targets: (batch, num_coins, num_horizons)

        Returns:
            loss: scalar tensor
        """
        # Gaussian NLL: 0.5 * (log(2*pi) + 2*log_std + ((target - mean) / std)^2)
        # Simplified: log_std + 0.5 * ((target - mean) / exp(log_std))^2 + const
        # We drop the constant term
        variance = torch.exp(2 * log_stds)
        nll = log_stds + 0.5 * ((targets - means) ** 2) / variance

        # Apply horizon weights if provided
        if self.horizon_weights is not None:
            weights = self.horizon_weights.to(nll.device)
            nll = nll * weights.reshape(1, 1, -1)

        # Apply coin weights if provided
        if self.coin_weights is not None:
            weights = self.coin_weights.to(nll.device)
            nll = nll * weights.reshape(1, -1, 1)

        return nll.mean()


def compile_model(model: nn.Module, **kwargs) -> nn.Module:
    """Apply torch.compile for 10-30% faster training on modern GPUs.

    This fuses kernels (e.g., Linear + GELU + Dropout becomes one CUDA op).
    Works best on A100, 3090, 4090 and newer GPUs.

    Args:
        model: The model to compile
        **kwargs: Additional arguments passed to torch.compile
            (e.g., mode="reduce-overhead", fullgraph=True)

    Returns:
        Compiled model (or original if torch.compile unavailable)
    """
    if not hasattr(torch, "compile"):
        return model
    # dynamic=True handles variable batch sizes (e.g., last batch of epoch)
    return torch.compile(model, backend="eager", dynamic=True, **kwargs)
