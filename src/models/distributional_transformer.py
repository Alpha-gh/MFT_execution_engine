"""Heteroscedastic Distributional Patch-Transformer for MFT multi-horizon alpha."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_VAR_MIN = -6.0
LOG_VAR_MAX = 6.0


def sigma_from_log_var(log_var: torch.Tensor) -> torch.Tensor:
    """Convert clamped log-variance to strictly positive standard deviation in bps."""
    return torch.exp(0.5 * torch.clamp(log_var, LOG_VAR_MIN, LOG_VAR_MAX))


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_val = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_out = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_out(F.silu(self.w_gate(x)) * self.w_val(x)))


class CausalTransformerBlock(nn.Module):
    """Pre-LayerNorm causal Transformer block using PyTorch SDPA."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = dropout

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(d_model)
        hidden_dim = int((d_model * 8) / 3)
        self.ffn = SwiGLUFFN(d_model, hidden_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, p, d = x.shape
        h = self.ln1(x)
        qkv = self.qkv_proj(h).view(b, p, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, P, D_h)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, p, d)
        x = x + self.resid_drop(self.out_proj(attn_out))
        x = x + self.ffn(self.ln2(x))
        return x


class DistributionalPatchTransformer(nn.Module):
    """Causal Patch-Transformer predicting (mu, log_var) in bps across horizons.

    Input shape:  ``(B, seq_len, in_features)``
    Output shape: ``(B, num_horizons, 2)`` where ``[..., 0]`` is ``mu`` (bps)
                  and ``[..., 1]`` is ``log_var`` (clamped to ``[-6, 6]``).
    """

    def __init__(
        self,
        in_features: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        seq_len: int = 72,
        patch_len: int = 6,
        stride: int = 3,
        num_horizons: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if (seq_len - patch_len) % stride != 0:
            raise ValueError(
                f"(seq_len - patch_len) must be divisible by stride: "
                f"seq_len={seq_len}, patch_len={patch_len}, stride={stride}"
            )
        self.in_features = in_features
        self.d_model = d_model
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.stride = stride
        self.num_horizons = num_horizons
        self.num_patches = (seq_len - patch_len) // stride + 1

        # Temporal Patch Stem
        patch_dim = patch_len * in_features
        self.patch_proj = nn.Linear(patch_dim, d_model)
        self.patch_ln = nn.LayerNorm(d_model)
        self.patch_act = nn.GELU()
        self.patch_drop = nn.Dropout(dropout)
        self.pos_emb = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)

        # Causal Transformer Encoder
        self.blocks = nn.ModuleList(
            [CausalTransformerBlock(d_model=d_model, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.ln_final = nn.LayerNorm(d_model)

        # Distributional Output Head -> (mu, log_var) per horizon
        self.head = nn.Linear(d_model, num_horizons * 2)
        # Residual linear skip from latest bar directly to expected return mu
        self.linear_skip = nn.Linear(in_features, num_horizons)

    def encode_patches(self, x: torch.Tensor) -> torch.Tensor:
        """Unfold sequence into causal patches and run through the Transformer encoder."""
        # x: (B, T, F) -> unfold -> (B, P, F, patch_len) -> (B, P, patch_len * F)
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        patches = patches.transpose(2, 3).contiguous().view(x.size(0), self.num_patches, -1)

        h = self.patch_act(self.patch_ln(self.patch_proj(patches)))
        h = self.patch_drop(h + self.pos_emb)

        for block in self.blocks:
            h = block(h)

        return self.ln_final(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return distributional parameters of shape ``(B, num_horizons, 2)``."""
        encoded = self.encode_patches(x)
        pooled = encoded[:, -1, :]  # Final causal patch representation
        out = self.head(pooled).view(x.size(0), self.num_horizons, 2)
        skip_mu = self.linear_skip(x[:, -1, :])
        mu = out[..., 0] + skip_mu
        log_var = out[..., 1]
        return torch.stack((mu, log_var), dim=-1)


class GaussianNLLWithICLoss(nn.Module):
    """Heteroscedastic Gaussian NLL + differentiable batch Pearson IC loss."""

    def __init__(self, ic_weight: float = 0.2, eps: float = 1e-8) -> None:
        super().__init__()
        self.ic_weight = ic_weight
        self.eps = eps

    def forward(self, pred: torch.Tensor, y_ret: torch.Tensor) -> torch.Tensor:
        """Compute combined loss from ``pred`` ``(B, H, 2)`` and ``y_ret`` ``(B, H)``."""
        mu = pred[..., 0]
        log_var = torch.clamp(pred[..., 1], LOG_VAR_MIN, LOG_VAR_MAX)
        var = torch.exp(log_var)

        # Heteroscedastic Gaussian NLL
        nll = 0.5 * (log_var + ((y_ret - mu) ** 2) / var).mean()

        # Differentiable batch Pearson IC per horizon
        mu_centered = mu - mu.mean(dim=0, keepdim=True)
        y_centered = y_ret - y_ret.mean(dim=0, keepdim=True)
        cov = (mu_centered * y_centered).sum(dim=0)
        denom = torch.sqrt((mu_centered ** 2).sum(dim=0) * (y_centered ** 2).sum(dim=0)) + self.eps
        pearson_ic = cov / denom
        ic_loss = (1.0 - pearson_ic).mean()

        return nll + self.ic_weight * ic_loss
