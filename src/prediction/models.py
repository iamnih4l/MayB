"""PyTorch temporal architectures for multi-task human action anticipation."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.schemas import ActionLabel, ObjectTarget
from src.perception.features import FEATURE_DIM

NUM_ACTIONS = len(ActionLabel)
NUM_TARGETS = len(ObjectTarget)


class MultiTaskHeads(nn.Module):
    """Shared prediction heads for next action, target object, and time-to-action."""

    def __init__(self, in_dim: int, num_actions: int = NUM_ACTIONS, num_targets: int = NUM_TARGETS, dropout: float = 0.15) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.LayerNorm(in_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.action_head = nn.Linear(in_dim, num_actions)
        self.target_head = nn.Linear(in_dim, num_targets)
        self.horizon_head = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.GELU(),
            nn.Linear(in_dim // 2, 1),
        )

    def forward(self, feat: torch.Tensor) -> dict[str, torch.Tensor]:
        emb = self.proj(feat)
        action_logits = self.action_head(emb)
        target_logits = self.target_head(emb)
        horizon_sec = F.softplus(self.horizon_head(emb)).squeeze(-1) + 0.1
        return {
            "action_logits": action_logits,
            "target_logits": target_logits,
            "horizon_sec": horizon_sec,
            "embedding": emb,
        }


class AttentionPooling(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.scorer = nn.Linear(hidden_dim, 1)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.scorer(seq), dim=1)
        return (weights * seq).sum(dim=1)


class GRUIntentionModel(nn.Module):
    """Recurrent Neural Network baseline (2-layer GRU + attention pooling)."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.pool = AttentionPooling(hidden_dim)
        self.heads = MultiTaskHeads(hidden_dim * 2, dropout=dropout)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.input_proj(x)
        seq_out, _ = self.gru(h)
        pooled = self.pool(seq_out)
        last = seq_out[:, -1, :]
        fused = torch.cat([pooled, last], dim=-1)
        return self.heads(fused)


class CausalConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=self.pad)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=self.pad)
        self.norm2 = nn.GroupNorm(8, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(-1)
        out = self.conv1(x)[..., :t]
        out = F.gelu(self.norm1(out))
        out = self.drop(out)
        out = self.conv2(out)[..., :t]
        out = F.gelu(self.norm2(out))
        out = self.drop(out)
        return x + out


class TCNIntentionModel(nn.Module):
    """Dilated Causal Temporal Convolutional Network for sequence anticipation."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [CausalConvBlock(hidden_dim, kernel_size=3, dilation=2**i, dropout=dropout) for i in range(num_layers)]
        )
        self.pool = AttentionPooling(hidden_dim)
        self.heads = MultiTaskHeads(hidden_dim * 2, dropout=dropout)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.stem(x).transpose(1, 2)  # (B, C, W)
        for blk in self.blocks:
            h = blk(h)
        seq = h.transpose(1, 2)
        pooled = self.pool(seq)
        last = seq[:, -1, :]
        return self.heads(torch.cat([pooled, last], dim=-1))


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class VectorizedObjectGraphAttention(nn.Module):
    """Vectorized 4D multi-head self-attention across the 5 interactive object nodes per timestep."""

    def __init__(self, embed_dim: int, num_heads: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, W, O, D)
        b, w, o, d = x.shape
        qkv = self.qkv(x).reshape(b, w, o, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=3)  # each (B, W, O, H, Dh)
        q = q.permute(0, 1, 3, 2, 4)  # (B, W, H, O, Dh)
        k = k.permute(0, 1, 3, 2, 4)
        v = v.permute(0, 1, 3, 2, 4)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = self.drop(torch.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, v).permute(0, 1, 3, 2, 4).reshape(b, w, o, d)
        return self.out_proj(ctx)


class SpatioTemporalTransformer(nn.Module):
    """Dual-stream Human-Object Relational Graph + Causal Temporal Transformer.

    Separately embeds human kinematic posture/velocity features and the 5
    human-object spatial interaction nodes (applying per-frame graph attention
    across objects) before fusing via causal self-attention across the window.
    """

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.kinematic_dim = 43  # indices 0..42
        self.obj_count = 5
        self.obj_feat_dim = 5    # indices 43..67 -> 5x5
        self.ctx_dim = 2         # indices 68..69

        self.kin_embed = nn.Sequential(
            nn.Linear(self.kinematic_dim + self.ctx_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.obj_embed = nn.Sequential(
            nn.Linear(self.obj_feat_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
        )
        self.obj_graph_attn = VectorizedObjectGraphAttention(hidden_dim // 2, num_heads=2, dropout=dropout)
        self.fuse_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_enc = SinusoidalPositionalEncoding(hidden_dim, max_len=128)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.pool = AttentionPooling(hidden_dim)
        self.heads = MultiTaskHeads(hidden_dim * 2, dropout=dropout)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        b, w, _ = x.shape
        kin = torch.cat([x[..., :43], x[..., 68:70]], dim=-1)
        kin_tok = self.kin_embed(kin)  # (B, W, D/2)

        obj_raw = x[..., 43:68].reshape(b, w, self.obj_count, self.obj_feat_dim)
        obj_tok = self.obj_embed(obj_raw)
        obj_ctx = self.obj_graph_attn(obj_tok)
        obj_pooled = (obj_tok + obj_ctx).mean(dim=2)  # (B, W, D/2)

        fused = self.fuse_proj(torch.cat([kin_tok, obj_pooled], dim=-1))
        fused = self.pos_enc(fused)

        causal_mask = torch.triu(torch.ones(w, w, device=x.device, dtype=torch.bool), diagonal=1)
        seq_out = self.transformer(fused, mask=causal_mask)
        pooled = self.pool(seq_out)
        last = seq_out[:, -1, :]
        return self.heads(torch.cat([pooled, last], dim=-1))


def build_model(
    model_type: Literal["gru", "tcn", "st_transformer"] | str,
    input_dim: int = FEATURE_DIM,
    hidden_dim: int = 128,
    num_heads: int = 4,
    num_layers: int = 3,
    dropout: float = 0.15,
) -> nn.Module:
    if model_type == "gru":
        return GRUIntentionModel(input_dim=input_dim, hidden_dim=hidden_dim, num_layers=max(2, num_layers - 1), dropout=dropout)
    if model_type == "tcn":
        return TCNIntentionModel(input_dim=input_dim, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout)
    if model_type == "st_transformer":
        return SpatioTemporalTransformer(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
        )
    raise ValueError(f"Unsupported model_type: {model_type}")
