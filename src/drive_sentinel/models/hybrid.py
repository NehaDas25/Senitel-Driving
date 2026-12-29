"""Hybrid CNN + LSTM + attention classifier.

Pipeline per batch:
  video   (B, T, C, H, W) --ResNet--> visual (B, T, Dv)
  sensors (B, T, S)       --norm+MLP--> sensor (B, T, Ds)
  concat [visual, sensor, presence flags] --LSTM--> hidden (B, T, H)
  temporal attention --MLP--> logit (B,)

Modality masking
----------------
``modality_mask`` is a (B, 2) tensor of {0,1} for [video, sensors]. A masked
modality has its embedding zeroed and its presence flag set to 0, so the
model knows the input is absent rather than "all-normal". It is used for:

* modality dropout during training (robust to a dead camera / dropped CAN),
* ablations (video-only / sensors-only models),
* per-modality scoring at inference, which is how DriveSentinel detects
  *cross-modal disagreement* (camera says one thing, telemetry another).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from .attention import TemporalAttention
from .resnet import ResNetEncoder

MODALITIES = ("video", "sensors")


class HybridCNNRNN(nn.Module):
    def __init__(
        self,
        backbone: str = "resnet18_lite",
        visual_embed_dim: int = 128,
        sensor_dim: int = 11,
        sensor_embed_dim: int = 64,
        hidden_dim: int = 128,
        lstm_layers: int = 1,
        dropout: float = 0.25,
        bidirectional: bool = False,
        attention_heads: int = 1,
        modalities: Sequence[str] = MODALITIES,
    ) -> None:
        super().__init__()
        unknown = set(modalities) - set(MODALITIES)
        if unknown or not modalities:
            raise ValueError(f"modalities must be a non-empty subset of {MODALITIES}, got {modalities}")
        self.modalities = tuple(modalities)
        self.register_buffer(
            "allowed", torch.tensor([float(m in self.modalities) for m in MODALITIES]), persistent=True
        )
        # Per-channel standardisation fitted on the training split; travels with the checkpoint.
        self.register_buffer("sensor_mean", torch.zeros(sensor_dim))
        self.register_buffer("sensor_std", torch.ones(sensor_dim))

        self.encoder = ResNetEncoder(variant=backbone, embed_dim=visual_embed_dim)
        self.sensor_mlp = nn.Sequential(
            nn.Linear(sensor_dim, sensor_embed_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(sensor_embed_dim, sensor_embed_dim),
            nn.ReLU(inplace=True),
        )
        fused = visual_embed_dim + sensor_embed_dim + len(MODALITIES)
        self.lstm = nn.LSTM(
            input_size=fused,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        lstm_out = hidden_dim * (2 if bidirectional else 1)
        self.attn = TemporalAttention(lstm_out, heads=attention_heads)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_out, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 1),
        )

    @torch.no_grad()
    def set_sensor_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.sensor_mean.copy_(mean.to(self.sensor_mean))
        self.sensor_std.copy_(std.clamp_min(1e-3).to(self.sensor_std))

    def forward(
        self,
        video: torch.Tensor,
        sensors: torch.Tensor,
        return_attention: bool = False,
        modality_mask: torch.Tensor | None = None,
    ):
        b, t, c, h, w = video.shape
        mask = self.allowed.expand(b, -1)
        if modality_mask is not None:
            mask = mask * modality_mask.to(mask)
        m_vid = mask[:, 0].view(b, 1, 1)
        m_sen = mask[:, 1].view(b, 1, 1)

        if self.allowed[0] > 0:
            vis = self.encoder(video.reshape(b * t, c, h, w)).reshape(b, t, -1)
        else:  # video-only ablation off: skip the expensive CNN entirely
            vis = video.new_zeros(b, t, self.encoder.embed_dim)
        sen = self.sensor_mlp((sensors - self.sensor_mean) / self.sensor_std)

        flags = mask.unsqueeze(1).expand(b, t, -1)
        fused = torch.cat([vis * m_vid, sen * m_sen, flags], dim=-1)
        seq, _ = self.lstm(fused)
        context, weights = self.attn(seq)
        logits = self.head(context).squeeze(-1)
        if return_attention:
            return logits, weights
        return logits
