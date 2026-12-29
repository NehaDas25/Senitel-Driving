"""Review figure for one predicted window: frames, attention, telemetry."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data.preprocess import FEATURE_COLUMNS

PLOT_CHANNELS = {
    "speed_mps": "speed (m/s)",
    "accel_x": "accel_x (m/s²)",
    "brake": "brake",
    "steering": "steering",
    "camera_clarity": "clarity",
    "speed_accel_residual": "kinematic residual",
}


def plot_attention_and_sensors(
    video: torch.Tensor,
    sensors: torch.Tensor,
    attention: list[float],
    out_path: str | Path,
    title: str = "",
) -> Path:
    """video: (T,C,H,W) in [0,1]; sensors: (T, len(FEATURE_COLUMNS))."""
    frames = video.detach().cpu().numpy()
    s = sensors.detach().cpu().numpy()
    t = frames.shape[0]
    attn = np.asarray(attention, dtype=float)

    fig = plt.figure(figsize=(max(9.0, 1.4 * t), 7.2))
    grid = fig.add_gridspec(3, t, height_ratios=[1.1, 0.7, 1.6], hspace=0.45)
    peak = int(attn.argmax())
    for i in range(t):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(np.clip(np.transpose(frames[i], (1, 2, 0)), 0, 1))
        ax.set_title(f"t={i}", fontsize=8, color="#da3633" if i == peak else "black")
        ax.axis("off")
        if i == peak:
            for spine in ax.spines.values():
                spine.set_visible(True)

    ax_a = fig.add_subplot(grid[1, :])
    ax_a.bar(range(t), attn, color=["#da3633" if i == peak else "#1f6feb" for i in range(t)])
    ax_a.set_xlim(-0.5, t - 0.5)
    ax_a.set_ylabel("attention")
    ax_a.set_xticks(range(t))
    ax_a.grid(alpha=0.25, axis="y")

    ax_s = fig.add_subplot(grid[2, :])
    lines = []
    for col, label in PLOT_CHANNELS.items():
        if col == "speed_mps":
            continue
        j = FEATURE_COLUMNS.index(col)
        lines += ax_s.plot(range(t), s[:, j], label=label, lw=1.4)
    # Speed lives on its own axis so it doesn't flatten the other channels.
    ax_v = ax_s.twinx()
    lines += ax_v.plot(range(t), s[:, FEATURE_COLUMNS.index("speed_mps")], "k--", lw=1.2, label="speed (m/s, right)")
    ax_v.set_ylabel("speed (m/s)")
    ax_s.set_xlim(-0.5, t - 0.5)
    ax_s.set_xlabel("frame (camera clock)")
    ax_s.set_title("Aligned telemetry", fontsize=10)
    ax_s.legend(lines, [ln.get_label() for ln in lines], ncol=3, fontsize=7, loc="upper left")
    ax_s.grid(alpha=0.25)

    fig.suptitle(title or "Temporal attention over camera frames", fontsize=11)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path
