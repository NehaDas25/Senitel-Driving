"""Holdout metrics, threshold selection, robustness checks and plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

# Modality masks for [video, sensors]
MASKS = {
    "fusion": (1.0, 1.0),
    "camera_failed": (0.0, 1.0),  # sensors only
    "sensors_failed": (1.0, 0.0),  # camera only
}


def _safe_div(n: float, d: float) -> float:
    return float(n / d) if d else 0.0


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int32)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    both = len(np.unique(y_true)) > 1
    return {
        "threshold": float(threshold),
        "accuracy": _safe_div(tp + tn, len(y_true)),
        "precision": precision,
        "recall": recall,
        "f1": _safe_div(2 * precision * recall, precision + recall),
        "auroc": float(roc_auc_score(y_true, y_prob)) if both else float("nan"),
        "auprc": float(average_precision_score(y_true, y_prob)) if y_true.sum() else float("nan"),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def select_threshold(y_true: np.ndarray, y_prob: np.ndarray, min_recall: float = 0.0) -> float:
    """Pick the F1-optimal threshold on a validation split.

    Missed incidents (false negatives) are the costly error, so among
    thresholds with equal F1 we take the lowest (highest recall), and an
    optional ``min_recall`` floor can be enforced.
    """
    y_true = np.asarray(y_true).astype(np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if len(np.unique(y_true)) < 2:
        return 0.5
    # Candidates sit at midpoints between consecutive distinct scores, so the
    # chosen cut keeps a margin on both sides instead of touching a val sample.
    u = np.unique(y_prob)
    candidates = np.unique(np.concatenate([(u[:-1] + u[1:]) / 2.0, [0.5]]))
    best_t, best_f1 = 0.5, -1.0
    for t in candidates:
        m = binary_metrics(y_true, y_prob, t)
        if m["recall"] < min_recall:
            continue
        if m["f1"] > best_f1 + 1e-9:
            best_t, best_f1 = float(t), m["f1"]
    return best_t


@torch.no_grad()
def predict_loader(model, loader, device, mask: tuple[float, float] = (1.0, 1.0)) -> dict:
    model.eval()
    y_true, y_prob, types, ids = [], [], [], []
    for batch in loader:
        video = batch["video"].to(device)
        sensors = batch["sensors"].to(device)
        m = torch.tensor(mask, device=device).expand(video.size(0), -1)
        prob = torch.sigmoid(model(video, sensors, modality_mask=m)).cpu().numpy()
        y_prob.extend(np.atleast_1d(prob).tolist())
        y_true.extend(np.atleast_1d(batch["label"].numpy()).astype(int).tolist())
        types.extend(list(batch["anomaly_type"]))
        ids.extend(list(batch["sequence_id"]))
    return {
        "y_true": np.asarray(y_true, dtype=np.int32),
        "y_prob": np.asarray(y_prob, dtype=np.float32),
        "anomaly_type": types,
        "sequence_id": ids,
    }


def per_type_recall(y_true, y_prob, types, threshold: float) -> dict:
    """Detection rate per anomaly family (and false-alarm rate on normals)."""
    out = {}
    y_pred = np.asarray(y_prob) >= threshold
    types = np.asarray(types)
    for kind in sorted(set(types.tolist())):
        sel = types == kind
        rate = float(y_pred[sel].mean()) if sel.any() else float("nan")
        key = "false_alarm_rate" if kind == "normal" else kind
        out[key] = {"n": int(sel.sum()), "flag_rate": rate}
    return out


def evaluate_model(model, loader, device, threshold: float = 0.5, mask=(1.0, 1.0)) -> dict:
    """Backwards-compatible single-pass evaluation."""
    pred = predict_loader(model, loader, device, mask)
    metrics = binary_metrics(pred["y_true"], pred["y_prob"], threshold)
    metrics.update(
        {
            "n": int(len(pred["y_true"])),
            "positive_rate": float(pred["y_true"].mean()) if len(pred["y_true"]) else 0.0,
            "y_true": pred["y_true"].tolist(),
            "y_prob": pred["y_prob"].tolist(),
            "anomaly_type": pred["anomaly_type"],
        }
    )
    return metrics


def calibrate_thresholds(model, val_loader, device) -> dict:
    """Tune one threshold per operating mode on the validation split.

    A degraded single-modality score has a different distribution from the
    fused score, so reusing the fused threshold when a modality is dead (or
    when comparing per-modality verdicts) gives wrong decisions.
    """
    out = {}
    modes = {"fusion": MASKS["fusion"]}
    if len(getattr(model, "modalities", ())) == 2:
        modes.update({"telemetry_only": MASKS["camera_failed"], "camera_only": MASKS["sensors_failed"]})
    for name, mask in modes.items():
        pred = predict_loader(model, val_loader, device, mask)
        out[name] = select_threshold(pred["y_true"], pred["y_prob"])
    return out


ROBUSTNESS_MODE = {"camera_failed": "telemetry_only", "sensors_failed": "camera_only"}


def full_report(model, loader, device, threshold: float, thresholds: dict | None = None) -> dict:
    """Fusion metrics at 0.5 and at the tuned threshold, per-type recall,
    and robustness when one modality is dead (each scored at its own threshold)."""
    thresholds = thresholds or {}
    fusion = predict_loader(model, loader, device, MASKS["fusion"])
    y, p = fusion["y_true"], fusion["y_prob"]
    report = {
        "n": int(len(y)),
        "positive_rate": float(y.mean()) if len(y) else 0.0,
        "at_0.5": binary_metrics(y, p, 0.5),
        "at_tuned_threshold": binary_metrics(y, p, threshold),
        "per_anomaly_type": per_type_recall(y, p, fusion["anomaly_type"], threshold),
        "robustness": {},
        "y_true": y.tolist(),
        "y_prob": p.tolist(),
        "anomaly_type": fusion["anomaly_type"],
    }
    for name in ("camera_failed", "sensors_failed"):
        t = thresholds.get(ROBUSTNESS_MODE[name], threshold)
        r = predict_loader(model, loader, device, MASKS[name])
        m = binary_metrics(r["y_true"], r["y_prob"], t)
        m["per_anomaly_type"] = per_type_recall(r["y_true"], r["y_prob"], r["anomaly_type"], t)
        m["at_fused_threshold"] = binary_metrics(r["y_true"], r["y_prob"], threshold)
        report["robustness"][name] = m
    return report


def strip_arrays(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in {"y_true", "y_prob", "anomaly_type", "probs", "sequence_id"}}


def save_curves(metrics: dict, reports_dir: str | Path, threshold: float = 0.5, title_suffix: str = "") -> None:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(metrics["y_true"])
    y_prob = np.asarray(metrics["y_prob"])
    y_pred = (y_prob >= threshold).astype(int)
    head = metrics.get("at_tuned_threshold", metrics)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    if len(np.unique(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        axes[0].plot(fpr, tpr, color="#1f6feb", lw=2, label=f"AUROC {head['auroc']:.3f}")
        rec_p, rec_r, _ = precision_recall_curve(y_true, y_prob)
        axes[1].plot(rec_r, rec_p, color="#238636", lw=2, label=f"AUPRC {head['auprc']:.3f}")
    axes[0].plot([0, 1], [0, 1], ls="--", color="#8b949e")
    axes[0].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.25)
    axes[1].set(title="Precision-recall", xlabel="Recall", ylabel="Precision", ylim=(0, 1.05))
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.25)

    cm = np.array(
        [
            [int(((y_pred == 0) & (y_true == 0)).sum()), int(((y_pred == 1) & (y_true == 0)).sum())],
            [int(((y_pred == 0) & (y_true == 1)).sum()), int(((y_pred == 1) & (y_true == 1)).sum())],
        ]
    )
    im = axes[2].imshow(cm, cmap="Blues")
    axes[2].set_title(f"Confusion @ t={threshold:.2f}")
    axes[2].set_xticks([0, 1], ["normal", "anomaly"])
    axes[2].set_yticks([0, 1], ["normal", "anomaly"])
    axes[2].set_xlabel("predicted")
    axes[2].set_ylabel("actual")
    for (i, j), v in np.ndenumerate(cm):
        axes[2].text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    fig.suptitle(f"DriveSentinel holdout{title_suffix}")
    fig.tight_layout()
    fig.savefig(reports_dir / "evaluation_curves.png", dpi=140)
    plt.close(fig)

    labels = ["accuracy", "precision", "recall", "f1", "auroc"]
    fig2, ax = plt.subplots(figsize=(7, 3.2))
    vals = [float(np.nan_to_num(head[k])) for k in labels]
    ax.bar(labels, vals, color="#1f6feb")
    ax.set_ylim(0, 1.1)
    ax.set_title(f"Holdout metrics @ t={threshold:.2f} (synthetic split)")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    fig2.tight_layout()
    fig2.savefig(reports_dir / "metric_bars.png", dpi=140)
    plt.close(fig2)

    if "robustness" in metrics:
        names = ["fusion", "camera_failed", "sensors_failed"]
        rows = [head] + [metrics["robustness"][n] for n in names[1:]]
        fig3, ax3 = plt.subplots(figsize=(7, 3.2))
        x = np.arange(len(names))
        for k, (key, color) in enumerate([("recall", "#1f6feb"), ("f1", "#8957e5"), ("auroc", "#d29922")]):
            ax3.bar(x + (k - 1) * 0.26, [float(np.nan_to_num(r[key])) for r in rows], 0.26, label=key, color=color)
        ax3.set_xticks(x, ["both modalities", "camera dead", "telemetry dead"])
        ax3.set_ylim(0, 1.1)
        ax3.set_title("Robustness to a failed modality")
        ax3.legend(fontsize=8, ncol=3)
        fig3.tight_layout()
        fig3.savefig(reports_dir / "robustness.png", dpi=140)
        plt.close(fig3)
