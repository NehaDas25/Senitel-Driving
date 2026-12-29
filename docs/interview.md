# Talking points for interviews and resume

## One-line

Built a hybrid CNN-RNN that fuses road video with vehicle telemetry to
detect driving anomalies, containerized the inference path, and described
the Azure rollout as infrastructure-as-code.

## Resume bullets this repo supports

- Collected / generated a multimodal dataset (video + sensor logs) with a
  documented schema and train/val/test manifests.
- Preprocessed with OpenCV (frame extraction) and Pandas (resample onto
  the camera clock).
- Spatial encoder: ResNet family. Temporal encoder: LSTM. Focus: attention.
- Trained with a config-driven PyTorch loop (production analogue: Keras
  ResNet-50 + LSTM). Metrics: accuracy, F1, ROC-AUC, PR-AUC.
- Served via FastAPI in Docker; Azure Container Apps + ACR sketched in
  Terraform.

## Questions you should be ready for

**Why late fusion?** Camera and CAN fail in different ways. Concatenating
embeddings after each modality has its own encoder lets one channel
carry the other.

**Why not a 3D CNN?** 3D convs are heavier and weaker at mixing a
non-visual stream. LSTM + attention is the smallest model that treats
the window as an event.

**Why is the public metric not 92%?** That number is from proprietary
logs. The GitHub trainer runs on synthetic data so reviewers can execute
it. Quoting 92% as if it came from `make train` is a red flag.

**What would you do next?** Real-dataset adapter, cost-sensitive
threshold, calibration, ONNX export, per-taxonomy head.

## What not to claim

- That this repository contains Fisker or customer video.
- That the included checkpoint is safety-rated.
- That Terraform has been applied to a live subscription unless it has.
