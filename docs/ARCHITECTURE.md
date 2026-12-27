# Architecture plan

## Phase 1: text baseline

A byte-level tokenizer feeds a causal decoder-only Transformer. The first implementation is intentionally small and is evaluated as a pipeline smoke test, not represented as a trained foundation model.

## Multimodal expansion

Each modality is added through a separately testable encoder/adapter that projects representations into the language model's shared hidden dimension:

- **Images / computer vision:** image encoder plus patch or pooled feature projection; evaluate captioning and visual question answering.
- **Audio:** waveform or spectrogram encoder plus temporal projection; evaluate speech recognition and audio understanding.
- **Video:** sampled frame encoder plus temporal aggregation; preserve timestamps and temporal order.
- **3D:** point-cloud, mesh, or voxel encoder; explicitly define coordinate conventions and task benchmarks.
- **Code:** code-specific data mixtures, syntax-aware evaluation, and contamination checks.

A modality is not considered supported until its data pipeline, adapter, objective, and evaluation suite are implemented and tested.

## Training principles

- AdamW optimizer with explicit learning rate and weight decay.
- Deterministic seeds where supported; log environment and hardware.
- Save checkpoints and training metadata outside Git.
- Keep validation data separate from training data.
- Track dataset provenance, licensing, hashes, and deduplication.
- Never treat a successful smoke run as evidence of model quality.
