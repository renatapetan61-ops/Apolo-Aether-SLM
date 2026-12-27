# Apolo Aether SLM

A research codebase for a staged, multimodal Small Language Model built with TensorFlow and Keras.

## Project goals

- A decoder-only text model as the first measurable baseline.
- AdamW optimization, reproducible configuration, checkpoints, and evaluation.
- Modular adapters for image, audio, video, 3D, computer-vision, and code tasks.
- Dataset ingestion with explicit licensing, provenance, checksums, and attribution.
- GitHub Actions for validation and controlled training orchestration.

## Current status

**Foundation stage — not pretrained.** This repository starts with the engineering scaffold. No dataset has been downloaded and no model training has run yet. Modality folders are extension points, not claims of working multimodal capability.

## Roadmap

1. Establish the text tokenizer, decoder baseline, tests, and reproducible training loop.
2. Curate openly licensed text and code datasets; record exact versions and provenance.
3. Add image-text alignment and vision encoders.
4. Add audio and video encoders with aligned task data.
5. Add 3D representation adapters and task-specific evaluation.
6. Publish model cards, dataset manifests, evaluation results, and checkpoints.

## Quick start

Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
python -m apolo_aether.train --config configs/smoke.yaml
pytest
```

The smoke configuration is deliberately tiny and is intended only to verify the pipeline. It does not produce a useful general-purpose language model.

## Training hardware

GitHub-hosted runners are not assumed to provide a GPU. The training workflow is configured for a **self-hosted Linux x64 runner labeled `gpu`**. Register and secure such a runner before dispatching a full training job. Do not put cloud credentials or private dataset tokens in source files.

## Dataset policy

Only ingest data after verifying the dataset's license, terms, provenance, permitted use, and redistribution conditions. The manifest in `data/manifest.yaml` is the source of truth. Unknown or missing licenses are excluded by default. Preserve attribution and dataset version/hash information. Respect robots.txt, rate limits, website terms, and privacy rights when collecting web material.

Firecrawl can discover and extract public web-page content; it does not automatically grant rights to reuse that content and is not a substitute for downloading dataset files from their official hosts.

## Repository layout

- `src/apolo_aether/`: model, training, and data pipeline.
- `configs/`: smoke and starter training configurations.
- `data/`: dataset manifest and local-data instructions (raw data is not committed).
- `docs/`: architecture and data governance.
- `.github/workflows/`: CI and manual GPU training workflow.

## License

The repository's own license does not override licenses or terms attached to external datasets and pretrained components. Each source must be reviewed independently before use.
