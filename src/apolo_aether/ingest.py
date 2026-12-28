"""License- and provenance-aware ingestion for approved text sources."""
from __future__ import annotations
import argparse, hashlib, json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import yaml
from datasets import load_dataset

ALLOWED_LICENSES = {"CC0-1.0", "CC-BY-4.0"}
DATASET_ID = "semfence/ptbr-sentences"
DATASET_REVISION = "2cd0650752f35687d780ac08b0279a8c364e1a87"
DATASET_URL = "https://huggingface.co/datasets/semfence/ptbr-sentences"
ATTRIBUTION = ("SemFence PT-BR Sentences, by SemFence (Gustavo Toledo) — " + DATASET_URL)

def normalize_license(value):
    return str(value or "").strip().upper().replace(" ", "-")

def validate_manifest(path):
    manifest = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    policy = manifest.get("policy", {})
    if policy.get("default") != "exclude":
        raise ValueError("Manifest policy.default must be 'exclude'.")
    if not policy.get("require_explicit_license", False):
        raise ValueError("Manifest must require explicit licenses.")
    if not policy.get("require_source_provenance", False):
        raise ValueError("Manifest must require source provenance.")
    if policy.get("exclude_openai_generated_outputs") is not True:
        raise ValueError("OpenAI-generated outputs must remain excluded.")
    return manifest

def row_rejection_reason(row):
    text = str(row.get("text") or "").strip()
    license_id = normalize_license(row.get("source_license"))
    origin = str(row.get("origin") or "").strip()
    source_url = str(row.get("source_url") or "").strip()
    if not text:
        return "empty_text"
    if license_id not in ALLOWED_LICENSES:
        return "unapproved_or_missing_license"
    if not source_url and origin != "template":
        return "missing_source_url"
    return None

def ingest_ptbr(output_dir, max_records=None):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    jsonl_path = output / "ptbr_train.jsonl"
    license_counts, origin_counts, rejected = Counter(), Counter(), Counter()
    written = 0
    dataset = load_dataset(DATASET_ID, split="train", revision=DATASET_REVISION, streaming=True)
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in dataset:
            reason = row_rejection_reason(row)
            if reason:
                rejected[reason] += 1
                continue
            text = str(row.get("text") or "").strip()
            license_id = normalize_license(row.get("source_license"))
            origin = str(row.get("origin") or "").strip()
            source_url = str(row.get("source_url") or "").strip()
            record = {
                "text": text, "language": "pt-BR",
                "dataset_id": DATASET_ID, "dataset_url": DATASET_URL,
                "dataset_revision": DATASET_REVISION,
                "dataset_record_id": str(row.get("text_id") or ""),
                "source_origin": origin, "source_license": license_id,
                "source_url": source_url or None,
                "source_reference": source_url or DATASET_URL,
                "attribution": ATTRIBUTION,
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            written += 1
            license_counts[license_id] += 1
            origin_counts[origin] += 1
            if max_records is not None and written >= max_records:
                break
    if written == 0:
        jsonl_path.unlink(missing_ok=True)
        raise RuntimeError("No Portuguese records passed the license/provenance filters.")
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": DATASET_ID, "dataset_url": DATASET_URL,
        "dataset_revision": DATASET_REVISION, "attribution": ATTRIBUTION,
        "allowed_source_licenses": sorted(ALLOWED_LICENSES),
        "records_written": written, "records_rejected": dict(rejected),
        "records_by_source_license": dict(license_counts),
        "records_by_origin": dict(origin_counts),
        "output_file": jsonl_path.name,
        "output_sha256": hashlib.sha256(jsonl_path.read_bytes()).hexdigest(),
        "training_scope": "PT-BR only; auxiliary seed corpus; train split only",
    }
    (output / "ptbr_provenance.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/manifest.yaml")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--max-records", type=int, default=None)
    args = parser.parse_args()
    manifest = validate_manifest(args.manifest)
    source = next((s for s in manifest.get("sources", []) if s.get("id") == DATASET_ID), None)
    if not source or source.get("status") != "approved_for_training_with_row_filter":
        raise SystemExit("Dataset is not explicitly approved in data/manifest.yaml.")
    print(json.dumps(ingest_ptbr(args.output_dir, args.max_records), ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
