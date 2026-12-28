import pytest
from apolo_aether.ingest import ALLOWED_LICENSES, normalize_license, validate_manifest
from apolo_aether.train_real import encode_byte_tokens

def test_license_normalization_and_allowlist():
    assert normalize_license("CC BY 4.0") == "CC-BY-4.0"
    assert normalize_license("CC0-1.0") in ALLOWED_LICENSES
    assert normalize_license("unknown") not in ALLOWED_LICENSES

def test_manifest_requires_safe_default_policy(tmp_path):
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        "policy:\n  default: include\n  require_explicit_license: true\n"
        "  require_source_provenance: true\n  exclude_openai_generated_outputs: true\n",
        encoding="utf-8")
    with pytest.raises(ValueError):
        validate_manifest(manifest)

def test_byte_tokenizer_shapes_and_range():
    x, y = encode_byte_tokens(["Olá, mundo!", "Apolo Aether"], 8)
    assert x.dtype.name == "int32"
    assert y.shape == x.shape
    assert int(x.min()) >= 3 and int(x.max()) <= 258

from apolo_aether.ingest import row_rejection_reason

def test_row_filter_requires_allowed_license_and_provenance():
    good = {"text": "Olá.", "source_license": "CC0-1.0", "origin": "common_voice", "source_url": "https://example.org/source"}
    assert row_rejection_reason(good) is None
    assert row_rejection_reason({**good, "source_license": "unknown"}) == "unapproved_or_missing_license"
    assert row_rejection_reason({**good, "source_url": ""}) == "missing_source_url"
    template = {"text": "São três horas.", "source_license": "CC-BY-4.0", "origin": "template", "source_url": ""}
    assert row_rejection_reason(template) is None
