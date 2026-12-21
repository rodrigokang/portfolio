"""Check both metadata formats used by the sentiment service."""

import json

from src.model_loader import load_metadata


def test_export_timestamp_identifies_unversioned_model(tmp_path):
    path = tmp_path / "metadata.json"
    timestamp = "2026-12-21T14:26:16.980972+00:00"
    original = {"exported_at_utc": timestamp}
    path.write_text(json.dumps(original), encoding="utf-8")

    assert load_metadata(path)["artifact"]["model_version"] == f"export-{timestamp}"
    assert json.loads(path.read_text(encoding="utf-8")) == original


def test_explicit_version_takes_priority(tmp_path):
    path = tmp_path / "metadata.json"
    original = {
        "artifact": {"model_version": "1.0.0"},
        "exported_at_utc": "2026-12-21T14:26:16.980972+00:00",
    }
    path.write_text(json.dumps(original), encoding="utf-8")

    assert load_metadata(path) == original
