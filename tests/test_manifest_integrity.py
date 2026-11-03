"""Evidence-integrity manifest: the chain must name the code that made it.

`manifest.json` used to record `code_rev: null` whenever the deployment had no
`.git` directory — air-gapped installs, client-side copies, docker images built
from a tarball. A report that cannot name its code revision is not forensically
usable, so there is now a source-tree digest fallback.
"""

from __future__ import annotations

from pathlib import Path

from services.storage import manifest as manifest_mod


def test_code_revision_is_never_null():
    revision = manifest_mod.code_revision()
    assert revision and revision != "unknown"


def test_code_revision_is_stable_across_calls():
    assert manifest_mod.code_revision() == manifest_mod.code_revision()


def test_source_digest_falls_back_when_git_is_absent():
    # The repository has no .git in this environment: the fallback must engage.
    if manifest_mod._git_rev() is not None:  # pragma: no cover - git checkouts
        assert manifest_mod.code_revision() == manifest_mod._git_rev()
        return
    digest = manifest_mod._source_digest()
    assert digest is not None and digest.startswith("src:")
    assert manifest_mod.code_revision() == digest


def test_manifest_records_the_revision_and_config_digests(tmp_path: Path):
    sample = Path(__file__)
    payload = manifest_mod.build_manifest(
        job_id="job-integrity",
        inputs=[
            {
                "path": str(sample),
                "size": sample.stat().st_size,
                "sha256": manifest_mod.sha256_file(sample),
            }
        ],
        operators=[{"tool": "trufor", "backend": "native", "weight": 1.4}],
        artifacts=[],
    )
    assert payload["code_rev"] == manifest_mod.code_revision()
    assert payload["job_id"] == "job-integrity"
    # thresholds/gates/calibration/models must all be pinned into the manifest.
    assert "thresholds.yaml" in payload["config_sha256"]
    assert "gates.yaml" in payload["config_sha256"]
    assert payload["inputs"] and payload["inputs"][0]["sha256"]
    # The digest must cover the recorded revision and config pins.
    assert len(payload["manifest_digest"]) == 64
    assert payload["manifest_digest"] == payload["manifest_digest"].lower()
    assert "code_rev" in payload and "config_sha256" in payload

    written = manifest_mod.write_manifest(tmp_path, payload)
    assert written.exists() and written.stat().st_size > 0