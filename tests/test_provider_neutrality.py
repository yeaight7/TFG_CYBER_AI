from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NEUTRAL_GUIDE = REPO_ROOT / "docs" / "gpu_experimental_environment.md"
CAMPAIGN_SPEC = REPO_ROOT / "experiments" / "final_experiment_campaign.json"

ACTIVE_NEUTRAL_DOCS = (
    REPO_ROOT / "README.md",
    REPO_ROOT / ".github" / "AGENT_CONTEXT.md",
    REPO_ROOT / "docs" / "README.md",
    REPO_ROOT / "docs" / "reproducibility.md",
    NEUTRAL_GUIDE,
)

PROVIDER_TERMS = re.compile(
    r"\b(?:runpod|gcp|google cloud|amazon web services|aws|azure|vast\.ai|"
    r"lambda labs|paperspace)\b",
    re.IGNORECASE,
)


def test_active_scientific_and_setup_docs_are_provider_neutral() -> None:
    violations: dict[str, list[str]] = {}
    for path in ACTIVE_NEUTRAL_DOCS:
        text = path.read_text(encoding="utf-8")
        matches = sorted({match.group(0) for match in PROVIDER_TERMS.finditer(text)})
        if matches:
            violations[str(path.relative_to(REPO_ROOT))] = matches

    assert not violations, violations


def test_neutral_guide_documents_exact_campaign_and_required_caveats() -> None:
    guide = NEUTRAL_GUIDE.read_text(encoding="utf-8")
    spec = json.loads(CAMPAIGN_SPEC.read_text(encoding="utf-8"))
    entries = spec["entries"]

    assert sum(entry["classification"] == "primary_model_training" for entry in entries) == 22
    assert sum(entry["classification"] == "auxiliary" for entry in entries) == 5
    assert sum(entry["classification"] == "alias" for entry in entries) == 2
    documented_ids = re.findall(r"^\| `([a-z0-9_]+)` \|", guide, re.MULTILINE)
    assert sorted(documented_ids) == sorted(entry["logical_id"] for entry in entries)

    assert "targeted four-holdout generalisation study" in guide
    assert "seed sensitivity under a fixed 1M-row / 1,324,741-timestep budget" in guide
    assert "training-seed variance is unknown" in guide


def test_guide_links_to_accepted_principal_attempt() -> None:
    markdown = NEUTRAL_GUIDE.read_text(encoding="utf-8")
    (target,) = re.findall(r"\[[^\]]+\]\(([^)]+/main\.json)\)", markdown)
    aggregate = (NEUTRAL_GUIDE.parent / target).resolve()
    campaign_id = "final-experiment-v1-20261128T163450Z"
    root = REPO_ROOT / "runs" / "final_campaign"
    assert aggregate == root / "aggregates" / campaign_id / "main.json"
    (principal,) = json.loads(aggregate.read_bytes())["rows"]
    manifest = (root / campaign_id / principal["artifact_dir"] / "artifact_manifest.json").read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == principal["manifest_sha256"]
    run = json.loads(manifest)["run"]
    assert run["campaign_id"] == campaign_id
    assert run["logical_run_id"] == principal["logical_run_id"] == "qrdqn_main_random_full_s42_m42"


def test_documented_campaign_entry_points_exist() -> None:
    required_paths = (
        NEUTRAL_GUIDE,
        REPO_ROOT / "docs" / "phase 2" / "AGENT_CONTEXT.md",
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "uv.lock",
        REPO_ROOT / "scripts" / "build_cicids_cache.py",
        REPO_ROOT / "scripts" / "run_campaign.py",
        REPO_ROOT / "scripts" / "export_campaign.py",
        REPO_ROOT / "scripts" / "aggregate_campaign.py",
        REPO_ROOT / "scripts" / "make_final_campaign_thesis_figures.py",
        REPO_ROOT / "scripts" / "make_training_figures.py",
    )
    assert all(path.exists() for path in required_paths)
