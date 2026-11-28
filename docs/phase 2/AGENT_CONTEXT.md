# Phase 2 Context

This document covers **Phase 2 only**: the transition from offline dataset work to offline inference on traffic captured in a private lab.

Project-wide architecture, invariants, datasets, and current capabilities live in the [project context](../../.github/AGENT_CONTEXT.md).

## Scope

Phase 2 is currently scoped to:

- capturing traffic in a private lab
- extracting flow-level features
- mapping extracted flows to the canonical schema
- running offline inference with the trained RL model
- storing standalone evidence under `runs/phase2/` and fresh campaign evidence under the corresponding campaign attempt

## Out of Scope

The following are not part of the current Phase 2 baseline:

- active packet or flow blocking in production
- public internet exposure of the lab
- adversarial multi-agent RL
- large-scale operational deployment
- schema redesign

## Operational Guardrails

### Lab Safety

- keep the lab private and isolated
- only allow SSH access from controlled sources
- do not scan targets outside the lab
- avoid committing credentials or environment secrets

### Data and Repo Safety

- retain practical reproducibility and traceability evidence under the repository's
  current artifact policy
- use normal Git for appropriate lightweight evidence and Git LFS for approved
  large/binary evidence covered by `.gitattributes`
- respect `.gitignore` for intentionally excluded heavyweight, rebuildable, or
  sensitive generated exports
- treat `.gitattributes`, `.gitignore`, and
  [reproducibility.md](../reproducibility.md#experimental-artifact-versioning) as
  the authoritative Git/LFS policy; do not add arbitrary large files outside it
- do not document unverifiable claims as facts

## Run Tracking

Standalone Phase 2 inference uses this layout:

```text
runs/phase2/<RUN_ID>/
├── config.json
├── metrics.json
├── predictions.csv                  # commit-safe prediction columns only
├── predictions_sensitive_local.csv  # optional local-only metadata export
└── diagnostics.json                 # optional, when exported
```

By default, `predictions.csv` must not include IPs, ports, timestamps, or label columns. Full metadata exports require `--include-sensitive-metadata` and are written to the ignored local-only file `predictions_sensitive_local.csv`.

Fresh campaign attempts store predictions as `predictions.npz`, record diagnostics and run provenance, and disallow the sensitive metadata export.

## Maintained Entry Point

Use [`scripts/predict_real_traffic_v2.py`](../../scripts/predict_real_traffic_v2.py).
The [offline inference guide](phase2_plan.md) records the inputs, provenance,
and distinction between standalone and campaign attempts.

## Current Open Risk

Phase 2 still shows sensitivity to distribution shift between CICIDS2017 and real lab traffic. When documenting or analysing Phase 2 performance, always tie the claim to the exact run artifact because behaviour changed across committed runs.
