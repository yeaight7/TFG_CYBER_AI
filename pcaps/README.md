# Phase 2 capture provenance

The full flow table contains 2,000,000 records, including 1,500,000 labeled
benign and 500,000 labeled attack. The operator generated and captured the
packets in an isolated home lab, extracted flow features and assigned labels
according to the intended activity. Capture, extraction and labeling were
manual. The saved input hash identifies the resulting flow table. Reconstructing
it from packets would also require the original capture inventory, extractor
settings and flow-level labeling procedure.

The official campaign, `final-experiment-v1-20261128T163450Z`, used
`lab_capture_traffic.csv`, a private, Git-ignored input of 864,249,235 bytes
with SHA-256
`0dc635ed3456006f6b155779b50db8efe550b39845df2f3523e3bfd7f2b13872`.
See the [accepted campaign configuration](../runs/final_campaign/final-experiment-v1-20261128T163450Z/attempts/phase2_fresh_main/attempt-1/config.json)
and the [offline inference guide](../docs/phase%202/AGENT_CONTEXT.md).
