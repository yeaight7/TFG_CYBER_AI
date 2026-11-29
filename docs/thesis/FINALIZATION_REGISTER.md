# Thesis finalization register

## Campaign evidence

- [x] Complete the final campaign, including the fresh MAIN and its Phase 2 inference. See the [accepted evidence and validated aggregates](../results.md#final-campaign-evidence).
- [x] Generate the campaign figures recorded in the [figure manifest](../../memoria/figuras/final_campaign/figure_manifest.json).

## Manuscript work before submission

- [ ] Integrate the fresh MAIN, direct validation, bootstrap, duplicate and shuffled-label controls, and the full 3M day split.
- [ ] Integrate the training-size ladder, 1M-row model-seed study, four targeted holdouts and matched RF comparisons. Use the [recorded split provenance](../reproducibility.md#why-the-seed-42-reference-differs-from-the-campaign) to explain the shared seed-42 split.
- [ ] Integrate the campaign’s Phase 2 inference and review the generated figures for inclusion.
- [ ] Replace or relegate historical MAIN, Check C, RF, bootstrap, duplicate, and Phase 2 result references where appropriate.
- [ ] Update the numeric result paragraph in the Abstract.
- [ ] Finalize Results, Discussion, Limitations, and Conclusions from campaign evidence.
- [ ] Populate final hardware/runtime and timing information from accepted `environment.json` and timing artifacts.
- [ ] Perform a final bibliography verification pass.
- [ ] Build from scratch and complete final PDF, print-scale, accessibility, and submission-format QA.

## Evidence and submission decisions

- Preserve the canonical Spanish PDF as a downloadable tracked deliverable. Keep artifact and privacy policy changes forward-only. Existing Git history remains the record of the earlier plans, research notes and audit decisions.
- Treat the June decision to leave the historical MAIN intact as separate from the later approved final campaign. The historical random-split results and duplicate analysis remain reproducible evidence for that split. The historical small Check C proxy motivated the full day study.
- Use the [locked campaign matrix](../../experiments/final_experiment_campaign.json) and [operating guide](../gpu_experimental_environment.md) for the final campaign. The full ladder aliases the fresh MAIN. Seed 42 aliases the 1M ladder cell. The seed study uses a fixed 1M-row and 1,324,741-timestep budget and describes sensitivity at that budget. The four held-out CSVs form a targeted generalisation study. Keep fold support, undefined metrics and the distinction between macro and pooled results visible.
- Derive the direct validation, bootstrap, duplicate analysis and lab inference from or verify them against the fresh MAIN. The 10,000-timestep shuffled-label control tests for leakage. A model checkpoint supports run-level recovery and is distinct from exact continuation of training. Report the runtime and actual host resources from the run evidence.
- Describe Phase 2 separately from CICIDS2017. The campaign used packets captured in an isolated home lab, with labels based on what the operator intended to generate. Any later inference is a separate run. [Capture provenance](../../pcaps/README.md) records the details still needed for a fully replayable capture-to-label process.
- Use the [canonical bibliography](../../memoria/memoria.bib). Verify metadata against original publications, especially closely related RL–IDS work and ambiguous survey entries. Review whether the manuscript distinguishes the original CICIDS2017 dataset from relabelled versions and limits novelty claims to the scoped experimental contribution.

## Final PDF checks

- [ ] The author confirms or manually adjusts the cover date for the defense.
- [ ] Perform a full LaTeX/Biber rebuild. Inspect the log for build errors, undefined or multiply defined references, and layout warnings. Review the page count and representative pages, including bibliography and appendices.
- [ ] Check the Spanish typography, figure/table lists, captions, and PDF metadata. Verify the file at print and screen scale.
- [ ] Check numeric claims and figures against their declared source JSON/CSV artifacts and run IDs. Preserve the disclosures for one-step learning, random-split overlap, historical proxy evidence, fixed-model bootstrap and limited laboratory validity. See the [figure checks](FIGURE_AUDIT.md).
