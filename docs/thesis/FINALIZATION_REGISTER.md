# Thesis finalization register

## Campaign evidence

- [x] Complete the final campaign, including the fresh MAIN and its Phase 2 inference. See the [accepted evidence and validated aggregates](../results.md#final-campaign-evidence).
- [x] Generate the campaign figures recorded in the [figure manifest](../../memoria/figuras/final_campaign/figure_manifest.json).

## November review draft

The [Spanish results chapter](../../memoria/capitulos/resultados.tex) contains the accepted campaign evidence. The local review PDF is `scratch/memoria-final-20261128/memoria.pdf` (180 A4 pages). The tracked PDF is the earlier published version.

## Manuscript work before submission

- [x] Integrate the fresh MAIN, direct validation, bootstrap, duplicate and shuffled-label controls, and the full 3M day split.
- [x] Integrate the training-size ladder, 1M-row model-seed study, four targeted holdouts and matched RF comparisons. Use the [recorded split provenance](../reproducibility.md#why-the-seed-42-reference-differs-from-the-campaign) to distinguish the campaign’s matched random splits from the differently ordered June reference.
- [x] Integrate the campaign’s Phase 2 inference and review the generated figures for inclusion.
- [x] Replace or relegate historical MAIN, Check C, RF, bootstrap, duplicate, and Phase 2 result references where appropriate.
- [x] Update the numeric result paragraph in the Abstract.
- [x] Finalize Results, Discussion, Limitations, and Conclusions from campaign evidence.
- [x] Populate final hardware/runtime and timing information from accepted `environment.json` and timing artifacts.
- [ ] Perform a final bibliography verification pass.
- [x] Build the review draft separately with pdfLaTeX and Biber. Inspect the rendered pages at review scale.
- [ ] Complete final print, accessibility and submission-format checks on the approved deposit copy.

## Evidence and submission decisions

- Preserve the canonical Spanish PDF as a downloadable tracked deliverable. Keep artifact and privacy policy changes forward-only. Existing Git history remains the record of the earlier plans, research notes and audit decisions.
- Treat the June decision to leave the historical MAIN intact as separate from the later approved final campaign. The historical random-split results and duplicate analysis remain reproducible evidence for that split. The historical small Check C proxy motivated the full day study.
- Use the [locked campaign matrix](../../experiments/final_experiment_campaign.json) and [operating guide](../gpu_experimental_environment.md) for the final campaign. The full ladder aliases the fresh MAIN. Seed 42 aliases the 1M ladder cell. The seed study uses a fixed 1M-row and 1,324,741-timestep budget and describes sensitivity at that budget. The four held-out CSVs form a targeted generalisation study. Keep fold support, undefined metrics and the distinction between macro and pooled results visible.
- Derive the direct validation, bootstrap, duplicate analysis and lab inference from or verify them against the fresh MAIN. The 10,000-timestep shuffled-label control tests for leakage. A model checkpoint supports run-level recovery and is distinct from exact continuation of training. Report the runtime and actual host resources from the run evidence.
- Describe Phase 2 separately from CICIDS2017. The campaign used packets captured in an isolated home lab, with labels based on what the operator intended to generate. Any later inference is a separate run. [Capture provenance](../../pcaps/README.md) records the details still needed for a fully replayable capture-to-label process.
- Use the [canonical bibliography](../../memoria/memoria.bib). Verify metadata against original publications, especially closely related RL–IDS work and ambiguous survey entries. Review whether the manuscript distinguishes the original CICIDS2017 dataset from relabelled versions and limits novelty claims to the scoped experimental contribution.

## Final PDF checks

- [ ] The author confirms or manually adjusts the cover date for the defense.
- [x] Perform a full LaTeX/Biber rebuild. Inspect the log for build errors, undefined or multiply defined references, and layout warnings. Review the page count and representative pages, including bibliography and appendices.
- [x] Check the Spanish typography, figure/table lists, captions, and PDF metadata in the review draft.
- [x] Check numeric claims and figures against their declared source JSON/CSV artifacts and run IDs. Preserve the disclosures for one-step learning, random-split overlap, historical proxy evidence, fixed-model bootstrap and limited laboratory validity. See the [figure checks](FIGURE_AUDIT.md).

The review build resolved all 90 cited bibliography entries and 717 internal links. Its log contains no undefined references, missing characters or overfull boxes. It retains underfull text lines and the pre-existing `microtype` footnote-patch warning. All nine archived figure PDFs passed checksum verification. The manuscript uses a separate vector rendering for seed sensitivity, with its legend above the axes. See the [figure audit](FIGURE_AUDIT.md) for the manuscript and archived versions. Print and accessibility sign-off, the author’s cover date and the publication metadata audit remain open.

The planned inference with frozen models will have its own run ID, input and outputs. The completed campaign already includes its recorded offline laboratory evaluation.
