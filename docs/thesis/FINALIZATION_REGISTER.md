# Thesis finalization register

## Campaign evidence

- [x] Complete the final campaign, including the fresh MAIN and its Phase 2 inference. See the [accepted evidence and validated aggregates](../results.md#final-campaign-evidence).
- [x] Generate the campaign figures recorded in the [figure manifest](../../memoria/figuras/final_campaign/figure_manifest.json).

## November review draft

The [Spanish results chapter](../../memoria/capitulos/resultados.tex) reports the results of `final-experiment-v1-20261128T163450Z`. The local review PDF is `scratch/memoria-final-20261128/memoria.pdf` (188 A4 pages). The tracked PDF is an earlier working draft. Formal submission is pending.

## Manuscript work before submission

- [x] Integrate the fresh MAIN, direct validation, bootstrap, duplicate and shuffled-label controls, and the full 3M day split.
- [x] Integrate the training-size ladder, 1M-row model-seed study, four targeted holdouts and matched RF comparisons. The [recorded split provenance](../reproducibility.md#why-the-seed-42-reference-differs-from-the-campaign) documents weekday order for the campaign and alphabetical order for the June development run.
- [x] Add training returns, loss and exploration; compare recorded trajectories across budgets, seeds and held-out files. Compare phase-specific training times and plot the main run’s GPU telemetry. [Sources and checksums](FIGURE_AUDIT.md#training-and-resource-figures)
- [x] Integrate the campaign’s Phase 2 inference and review the generated figures for inclusion.
- [x] Keep figures and metrics from the development runs in the artifact record. Base the results chapter on the final campaign.
- [x] Update the numeric result paragraph in the Abstract.
- [x] Finalize Results, Discussion, Limitations, and Conclusions from campaign evidence.
- [x] Populate final hardware/runtime and timing information from accepted `environment.json` and timing artifacts.
- [ ] Perform a final bibliography verification pass.
- [x] Build the review draft separately with pdfLaTeX and Biber. Inspect the rendered pages at review scale.
- [ ] Complete final print, accessibility and submission-format checks on the approved deposit copy.

## Evidence and submission decisions

- Preserve the canonical Spanish PDF as a downloadable tracked deliverable. Keep artifact and privacy policy changes forward-only. Existing Git history remains the record of the earlier plans, research notes and audit decisions.
- Retain the June development run and its random-split and duplicate-analysis artifacts for traceability. The early, lower-budget Check C informed the full day study.
- Use the [locked campaign matrix](../../experiments/final_experiment_campaign.json) and [operating guide](../gpu_experimental_environment.md) for the final campaign. The full ladder aliases the fresh MAIN. Seed 42 aliases the 1M ladder cell. The seed study uses a fixed 1M-row and 1,324,741-timestep budget and describes sensitivity at that budget. The four held-out CSVs form a targeted generalisation study. Keep fold support, undefined metrics and the distinction between macro and pooled results visible.
- Derive the direct validation, bootstrap, duplicate analysis and lab inference from or verify them against the fresh MAIN. The 10,000-timestep shuffled-label control tests for leakage. A model checkpoint supports run-level recovery and is distinct from exact continuation of training. Report the runtime and actual host resources from the run evidence.
- Describe Phase 2 separately from CICIDS2017. The campaign used packets captured in an isolated home lab, with labels based on what the operator intended to generate. Any later inference is a separate run. [Capture provenance](../../pcaps/README.md) records the details still needed for a fully replayable capture-to-label process.
- Use the [canonical bibliography](../../memoria/memoria.bib). Verify metadata against original publications, especially closely related RL–IDS work and ambiguous survey entries. Review whether the manuscript distinguishes the original CICIDS2017 dataset from relabelled versions and limits novelty claims to the scoped experimental contribution.

## Final PDF checks

- [ ] The author supplies the official cover date for submission. The current cover shows the working draft date.
- [x] Perform a full LaTeX/Biber rebuild. Inspect the log for build errors, undefined or multiply defined references, and layout warnings. Review the page count and representative pages, including bibliography and appendices.
- [x] Check the Spanish typography, figure/table lists, captions, and PDF metadata in the review draft.
- [x] Check numeric claims and figures against their declared source JSON/CSV artifacts and run IDs. Preserve the disclosures for one-step learning, random-split overlap, fixed-model bootstrap and limited laboratory validity. See the [figure checks](FIGURE_AUDIT.md).

The review build resolved all 90 cited bibliography entries and 735 internal links. Its log contains no undefined references, missing characters or overfull boxes. It retains underfull text lines and the pre-existing `microtype` footnote-patch warning. All nine archived figure PDFs passed checksum verification. Figure 5.1 was inspected on PDF page 109 (printed page 87). Figure 6.14 on PDF page 135 uses the separate seed-sensitivity rendering with the legend above the axes. The seven additional training and resource figures were reproduced byte for byte and reviewed on PDF pages 120, 121, 129, 131, 134, 136 and 174. See the [figure audit](FIGURE_AUDIT.md) for the manuscript and archived versions. Print and accessibility sign-off, the author’s cover date and the publication metadata audit remain open.

The planned inference with frozen models will have its own run ID, input and outputs. The completed campaign already includes its recorded offline laboratory evaluation.
