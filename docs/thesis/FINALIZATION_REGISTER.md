# Thesis finalization register

## Campaign evidence

- [x] Complete the final campaign, including the principal QRDQN model and its recorded laboratory evaluation. See the [accepted evidence and validated aggregates](../results.md#final-campaign-evidence).
- [x] Generate the campaign figures recorded in the [figure manifest](../../memoria/figuras/final_campaign/figure_manifest.json).

## November review draft

The [Spanish results chapter](../../memoria/capitulos/resultados.tex) reports the results of `final-experiment-v1-20261128T163450Z`. The local review PDF is `scratch/memoria-final-20261128/memoria.pdf` (184 A4 pages). The separate build preserves the versioned PDF supplied by the author. Formal submission is pending.

## Manuscript work before submission

- [x] Integrate the complete random partition, its direct evaluation and fixed-test controls, and the three-million-step day-based partition.
- [x] Integrate the training-size ladder, 1M-row model-seed study, four targeted holdouts and matched RF comparisons. Pairwise checks match the fingerprints of the training and test observations and labels.
- [x] Add training returns, loss and exploration; compare recorded trajectories across budgets, seeds and held-out files. Compare phase-specific training times and plot GPU telemetry from the principal QRDQN model. [Sources and checksums](FIGURE_AUDIT.md#training-and-resource-figures)
- [x] Integrate the campaign’s Phase 2 inference and review the generated figures for inclusion.
- [x] Use descriptive experimental names throughout the manuscript and defense notes. Keep the appendix focused on the records that support the reported results.
- [x] Update the numeric result paragraph in the Abstract.
- [x] Finalize Results, Discussion, Limitations, and Conclusions from campaign evidence.
- [x] Populate final hardware/runtime and timing information from accepted `environment.json` and timing artifacts.
- [ ] Perform a final bibliography verification pass.
- [x] Build the review draft separately with pdfLaTeX and Biber. Inspect the rendered pages at review scale.
- [ ] Complete final print, accessibility and submission-format checks on the approved deposit copy.

## Evidence and submission decisions

- Preserve the canonical Spanish PDF as a downloadable tracked deliverable. Keep artifact and privacy policy changes forward-only. Existing Git history remains the record of the earlier plans, research notes and audit decisions.
- Use the [locked campaign matrix](../../experiments/final_experiment_campaign.json) and [operating guide](../gpu_experimental_environment.md) for the final campaign. The full training-size point reuses the principal QRDQN model. The model with one million training rows and seed 42 is shared with the seed study. The seed study uses a fixed 1M-row and 1,324,741-timestep budget and describes sensitivity at that budget. The four held-out CSVs form a targeted generalisation study. Keep fold support, undefined metrics and the distinction between macro and pooled results visible.
- Derive the direct validation, bootstrap, duplicate analysis and lab inference from or verify them against the principal QRDQN model. The 10,000-timestep shuffled-label control tests for leakage. A model checkpoint supports run-level recovery and is distinct from exact continuation of training. Report the runtime and actual host resources from the run evidence.
- Describe Phase 2 separately from CICIDS2017. The campaign used packets captured in an isolated home lab, with labels based on what the operator intended to generate. Any later inference is a separate run. [Capture provenance](../../pcaps/README.md) records the details still needed for a fully replayable capture-to-label process.
- Use the [canonical bibliography](../../memoria/memoria.bib). Verify metadata against original publications, especially closely related RL–IDS work and ambiguous survey entries. Review whether the manuscript distinguishes the original CICIDS2017 dataset from relabelled versions and limits novelty claims to the scoped experimental contribution.

## Final PDF checks

- [ ] The author supplies the official cover date for submission. The current cover shows the working draft date.
- [x] Perform a full LaTeX/Biber rebuild. Inspect the log for build errors, undefined or multiply defined references, and layout warnings. Review the page count and representative pages, including bibliography and appendices.
- [x] Check the Spanish typography, figure/table lists, captions, and PDF metadata in the review draft.
- [x] Check numeric claims and figures against their declared source JSON/CSV artifacts and run IDs. Preserve the disclosures for one-step learning, random-split overlap, fixed-model bootstrap and limited laboratory validity. See the [figure checks](FIGURE_AUDIT.md).

The 184-page review PDF resolves all 90 cited bibliography entries and all 730 internal links. The build log reports no undefined references, missing characters or overfull boxes. The existing `microtype` footnote warning and underfull lines remain. All nine archived vector PDFs match their checksum manifest. The current manuscript includes nine evaluation figures and seven training and resource figures, each verified against its own manifest.

Figure 5.1 is on PDF page 108. Figure 6.14 is on PDF page 134, with the seed-sensitivity legend above the plotting area. Appendix D occupies PDF pages 183–184 and ends at D.3. The [figure audit](FIGURE_AUDIT.md) identifies the sources for each graphic. Print and accessibility sign-off, the author’s cover date and the publication metadata audit remain open.

The planned inference with frozen models will have its own run ID, input and outputs. The completed campaign already includes its recorded offline laboratory evaluation.
