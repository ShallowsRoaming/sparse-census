# Release verification

## Current figures

The current manuscript (29 pages) and supplement (9 pages) use 12 and 6 figures. All 18 figures were regenerated with the verified Playroom image and compared to the included PDFs at 144 dpi. All rendered pixels matched. The default data-only run covers 17 figures. Figure 8 uses the dataset-level run scores for both the Random and GACT standard deviations.

## Earlier experimental verification

Local release preparation, 19 December 2026. Scientific protocols and prior measurements were retained. Checks used Python 3.12, Windows, GCC/MinGW-w64 and the archived datasets and statistics. The exact versions of the direct Python dependencies in the verification environment are listed in `requirements-verified.txt`.

| Check | Result |
| --- | --- |
| Dataset identity | All 684 consumed input files verified; all 13 M2 quarter-resolution conversions checked, including decoded RGB identity and PFM hashes. |
| Figure regeneration | All 23 figures referenced by the previous 30-page manuscript and 9-page supplement regenerated. All rendered pixels agreed with the original figure PDFs at 144 dpi, and Arial fonts were verified. The five qualitative scenes use 15 archived predictions, checked against the original prediction hashes, full-image evaluation support and error counts. |
| Core WTA tests | 9 passed, including split isolation, small complete runs, checkpoint reuse and evaluation support. |
| Alternate criterion tests | 6 passed, including full-cost and pairwise objective computations, tie breaking and border extension. |
| Spatial backend tests | 6 passed, including SGM recurrence, TRW-S checks and cost-volume agreement. |
| Candidate-set local pilot | Original candidate set, M1 fold 1: all 177 Adirondack records matched archive prediction hashes, evaluation support, error pixels and valid pixels. The fit was recomputed on the other 14 images. |
| Random and Center48 pilots | M1 Adirondack and KITTI 000008_10: four results reproduced exactly in prediction and evaluation-support hashes and error counts. Official KITTI source was prepared from the pinned original development kit. |
| Sensitivity pilot | M1 fold 1, six configurations and seven lengths: all 42 Adirondack results matched the archived predictions and evaluation counts. |
| Alternative criteria pilot | M1 fold 1: all nine archived population means and covariances verified from training observations, matching checked on training images, all five paths constructed through K=8. |
| Spatial pilots | M1 Adirondack, Proposed K=8, SGM and TRW-S (40 iterations): both prediction hashes and evaluation counts matched the archive. |
| Candidate-fit archive | 90 verified completed-job fit certificates and selection paths retained. Each source training artifact was checksum-verified before copying the certificate and path. |

The public local study entry points use saved original fits, local data roots and the original scientific kernels. Full training and evaluation of all published configurations, full alternative-criterion held-out evaluation, all parameter choices, and calibration-grid regeneration were outside this packaging verification. Full experiment results are retained for every published study. The TRW-S and KITTI software is prepared from upstream archives. The previously unused performance-profile figure is included as an archival manuscript asset; the referenced figures are the reproducible figure set.

## Packaging changes

- The latest manuscript and supplementary material, figure sources, and data were synchronized. No change to the manuscript analysis or source results was made during packaging.
- Original archived identifiers and byte hashes were preserved. Files with portability adaptations have a separate release digest in `source_map.csv`. The `.gitattributes` file disables automatic newline conversion for the preserved content.
- Historical queue-specific scripts are included for traceability when useful. Three private backend-collection scripts (`analyze_all_backends.py`, `analyze_error_transfer.py`, `test_formal_audit.py`) and the superseded historical M2 rescaling script (`m2_scale_eval.py`) depend on private orchestration modules; they were omitted from the Git release. Their originals remain in the experiment workspace. The public generation and study entry points replace their relevant functions.
- Benchmark raw data, credentials, executable binaries, and separately downloaded native dependencies are excluded from the Git release. The archived predictions and paper figure assets are retained. The MIT license applies to project-authored code; third-party terms are described in `NOTICE.md`.
