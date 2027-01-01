# Experiment index

The entry points and result tables below refer to the 29-page [manuscript](../paper/census_manuscript.pdf) and its [supplement](../paper/census_supplement.pdf). Row counts describe stored measurements.

| Paper location | Experiment | Code | Data |
| --- | --- | --- | --- |
| Sections 5.1, 5.3–5.4 and 5.6 | Core WTA, descriptor-length sweep, GACT, and ablations | [WTA package](../experiments/paper_unified/) | [Scene metrics](../results/wta/scene_metrics.csv.gz), 44,004 rows. |
| Section 5.4 and S3 | Random and Center48 | [Baseline entry point](../experiments/census_baselines/run.py) | [Scene metrics](../results/baselines/random_and_center_scene_metrics.csv.gz), 32,148 rows. |
| Section 5.5 and S5.2 | SGM and TRW-S | [Backend code](../experiments/kaggle_backend_study/) | [Scene metrics](../results/spatial_backends/scene_metrics.csv.gz), including 6,840 SGM and TRW-S evaluations, and [paired intervals](../results/spatial_backends/paired_intervals.csv). |
| S2 | Parameter sensitivity | [Sensitivity code](../experiments/kaggle_sensitivity/) | [Scene metrics](../results/parameter_sensitivity/scene_metrics.csv.gz), 46,284 rows, and [training statistics](../results/parameter_sensitivity/training_statistics.csv). |
| Section 5.2 and S4 | Alternative selection criteria | [Criterion implementations](../experiments/kaggle_objective_study/) | [Scene metrics](../results/selection_criteria/scene_metrics.csv.gz), 7,980 rows. |
| Section 5.3 and S5 | Joint moments, training scores and matching cost examples | [Moment analysis](../experiments/margin_mechanism_20261127/) and [figure scripts](../figures/scripts/) | [Training statistics](../results/margin_statistics/), [cost curves](../results/paper_tables/pixel_costs.csv), and [evidence trace](manuscript_evidence.md). |
| Section 5.6 and S6 | Candidate-set sampling sensitivity | [Candidate-set runner](../experiments/kaggle_candidate_sampling/run.py) | [Frozen sets](../configs/candidate_sets_frozen.json), [scene metrics](../results/candidate_sets/scene_metrics.csv.gz), 201,780 rows, and [mean reductions across sets](../results/candidate_sets/paired_decrease_across_sets.csv). |

