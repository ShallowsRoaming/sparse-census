# Reproduction

## Download and prepare the data

Download and extract the benchmark datasets outside the repository. The files needed for this study are listed below.

- **M1.** Download `MiddEval3-data-Q.zip` and `MiddEval3-GT0-Q.zip`. Extract both into the same parent directory, merging `MiddEval3/trainingQ`. Each of the 15 training pairs supplies `im0.png`, `im1.png`, and `disp0GT.pfm`. [Middlebury Stereo Evaluation v3](https://vision.middlebury.edu/stereo/submit3/)
- **M2.** Download the `*-perfect.zip` archive for each of these 13 scenes: Backpack, Bicycle1, Cable, Classroom1, Couch, Flowers, Mask, Shopvac, Sticks, Storage, Sword1, Sword2, and Umbrella. Extract the scene folders into one directory, with paths such as `m2-2014/Backpack-perfect/im0.png`. Use `im0.png`, `im1.png`, and `disp0.pfm`. [Middlebury 2014 archive](https://vision.middlebury.edu/stereo/data/scenes2014/zip/)
- **KITTI.** Download the stereo 2015 / flow 2015 / scene flow 2015 archive. Use its `training/` directory, which contains `image_2/`, `image_3/`, and `disp_occ_0/`. For the paper's D1-all scores, also download `devkit_scene_flow.zip` from the benchmark. [KITTI Stereo 2015](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo)

Run from the repository root, substituting your own data paths. For an M1-only run, supply `--m1` and `--out`. To reuse a previously converted M2 directory, use `--m2` with that directory.

```bash
python -m pip install -r requirements.txt
python prepare_data.py --m1 /data/MiddEval3/trainingQ --m2-source /data/m2-2014 --m2-output /data/m2-quarter --kitti /data/KITTI2015/training --out runs/local.frozen.json
```

The command verifies M1 and KITTI against the recorded file hashes. For M2, it checks the full-resolution files before resizing. It uses bilinear interpolation on RGB, nearest-neighbor sampling at the quarter-resolution grid origin for disparity, and multiplies disparity values by 0.25. The converted disparities must match the archived PFM files byte for byte. For the converted PNGs, it verifies the decoded RGB arrays so the result is portable across lossless encoder versions. See the [conversion audit](../configs/m2_conversion_verification.json), [RGB fingerprints](../configs/m2_rgb_fingerprints.json), and [input inventory](../configs/dataset_inputs.csv).

The local configuration binds your input files and source code to the settings in the [archived protocol](../configs/formal_protocol_frozen.json). It preserves the 12 leave-one-family-out splits for M1, the single M2 run trained on all 15 M1 pairs, and the five fixed KITTI folds of 40 evaluation scenes each. The [partition table](../configs/evaluation_partitions.csv) lists the training and evaluation membership, and the [KITTI fold map](../configs/kitti_folds.csv) lists the 200 assignments. Retain the local configuration and run directories to resume.

## Run the core WTA experiments

Run a small engineering check before starting a full run. Use the `M2` and `KITTI` examples only if you prepared those datasets.

```bash
cd experiments
python -m paper_unified preflight --config ../runs/local.frozen.json --dataset M1 --scene Adirondack --out ../runs/m1-preflight.json
python -m paper_unified preflight --config ../runs/local.frozen.json --dataset M2 --scene Backpack --out ../runs/m2-preflight.json
python -m paper_unified preflight --config ../runs/local.frozen.json --dataset KITTI --scene 000000_10 --out ../runs/kitti-preflight.json
```

The following commands train and evaluate every split in the selected datasets. Use `run --fold 1` in place of `batch` for a single M1 split, and then provide a dedicated output directory such as `../runs/M1/fold_1`. Training includes the archived GACT search budget. Evaluation saves the prediction arrays needed for later verification, so reserve disk space before running all folds.

```bash
python -m paper_unified batch --config ../runs/local.frozen.json --dataset M1 --out ../runs
python -m paper_unified batch --config ../runs/local.frozen.json --dataset M2 --out ../runs
python -m paper_unified batch --config ../runs/local.frozen.json --dataset KITTI --out ../runs
```

Each split saves `paths.json`, `masks.json`, training statistics, and per-scene metrics under `evaluation/`. Use `paper_unified export` with `--runs` listing the fold directories to export the core metrics to CSV. M1 bad3 and EPE are averaged within scene family and then across families. M2 uses an equal-weight mean across scenes. For KITTI, apply the official rescoring step below.

## Rescore KITTI predictions

The core runner saves WTA predictions and preliminary NumPy counts. The paper uses the original KITTI C++ scoring routine with KITTI PNG serialization. From the repository root, use the original ZIP and a C++ compiler with libpng and png++ installed. `--pngpp-include` points to the directory containing `png++/png.hpp`. On Windows, pass the full path to the MinGW `g++.exe` if it is outside `PATH`.

```bash
python score_kitti.py --config runs/local.frozen.json --devkit /data/devkit_scene_flow.zip --pngpp-include /usr/include --runs runs/KITTI/fold_0 runs/KITTI/fold_1 runs/KITTI/fold_2 runs/KITTI/fold_3 runs/KITTI/fold_4 --out runs/kitti-official.csv
```

The command verifies the downloaded devkit and regenerates the scoring adapter locally from the unchanged upstream function. For each method, length, and seed, compute D1-all as 100 times the sum of `official_png_bad` divided by the sum of `official_png_valid` across the 200 evaluation scenes. For GACT, average the five seed-level D1-all values. The [archived scorer provenance](../experiments/paper_results_20261103/official_kitti/PROVENANCE.json) identifies the exact toolkit and adapter.

Local verification covered all 684 input files consumed by the core experiments, including the quarter-resolution conversion of all 13 M2 scenes. One preflight passed for each dataset. For KITTI scene `000000_10` at K = 64, the regenerated scorer reproduced the archived counts for Proposed, Uniform sampling, and Diagonal covariance. These checks used the benchmark inputs and saved predictions. Full training was outside the verification run.

## Supplemental experiments on local inputs

Install GCC with OpenMP support. For official KITTI scoring, install libpng development files and png++ headers. On Windows, use MinGW-w64 and set `CENSUS_CXX` to its `g++.exe` (or add it to PATH). For spatial inference, download the TRW-S v1.3 archive from the upstream site. Prepare the optional native dependencies with paths to your downloads:

```bash
python prepare_dependencies.py --trws-zip /data/TRW_S-v1.3.zip --kitti-devkit /data/devkit_scene_flow.zip --pngpp-include /usr/include
```

Omit the TRW-S option if you are running only WTA, and omit both KITTI options if you are running Middlebury only. The native libraries and downloaded source code are generated locally. The publication uses official KITTI scoring; the preparation command verifies the devkit and the TRW-S archive against archived SHA-256 values.

The local entry point uses the same kernels and selection functions as the original study, the 18 published [frozen fits](../results/frozen_fits/), and the verified input configuration. It regenerates training anchor caches where needed. The original identifiers in the data files are retained for traceability.

```bash
python experiments/reproduce_study.py baselines --config runs/local.frozen.json --dataset M1 --fold 1 --out runs/studies --pilot
python experiments/reproduce_study.py objectives --config runs/local.frozen.json --dataset M1 --fold 1 --out runs/studies --pilot
python experiments/reproduce_study.py sensitivity --config runs/local.frozen.json --dataset M1 --fold 1 --out runs/studies --pilot
python experiments/reproduce_study.py spatial --config runs/local.frozen.json --dataset M1 --fold 1 --backend SGM --out runs/studies --pilot
```

The pilot runs exercise one evaluation scene. The objective pilot constructs all five paths to K=8 after verifying the original training moments and matching kernel. For full runs remove `--pilot` and repeat for M1 folds `1`–`12`, M2 fold `M1_all`, and KITTI folds `0`–`4`. The spatial study uses the archived training-only calibrated penalties, with `--backend SGM` or `--backend TRWS`. The original six-candidate calibration implementation is preserved in `experiments/kaggle_backend_study/calibrate.py`, and the selected settings are stored in `configs/spatial_selected_parameters.json`. Re-running its historical orchestration requires its original Kaggle staging environment.

Each local study writes a separate output directory with verified identity, available selection or training records, per-scene checkpoints and `per_scene_metrics.csv`. The separation of pilot and formal runs avoids cache collisions. Results can be summarized using `experiments/aggregate_scene_metrics.py --csv <all formal per-scene CSV files> --out runs/aggregate`; it checks complete scene coverage, uses family-equal M1 and scene-equal M2 aggregation, and pools KITTI pixel counts before computing rates. Random and GACT runs use seed-level means and sample standard deviations.

### Candidate-set sampling

```bash
python experiments/kaggle_candidate_sampling/run.py --config runs/local.frozen.json --group original --dataset M1 --fold 1 --output runs/candidate_sets --scene-limit 1
```

For the complete study omit `--scene-limit`, and repeat for each of the five groups (`original`, `sample1`, `sample2`, `sample3`, `sample4`) and 18 splits above. Jobs are independent and can be parallelized. Identical invocations resume the hashed scene checkpoints. For all 90 completed jobs:

```bash
python experiments/kaggle_candidate_sampling/summarize.py --config runs/local.frozen.json --runs runs/candidate_sets --out runs/candidate_summary
```

All 90 original selection sequences and fit certificates are archived in `results/candidate_sets/frozen_fits`. Their certificates retain the digests of the mining decisions and full moment arrays; the public runner can recompute those intermediate artifacts from the official datasets.

### Joint statistics

The actual training covariance matrices and paths are included in the 18 frozen fits. To reconstruct the M1-all comparison-level observations and verify the moments:

```bash
python experiments/margin_mechanism_20261127/extract_observations.py --images /data/MiddEval3/trainingQ
python experiments/margin_mechanism_20261127/analyze_mechanism.py
```

Outputs go to `runs/margin_mechanism`. The manuscript-ready figures are built through `figures/reproduce.py` from the archived statistical inputs. The original exploratory analysis and plotting implementations remain available for provenance.

### Verification scope

See [release verification](release_verification.md) for the measured local checks. Full-scale retraining and reevaluation use the original protocols and may take substantial compute time. The stored results cover the completed published studies. The historical Kaggle launch and collection scripts assume the staging layouts that were used for those runs; the local entry points above are intended for readers.

## Third-party software

- TRW-S v1.3 is an optional dependency under its [original license](../experiments/kaggle_backend_study/vendor/TRW_S-v1.3/LICENSE.TXT). The [author's download page](https://pub.ista.ac.at/~vnk/software.html) and the [archived source hashes](../experiments/kaggle_backend_study/vendor/PROVENANCE.json) identify the upstream snapshot. The modified solver is generated locally using the archived generate_native.py.
- KITTI scoring builds locally from the reader's copy of the [official development kit](https://s3.eu-central-1.amazonaws.com/avg-kitti/devkit_scene_flow.zip).
