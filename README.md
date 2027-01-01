# Understanding Sparse Census for Stereo Matching through Joint Margin Statistics

Research code and reproducibility materials for the accompanying manuscript and supplementary material.

## Contents

| Directory | Contents |
| --- | --- |
| [paper](paper/) | Manuscript (30 pages), supplement (9 pages), and LaTeX sources |
| [experiments](experiments/) | Census comparison selection, stereo matching, study-specific implementations and tests |
| [configs](configs/) | Candidate pairs, random seeds, hyperparameters, training and evaluation partitions |
| [results](results/) | Scene-level measurements, training statistics, frozen selection paths, and figure inputs |
| [figures](figures/) | Figure-generation scripts |
| [docs](docs/) | [Reproduction guide](docs/reproduction.md), [experiment index](docs/experiment_index.md), and file provenance |

## Reading the revised paper

The archived [evidence notes](docs/manuscript_evidence.md) use earlier numbering. Their Section 5.2, Figures 3-6 correspond to Section 5.3, Figures 4-7 in the current manuscript. The candidate-set analysis is discussed in Section 5.6 and Supplementary Section S6.

Supplementary Table S2 reports baseline minus Proposed. The archived K=48 paired baseline results use Proposed minus baseline. For an estimate d and interval [L, U], the table reports -d and [-U, -L].

## Getting started

Python 3.12 is recommended. The direct dependencies in the verified environment are recorded in [requirements-verified.txt](requirements-verified.txt). The native accelerated studies also require GCC with OpenMP. See the reproduction guide for optional dependencies.

```bash
python -m pip install -r requirements.txt
python verify_release.py
python figures/reproduce.py --output runs/figures
```

The figure command rebuilds the 20 statistical figures with the archived results. Install Arial from a licensed system font installation for the same typesetting as the manuscript. After [preparing the datasets](docs/reproduction.md), supply `--config runs/local.frozen.json` to rebuild all 23 referenced figures, including the three qualitative panels. These use archived disparity predictions and the downloaded benchmark images and ground truth.

## Experiments

Download the Middlebury and KITTI datasets from their official websites and use `prepare_data.py` to verify the inputs and construct local configurations. The [reproduction guide](docs/reproduction.md) provides complete commands for training, WTA evaluation, official KITTI scoring, the additional baselines, selection criteria, parameter sensitivity, spatial backends and candidate-set sensitivity. The benchmark downloads are external dependencies.

The [experiment index](docs/experiment_index.md) maps paper sections to the corresponding implementation and data. The [source map](docs/source_map.csv) records the original paths and SHA-256 digests of archived artifacts, including adaptations needed to run them on a different machine. [Release verification](docs/release_verification.md) describes the actual checks performed when packaging this repository.

## License and citation

Project-authored software is licensed under the [MIT License](LICENSE). See [NOTICE](NOTICE.md) for third-party software and other research artifacts. Citation metadata is provided in [CITATION.cff](CITATION.cff).
