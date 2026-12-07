# AneuraFlow

AneuraFlow is a research pipeline for cerebral aneurysms: it finds aneurysm-shaped patches on a vessel surface from a point cloud, reconstructs blood velocity and wall shear stress from sparse measurements, and scores rupture risk from geometry. It was built between 28 November and 5 December 2026 as a single-person project, and every number below was measured on public data with the code in this repository. It is a research tool: nothing here is a medical device, and nothing here is a diagnosis.

## Pipeline stages

| Stage | What it does | Input | Output |
| --- | --- | --- | --- |
| 1. Detection | cuts patches out of a vessel surface and scores each with a PointNet++ network trained on IntrA | wall points (or fluid points), 6 channels | per-patch score, best patch, region of interest |
| 2. Flow | fits a Fourier-feature network to measured velocities and reads wall shear off the reconstructed field | fluid points plus velocity at a subset | held-out velocity error, wall-shear statistics |
| 3. Rupture risk | multimodal head over detection, flow and optional patient features | stage 1 and 2 outputs | one score in [0,1] with its label source stamped |
| Platform | browser viewer with a phone virtual-reality mode, wall-shear computation and an analytic verification page | uploaded geometry or fields | interactive 3D view, WSS field, report |

The three model stages also run in a separate literature-style analysis on AneuX (rupture) and on external detection sets (CMHA, AneuX patches), which is where the headline validation numbers come from.

## Quick start: run the pipeline on the bundled example

The repository bundles two real patient 4D-flow MRI cases from PURR (CC0, see `THIRD_PARTY_DATA.md`), so the pipeline runs without downloading anything.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

cd examples
python3 ../code/02_flow/pipeline/run.py --config config_purr_ICA007.json
```

That writes `out/purr_ICA007/report.json`, `summary.txt` and `patches.csv`. The second case is `config_purr_BAS111.json`. A run is about 11 seconds of flow fitting on one CPU, plus patch scoring.

Read the pipeline's own `code/02_flow/pipeline/README.md` before quoting any of its output. In short: the shipped detector checkpoint is a small synthetic-patch checkpoint that exercises the wiring, the wall shear is a near-wall estimate rather than a CFD solve, and the risk head is trained on a documented synthetic rule, not on patient outcomes.

## Headline results

Detection, IntrA, patient-grouped five-fold cross-validation, PointNet++:

| Metric | Value |
| --- | --- |
| AUC, pooled out-of-fold (2,025 patches) | **0.9818** (95% group-bootstrap interval 0.9768 to 0.9864) |
| AUC, mean of the five folds | 0.981 +/- 0.004 |
| Accuracy at threshold 0.5 | 0.918 |
| Shuffled-label control | 0.484 |

Detection, external sets, no retuning:

| Set | AUC | Sensitivity / specificity at 0.5 |
| --- | --- | --- |
| CMHA patches (105 aneurysm, 125 healthy) | **0.9605** | 63.8% / 100% |
| CMHA whole vessel | **0.9968** | 92.4% / 100% |
| AneuX patches (147 aneurysm, 294 healthy) | **0.9661** (interval 0.950 to 0.979) | 92.5% / 84.4% |

Two caveats that belong with those numbers. The CMHA whole-vessel area of 0.9968 is inflated by a size shortcut: a radius-only rule reaches about 0.9 on that set, so most of it is aneurysm-bearing arteries being larger than healthy ones. The CMHA patch sensitivity of 63.8% is the real cost of a fixed threshold of 0.5 on unseen data.

Flow, Module 2:

| Metric | Value |
| --- | --- |
| Held-out relative L2 velocity error | **11.8%** (11.8, 11.9, 13.9 across three seeds) |
| Nearest-neighbour interpolation baseline | 33.4% |
| Wall-shear correlation, with Fourier features | **0.923** across ten carotid geometries |
| Wall-shear correlation, without them | 0.522 |
| Local eight-neighbour average, for reference | 0.933 |

The Fourier encoding buys velocity accuracy and stability, not correlation against a local average.

Rupture, AneuX:

| Metric | Value |
| --- | --- |
| Geometry arm, out-of-fold (583 development rows) | **0.770** [0.731, 0.806] |
| Geometry arm, held out (152 rows, used once) | **0.741** [0.657, 0.825] |
| Published reference pipeline, same cohort | 0.743 |
| Geometry arm on external CMHA | 0.551 [0.426, 0.670] |
| Geometry arm recomputed from the released table | 0.768 [0.728, 0.806] |

Twelve size and shape scalars alone reach 0.779, which is why the paper calls the 170-index published set a redundant description of size and shape rather than 170 independent measurements.

PURR validation, Module 2, real patient 4D flow:

| Experiment | Network r | Nearest-neighbour baseline |
| --- | --- | --- |
| Random voxel hold-out, ICA007 | 0.386 | 0.472 |
| Random voxel hold-out, BAS111 | 0.273 | 0.373 |
| Slice hold-out, ICA007 | 0.148 | 0.439 |
| Slice hold-out, BAS111 | -0.719 | 0.277 |

This one is a negative result and is reported as such: on two real patients the network did not beat a one-line interpolation baseline. What the line contributes is the protocol and that measurement.

## Reproducing the paper's numbers

Every number above can be recomputed from `results/`. Nothing needs the raw datasets.

```bash
# detection ROC and area, pooled out-of-fold, plus the external ROC curves
cd code/04_figures && python3 03_charts_roc.py     # reads ../../results/*.csv, writes ../../figures/

# rupture geometry arm: fits the grouped five-fold model from the released table
cd code/03_rupture && python3 01_geometry_arm.py   # reads ../../results/aneux_dev_table.csv
                                                   # writes ../../results/rupture_*.npy

# then the rupture ROC and threshold figures
cd code/04_figures && python3 03_charts_roc.py

# the bar charts and the project figures
cd code/04_figures && python3 01_charts_main.py && python3 02_charts_supplementary.py
```

Where each number comes from:

| Number | File | Produced by |
| --- | --- | --- |
| IntrA out-of-fold scores, 2,025 patches | `results/sens_spec_scores.csv` | `code/01_detection/06_sens_spec.py` from the trained folds |
| Five-fold metrics (AUC, PR-AUC, accuracy, sensitivity at 90% specificity) | `results/metrics.json` | `code/01_detection/04_train.py --folds 5` |
| CMHA and AneuX external scores | `results/external_scores.csv`, `results/aneux_scores.csv` | `code/01_detection/07_external_check.py`, `09_aneux_check.py` |
| Flow velocity error and wall-shear correlations, three seeds | `results/module2_results.json` | `code/02_flow/01_module2_colab.py` |
| AneuX development table, 170 indices and fold assignments | `results/aneux_dev_table.csv` | released by the AneuX deposit, features recomputed |
| Rupture out-of-fold predictions | `results/rupture_oof.npy`, `rupture_repeats.npy`, `rupture_y.npy` | `code/03_rupture/01_geometry_arm.py` |
| PURR patient validation | `examples/*.npz` | `code/02_flow/purr/purr_run.py` |

The scripts are the ones that ran. They read and write paths relative to the directory they are run from, as shown above.

## Model weights

| File | What it is | What it reproduces |
| --- | --- | --- |
| `weights/model1/model1_mainsplit.pt` | the detector checkpoint shipped with the inference pipeline: PointNet++, 6 input channels, trained for 2 epochs on 420 synthetic patches | the pipeline's demo patch scores on a real case (best patch 0.371 on the carotid demo). Not the IntrA model, and not the paper's numbers. |
| `weights/model1/metrics.json` | metrics for that checkpoint on an 84-patch synthetic validation split | a smoke test only (AUC 1.0 on synthetic data means nothing) |
| `weights/risk_head.pt` | the multimodal risk head, trained on the documented synthetic rule (size, aspect ratio, detection score, low-shear fraction up) | the pipeline's risk score (0.596 on the carotid demo). No clinical meaning: `label_source` is synthetic. |

The five IntrA fold checkpoints and the detector that produced the 0.9818 were trained on Colab and are not in this material. The numbers they produced are: `results/sens_spec_scores.csv` holds every out-of-fold patch score, so the ROC curve and the area can be recomputed without the checkpoints. The training code that produced them is `code/01_detection/04_train.py`.

## What is not here

The raw datasets are not in this repository: they are large, and one of them (AneuX) is non-commercial. `THIRD_PARTY_DATA.md` gives each dataset's DOI, licence and what may be redistributed. The website and viewer application, the slide decks and the paper's source are separate artifacts.

## Licence

The code in this repository is released under the MIT licence; see `LICENSE`. Copyright (c) 2026 Fares Ahmed.

The data keep their own licences and are not covered by the MIT licence. `THIRD_PARTY_DATA.md` gives each dataset's DOI, licence and what may be redistributed.
