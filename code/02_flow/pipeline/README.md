# AneuraFlow inference pipeline

Detection -> flow reconstruction -> rupture-risk head, in one command, on one
case at a time. Written from scratch in this project.

```
python3 run.py --config config.json
```

That is the whole entry point. Everything the run uses is in the config file;
everything it produces lands in `out/<case_id>/`.

> Research tool. Detection scores are uncalibrated patch scores, wall shear is a
> near-wall estimate rather than a CFD solve, and the risk head is trained on a
> synthetic rule, not on patient outcomes. Nothing here is a medical device and
> nothing here is a diagnosis.

## Install

```
pip install -r requirements.txt      # torch, numpy, scipy
```

Model 1 (the detector) lives outside this folder. Point the pipeline at it with
the environment variable `ANEURAFLOW_MODEL1` (default
`/downloads/m1/aneuraflow-model1`).

## The three stages

| stage | what it does | what it needs | what it gives |
| --- | --- | --- | --- |
| 1 detect | cuts patches out of the vessel surface and scores each one with Model 1 (PointNet++ tiny) | wall points (or fluid points if there is no wall) | per-patch scores, the best patch, and the region (centre + radius) that stage 2 focuses on |
| 2 flow | fits a Fourier-feature network to the measured velocities, then reads wall shear off the reconstructed field | fluid points + velocity at a subset of them | held-out velocity error, wall shear statistics in the region |
| 3 risk | multimodal head over detection + flow + optional patient features | stage 1 and 2 outputs | one score in [0,1], with its label source stamped |

## Input: the `case` block

```json
"case": {"id": "case_k_006_left", "source": "carotid_npz",
         "path": "/downloads/colab3/carotid_cases.npz"}
```

Three sources, all `.npz`:

**`carotid_npz`** - Eulzer carotid CFD archive (Zenodo 10.5281/zenodo.10695923, CC BY 4.0).
Keys `<id>__xt`, `<id>__vs`, `<id>__xw`, `<id>__ws`, or plain `xt`, `vs`, `xw`, `ws`.
Positions are stored in **metres** and are converted to mm automatically (the
conversion is recorded in the report as `position_units_in`). Velocity is m/s,
wall shear is Pa.

**`purr_mri_npz`** - PURR 3312 4D-flow MRI (CC0). Keys `xyz`, `V` (phases, nodes, 3),
`mask`. There are **no wall points and no ground-truth wall shear** in this source,
so stage 2 reconstructs the field and skips wall shear. `"phase": "peak"` picks the
phase with the highest mean speed; an integer picks that phase index.

**`generic_npz`** - your own prepped case. Required: `fluid` (N,3 mm), `vel` (M,3 m/s).
Optional: `vidx` (M,) indices of the measured points into `fluid` (default: all),
`wall` (K,3 mm), `wss` (K,) Pa for a post-hoc correlation only.

## Config reference

```json
{
  "case":    {"id": "...", "source": "carotid_npz|purr_mri_npz|generic_npz", "path": "..."},
  "detect":  {"ckpt_dir": "weights/model1", "patch_radius_mm": 4.0, "n_patches": 24,
              "tta": 8, "seed": 7},
  "flow":    {"steps": 1500, "nfreq": 24, "width": 128, "layers": 4, "sigma": 4.0,
              "lr": 0.001, "batch": 2048, "test_frac": 0.25, "seed": 0,
              "wss_delta_mm": 0.2},
  "risk":    {"mode": "trained|heuristic", "weights": "weights/risk_head.pt",
              "patient": {"age": 58, "size_mm": 7.0, "aspect_ratio": 1.4}},
  "out_dir": "out"
}
```

- `detect.ckpt_dir` - folder of `*.pt` Model 1 checkpoints; several are averaged.
  If it is empty or missing, the stage falls back to a documented geometric
  protrusion statistic and says so in the report (`mode`).
- `detect.n_patches` - how many patches, spread by farthest-point sampling.
- `flow.steps` - Adam steps for the flow network. 1500 is about 11 s on one CPU.
- `flow.wss_delta_mm` - how far off the wall the near-wall probe sits. Wall shear
  is `mu * |v(probe)| / delta` with `mu = 0.00345 Pa.s`.
- `risk.mode` - `trained` loads `risk.weights`; `heuristic` applies the same rule
  directly with no network.

## Output: `out/<case_id>/`

- `report.json` - the whole run: config, case metadata, every patch, flow metrics,
  wall-shear statistics, risk features and score, and the provenance strings that
  say what each number is.
- `summary.txt` - the same as readable text.
- `patches.csv` - `patch, x_mm, y_mm, z_mm, n_points, score, score_sd`.

Key report fields: `detect.mode`, `detect.case_score`, `detect.region`,
`flow.velocity_rel_l2_heldout`, `flow.wss.*`, `risk.score`, `risk.label_source`,
`risk.clinical_validity`.

## What is real and what is simplified (read before quoting anything)

**Detection is real code, weakly trained here.** The network is Model 1's
PointNet++ tiny, written from scratch in this project and validated separately on
IntrA (5-fold patient-grouped CV, ROC-AUC about 0.98). The checkpoint shipped in
`weights/model1/` is **not** that model: it was trained on 420 **synthetic**
patches for **2 epochs** so the pipeline could be exercised end to end on a real
case. Point `detect.ckpt_dir` at the real IntrA checkpoints for real scores. Patch
scores are uncalibrated either way and are not probabilities.

**Flow is real and trained per case.** The network sees only the measured
velocities (a random `test_frac` of them is held out and never trained on), and the
reported error is on that held-out part. Wall shear is **not** a CFD solve: it is
`mu * |v| / delta` at a probe `wss_delta_mm` off the wall, so it inherits every
error of the reconstructed field near the wall. Ground-truth wall shear, where the
case has it, is used **only** for the reported correlation, never for training.

**The risk head has no real labels.** None of this project's data carries a
rupture outcome (PURR: two aneurysms, no outcome; Eulzer: carotid CFD, no outcome;
IntrA: aneurysm-vs-healthy vessel). So `train_risk.py` fits the head to a
documented synthetic rule - size, aspect ratio, detection score and low-shear
fraction up; mean wall shear down - and the report stamps
`label_source` and `clinical_validity: none`. It demonstrates the wiring and the
feature contract. It predicts nothing about a patient.

**Not implemented:** no training of the detector inside the pipeline, no CFD
solve, no uncertainty quantification, no calibration of the detection score, no
patient-level validation, and no GPU path (everything is CPU).

## Demo runs (numbers from this workspace, one seed each)

Carotid `case_k_006_left`, 24 patches, 1500 flow steps: best patch score 0.371 at
centre (-22.8, 16.3, -75.1) mm; held-out velocity error 20.4%; wall shear in the
region mean 2.83 Pa (min 0.64, max 8.20), low-shear fraction 0.02, correlation
with ground truth 0.723; risk 0.596. 16.7 s total.

PURR `ICA007` (no wall points), 16 patches, 1500 flow steps: best patch score 0.365;
held-out velocity error 111.6% - the pipeline runs, the flow fit on 1797 MRI nodes
is poor, and the report says so; wall shear skipped because the source has no wall;
risk 0.608. 10.6 s total.

## Adding a case

1. Prep an `.npz` with `fluid`, `vel` (and `wall`, `wss` if you have them).
2. Copy `config.json`, change `case.id`, `case.source`, `case.path`.
3. Run `python3 run.py --config your_config.json`.

## Added 4 Dec 2026 (v1.1): fields, plots, cycle metrics, stress

Existing behaviour is unchanged: the carotid demo gives the same numbers as v1.0
(velocity error 20.4%, WSS region mean 2.829 Pa, truth correlation 0.723, risk 0.596).

New outputs of `python3 run.py --config config.json`, in `out/<case>/`:
- `fields.npz`: `fluid_xyz_mm`, `velocity_ms`, `speed_ms`, `viscous_von_mises_pa`,
  `loss_history`, and when wall points exist `wall_xyz_mm`, `wss_pa`.
- `fig_velocity3d.png`, `fig_wss.png`, `fig_von_mises_viscous.png`, `fig_loss.png`.

New command for multi-phase data (OSI, RRT, TAWSS): `python3 run_cycle.py --config config_cycle_piv.json`.
Input: npz with `xyz` (N,3) mm, `V` (T,N,3) m/s, `t` seconds, T >= 8. Writes `cycle.npz`,
`cycle_report.json`, `fig_cycle_wall.png`.

Tests: `python3 -m pytest tests` (21 tests: OSI/RRT/TAWSS definitions and edge cases,
lattice wall shear units, stress and von Mises closed forms, gradient units).

### What each new output is, and is not
- **Von Mises** here is FLUID VISCOUS stress, sqrt(1.5 s:s) of the deviatoric Cauchy stress, in
  Pa. It is not wall structural stress; there is no wall thickness or material model in this
  project. On the AneuG synthetic volume it was scored against the CFD tensor (held-out phases,
  3 seeds: RMSE 2.45 Pa, R2 0.847, r 0.927, reference mean 4.6 Pa). On real data it is
  unvalidated and resolution dependent. See `docs/VON_MISES_NOTE.md`.
- **OSI/RRT** need a cardiac cycle with the shear VECTOR over time. The carotid line has two
  time points: not computable, and the code refuses it. PIV (309/358 phases) and MRI (13/20)
  are computed but unvalidated, and OSI is biased up by noise. Only the AneuG synthetic line
  was validated against CFD.
- **Loss plot** shows the data term only; the pipeline network has no physics term.
- Architecture and its open question (pipeline net vs research net never compared):
  `docs/ARCHITECTURE.md`.
- Viscosity 0.00345 Pa.s is assumed for all real data.
