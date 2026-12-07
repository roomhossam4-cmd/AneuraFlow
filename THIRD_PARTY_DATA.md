# Third-party data

Every dataset this project uses is public. None of them is bundled here except the two PURR MRI cases in `examples/`, which are CC0. What the repository does carry is derived material: per-patch and per-vessel score tables, one development feature table, and trained weights. This file says, per dataset, what the licence allows and what was actually shipped.

| Dataset | What it is in this project | DOI / location | Licence | Redistribute derived material? |
| --- | --- | --- | --- | --- |
| IntrA | 1,694 healthy and 331 aneurysm vessel surfaces, patch-level detection training and cross-validation | github.com/intra3d2019/IntrA | Open for research with attribution to the IntrA authors. The repository states research use and asks for citation; no separate open licence is declared. | Only derived scores, with attribution. No meshes are shipped. `results/sens_spec_scores.csv` holds scores and patient ids only. |
| CMHA | 105 aneurysm and 125 healthy surface patches, plus whole-vessel surfaces; external detection check and external rupture cohort | figshare 10.6084/m9.figshare.26965450 | CC BY 4.0 | Yes, with attribution. Only derived score tables are shipped (`results/external_scores.csv`, `results/aneux_scores.csv`). |
| AneuX | 750 aneurysm geometries with rupture status; rupture model development and held-out test | Zenodo 10.5281/zenodo.6678442 | CC BY-NC 4.0 | Yes for non-commercial research with attribution. `results/aneux_dev_table.csv` is derived from the released development table (170 recomputed indices, fold assignments) and carries CC BY-NC 4.0. This repository is non-commercial research; a commercial user must obtain the data from the deposit under its own terms. |
| PURR | two patient cerebral aneurysms with in-vivo 4D-flow MRI, in-vitro PIV and CFD; the patient validation line | 10.4231/M5F1-QC84 (version 1.0, Purdue University Research Repository, 2019), subsets 10.4231/C6DE-N845 (MRI) and 10.4231/5RW6-4Z50 (CFD) | CC0 1.0 | Yes, no conditions. `examples/ICA007_mri.npz` and `examples/BAS111_mri.npz` are the MRI subsets, redistributed here under CC0 with attribution in this file. |
| Eulzer carotid CFD archive | ten carotid geometries with CFD wall shear, used for the flow and wall-shear correlation work | Zenodo 10.5281/zenodo.10695923 | CC BY 4.0 | Yes, with attribution. Not shipped: 17 MB, and the pipeline README says how to fetch and prep it. |

## Notes

- The project did not collect any new patient data. Every patient case used here comes from a public deposit listed above.
- PURR citation: Brindise M., Rothenberger S., Dickerhoff B., Schnell S., Markl M., Saloner D., Rayz V., Vlachos P. In vitro volumetric particle velocimetry, computational fluid dynamics (CFD), and in vivo 4D flow MRI hemodynamic data in two patient-specific cerebral aneurysms. Purdue University Research Repository, version 1.0, 2019. DOI 10.4231/M5F1-QC84 (MRI subset 10.4231/C6DE-N845, CFD subset 10.4231/5RW6-4Z50). Licence CC0 1.0. Accessed 3 December 2026.
- PURR's processing code (`github.com/mbrindise/IAHemodynamics`) carries no licence, so none of it was read, copied or adapted. Every line of the pipeline is original.
- The CMHA deposit's own file names contain the string `AHMU` (for example `3D_aneurysm_artery_AHMU1218001.stl`). Those names are kept exactly as the deposit spells them so that `results/external_scores.csv` joins back to the released files. `AHMU` and `CMHA` are the same release; the project uses CMHA everywhere else.
- Attribution text for reuse: cite the original dataset papers, listed in the paper's reference list, and this repository.
