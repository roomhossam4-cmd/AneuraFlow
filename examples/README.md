# Bundled example

Two real patient cases from the PURR deposit (Brindise et al., doi 10.4231/M5F1-QC84, MRI subset 10.4231/C6DE-N845), licence CC0 1.0, so they can be redistributed and rerun freely.

| File | Contents |
| --- | --- |
| `ICA007_mri.npz` | internal carotid aneurysm, 4D-flow MRI: `xyz` (25,575 x 3 mm), `V` (13 phases x 25,575 x 3 m/s), `mask` (25,575) |
| `BAS111_mri.npz` | basilar-tip aneurysm: `xyz` (7,656 x 3 mm), `V` (20 phases x 7,656 x 3 m/s), `mask` (7,656) |
| `config_purr_ICA007.json`, `config_purr_BAS111.json` | pipeline configs that read the two cases |

Run one from this directory:

```bash
python3 ../code/02_flow/pipeline/run.py --config config_purr_ICA007.json
```

There are no wall points and no ground-truth wall shear in a 4D-flow MRI case, so stage 2 reconstructs the interior field and skips wall shear. That is expected, not a failure. Output lands in `../out/purr_ICA007/`.
