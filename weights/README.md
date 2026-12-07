# Weights

| File | What it is | What it reproduces |
| --- | --- | --- |
| `model1/model1_mainsplit.pt` | detector checkpoint shipped with the inference pipeline: PointNet++, 6 input channels, trained for 2 epochs on 420 synthetic patches | the pipeline's demo patch scores (best patch 0.371 on the carotid demo). Not the IntrA model. |
| `model1/metrics.json` | metrics of that checkpoint on an 84-patch synthetic validation split | a smoke test only |
| `risk_head.pt` | multimodal risk head trained on the documented synthetic rule | the pipeline's risk score (0.596 on the carotid demo); no clinical meaning |

The five IntrA fold checkpoints that produced the paper's detection numbers were trained on Colab and are not in this material. `results/sens_spec_scores.csv` holds every out-of-fold patch score, so the ROC curve and area can be recomputed without them.
