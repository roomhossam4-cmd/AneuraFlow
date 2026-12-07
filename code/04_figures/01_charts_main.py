import numpy as np
import matplotlib.pyplot as plt
from charts_common import save, hbars, vbars, BL, OR, GR, RD, GY, PU

# g01 app repair: mesh size
fig, ax = plt.subplots(figsize=(6.4, 2.9))
ax.bar(["Before repair", "After repair"], [455, 0.4], color=[RD, GR], width=0.5)
ax.set_yscale("log")
ax.set_ylabel("VTP file size (MB, log scale)")
for i, v in enumerate([455, 0.4]):
    ax.text(i, v * 1.6, ("455 MB" if i == 0 else "0.4 MB"), ha="center", fontsize=9)
ax.set_ylim(0.1, 3000)
ax.set_title("Phase 1: mesh size before and after the repair")
save(fig, "g01_app_mesh.png")

# g02 computed WSS vs solver column
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9),
                        gridspec_kw={"width_ratios": [1, 1.3]})
axs[0].bar(["Computed WSS"], [0.74], color=BL, width=0.4)
axs[0].axhline(1.0, color=RD, ls="--", lw=1.2)
axs[0].text(0.32, 1.01, "solver value", color=RD, fontsize=8)
axs[0].set_ylim(0, 1.2)
axs[0].set_ylabel("Fraction of solver WSS")
axs[0].text(0, 0.78, "0.74", ha="center", fontsize=9)
axs[0].set_title("Level agreement")
lab = ["Pearson r", "RMSE (Pa)", "Ratio"]
val = [0.699, 0.514, 0.74]
axs[1].bar(lab, val, color=[BL, OR, BL])
for i, v in enumerate(val):
    axs[1].text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
axs[1].set_ylim(0, 0.95)
axs[1].set_title("Verification against the CFD column")
fig.suptitle("Phase 1: WSS computed from the flow field vs the CFD column (one case)",
             y=0.995, fontsize=9.5, fontweight="bold")
save(fig, "g02_wss_check.png")

# g03 analytic Poiseuille check
fig, ax = plt.subplots(figsize=(6.2, 2.9))
lab = ["1 neighbour\n(fine mesh)", "10 neighbours\n(low end)", "10 neighbours\n(high end)"]
val = [0.5, 5.0, 16.0]
ax.bar(lab, val, color=[GR, OR, RD])
for i, v in enumerate(val):
    ax.text(i, v + 0.4, f"{v:g}%", ha="center", fontsize=9)
ax.set_ylabel("Error vs analytic Poiseuille WSS (%)")
ax.set_ylim(0, 19)
ax.set_title("Phase 1: analytic check of the WSS estimator")
save(fig, "g03_poiseuille.png")

# g04 data composition
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7))
for ax, vals, labs, cols, title in [
    (axs[0], [1694, 215], ["Healthy\nsegments", "Aneurysm\nsegments"], [GY, BL], "IntrA (detection)"),
    (axs[1], [474, 261, 15], ["Unruptured", "Ruptured", "Unlabelled"], [GY, RD, OR], "AneuX (rupture)"),
    (axs[2], [77, 28], ["Ruptured", "Not ruptured"], [RD, GY], "CMHA (external)"),
]:
    ax.bar(labs, vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + max(vals) * 0.02, str(v), ha="center", fontsize=8.5)
    ax.set_title(title, fontsize=9)
    ax.set_ylim(0, max(vals) * 1.18)
    ax.tick_params(axis="x", labelsize=7.5)
fig.suptitle("Data composition of the three labelled sets", y=0.995,
             fontsize=9.5, fontweight="bold")
save(fig, "g04_data_composition.png")

# g05 detection AUC
fig, ax = plt.subplots(figsize=(7.0, 3.0))
hbars(ax, ["Plain PointNet (IntrA, 5-fold)", "PointNet++ (IntrA, 5-fold)",
           "External: CMHA patches", "External: AneuX patches"],
      [0.877, 0.981, 0.961, 0.966], [GY, BL, GR, GR], xlim=(0, 1.1))
ax.axvline(0.5, color="k", ls=":", lw=0.8)
ax.set_xlabel("ROC AUC (dotted line = chance)")
ax.set_title("Module 1: detection AUC, internal and external")
save(fig, "g05_detection_auc.png")

# g06 detection controls
fig, ax = plt.subplots(figsize=(7.0, 3.0))
hbars(ax, ["PointNet++ (model)", "Logistic on tabular features",
           "Best single feature", "Shuffled labels (control)",
           "Coordinates only (xyz)"],
      [0.981, 0.795, 0.716, 0.484, 0.980], [BL, GY, GY, RD, BL], xlim=(0, 1.1))
ax.axvline(0.5, color="k", ls=":", lw=0.8)
ax.set_xlabel("ROC AUC")
ax.set_title("Module 1: controls")
save(fig, "g06_detection_controls.png")

# g07 external sens/spec
fig, ax = plt.subplots(figsize=(6.8, 2.9))
lab = ["CMHA\npatches", "CMHA\nwhole vessel", "AneuX\npatches"]
sens, spec = [63.8, 92.4, 92.5], [100.0, 100.0, 84.4]
x = np.arange(3)
ax.bar(x - 0.18, sens, 0.36, color=BL, label="Sensitivity")
ax.bar(x + 0.18, spec, 0.36, color=OR, label="Specificity")
for i in range(3):
    ax.text(x[i] - 0.18, sens[i] + 1.5, f"{sens[i]:.1f}", ha="center", fontsize=8)
    ax.text(x[i] + 0.18, spec[i] + 1.5, f"{spec[i]:.1f}", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(lab, fontsize=8)
ax.set_ylim(0, 136)
ax.set_ylabel("%")
ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=8)
ax.set_title("Module 1: external validation at threshold 0.5")
save(fig, "g07_external_sensspec.png")

# g08 unseen 40-patch test
fig, ax = plt.subplots(figsize=(6.6, 2.7))
cats = ["Healthy mean", "Aneurysm mean", "Miss: f2_ane_AN142", "Uncertain: f2_hea_AN11",
        "Uncertain: f5_ane_AN139"]
vals = [0.036, 0.878, 0.262, 0.457, 0.594]
cols = [GY, BL, RD, OR, OR]
ax.bar(cats, vals, color=cols)
ax.axhline(0.5, color="k", ls="--", lw=1)
ax.text(4.35, 0.52, "decision threshold", fontsize=7.5, ha="right")
for i, v in enumerate(vals):
    ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.5)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Model score")
plt.setp(ax.get_xticklabels(), rotation=12, ha="right", fontsize=7.5)
ax.set_title("Module 1: unseen test, 40 patches (39 correct at 0.5)")
save(fig, "g08_unseen_patches.png")

# g09 flow sparse test
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
names = ["PINN", "kNN-8", "Nearest"]
axs[0].bar(names, [11.7, 33.4, 30.4], color=[BL, GY, GY])
for i, v in enumerate([11.7, 33.4, 30.4]):
    axs[0].text(i, v + 1, f"{v}%", ha="center", fontsize=9)
axs[0].set_ylim(0, 42)
axs[0].set_title("Velocity error (lower is better)")
axs[1].bar(names, [0.917, 0.920, 0.824], color=[BL, GY, GY])
for i, v in enumerate([0.917, 0.920, 0.824]):
    axs[1].text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=9)
axs[1].set_ylim(0.6, 1.0)
axs[1].set_title("WSS correlation (higher is better)")
fig.suptitle("Module 2: sparse test on the carotid CFD line", y=0.995,
             fontsize=9.5, fontweight="bold")
save(fig, "g09_flow_sparse.png")

# g10 blocked test
fig, ax = plt.subplots(figsize=(6.8, 3.0))
cases = ["006_left", "004_right", "010_left"]
ax.bar(np.arange(3) - 0.18, [0.247, 0.724, 0.065], 0.36, color=GY,
       label="Data only")
ax.bar(np.arange(3) + 0.18, [0.426, 0, 0], 0.36, color=OR,
       label="Physics in hidden zone (recorded for 006_left only)")
ax.set_xticks(range(3))
ax.set_xticklabels(cases)
ax.set_ylabel("Blocked WSS correlation")
ax.set_ylim(0, 0.9)
for i, v in enumerate([0.247, 0.724, 0.065]):
    ax.text(i - 0.18, v + 0.018, f"{v:.3f}", ha="center", fontsize=8.5)
ax.text(0.18, 0.45, "0.426", ha="center", fontsize=8.5)
ax.legend(frameon=False, fontsize=7.5, loc="upper right")
ax.set_title("Module 2: blocked test, whole region hidden")
save(fig, "g10_blocked.png")

# g11 fourier single case
fig, ax = plt.subplots(figsize=(6.2, 2.8))
lab = ["Base budget", "Double budget"]
ax.bar(np.arange(2) - 0.18, [0.500, 0.901], 0.36, color=GY, label="Without Fourier")
ax.bar(np.arange(2) + 0.18, [0.918, 0.951], 0.36, color=BL, label="With Fourier")
for i, (a, b) in enumerate([(0.500, 0.918), (0.901, 0.951)]):
    ax.text(i - 0.18, a + 0.02, f"{a:.3f}", ha="center", fontsize=8.5)
    ax.text(i + 0.18, b + 0.02, f"{b:.3f}", ha="center", fontsize=8.5)
ax.set_xticks(range(2))
ax.set_xticklabels(lab)
ax.set_ylim(0, 1.15)
ax.set_ylabel("WSS correlation")
ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
ax.set_title("Module 2: Fourier encoding, carotid line, one case")
save(fig, "g11_fourier_single.png")

# g12 fourier ten arteries
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0))
lab = ["Plain", "Nearest", "kNN-8", "Fourier"]
cols = [RD, GY, GY, BL]
w = [0.522, 0.861, 0.933, 0.923]
v = [50.2, 31.8, 32.9, 23.1]
axs[0].bar(lab, w, color=cols)
for i, t in enumerate(w):
    axs[0].text(i, t + 0.015, f"{t:.3f}", ha="center", fontsize=8.5)
axs[0].set_ylim(0, 1.1)
axs[0].set_title("WSS correlation")
axs[1].bar(lab, v, color=cols)
for i, t in enumerate(v):
    axs[1].text(i, t + 1.2, f"{t}%", ha="center", fontsize=8.5)
axs[1].set_ylim(0, 60)
axs[1].set_title("Velocity error")
fig.suptitle("Module 2: mean over ten carotid geometries, same protocol", y=0.995,
             fontsize=9.5, fontweight="bold")
save(fig, "g12_fourier_ten.png")

# g13 optimisation failures
fig, ax = plt.subplots(figsize=(6.8, 2.9))
lab = ["Plain\nreference", "Per-phase\nnormalisation", "High-velocity\nweighting", "Width 256"]
val = [0.502, -0.708, -1.374, -1.308]
ax.bar(lab, val, color=[GY, RD, RD, RD])
ax.axhline(0, color="k", lw=0.8)
for i, v in enumerate(val):
    ax.text(i, v - 0.13 if v < 0 else v + 0.05, f"{v:.3f}", ha="center", fontsize=8.5)
ax.set_ylabel("Mean R2 over 3 seeds")
ax.set_ylim(-1.7, 0.9)
plt.setp(ax.get_xticklabels(), fontsize=7.5)
ax.set_title("Module 2: optimisation changes collapsed the MRI line")
save(fig, "g13_opt_failures.png")

# g14 GP-RBF vs kNN-8 on four lines
fig, ax = plt.subplots(figsize=(7.2, 3.0))
lines = ["ICA007 MRI", "ICA007 PIV", "BAS111 MRI", "BAS111 PIV"]
gp = [0.590, 0.901, 0.359, 0.800]
knn = [0.517, 0.871, 0.322, 0.811]
res = [0.603, 0.895, 0.286, 0.797]
x = np.arange(4)
ax.bar(x - 0.26, knn, 0.26, color=GY, label="kNN-8")
ax.bar(x, gp, 0.26, color=BL, label="GP-RBF")
ax.bar(x + 0.26, res, 0.26, color=OR, label="Residual on GP")
for i in range(4):
    ax.text(x[i] - 0.26, knn[i] + 0.015, f"{knn[i]:.3f}", ha="center", fontsize=7.5, rotation=90)
    ax.text(x[i], gp[i] + 0.015, f"{gp[i]:.3f}", ha="center", fontsize=7.5, rotation=90)
    ax.text(x[i] + 0.26, res[i] + 0.015, f"{res[i]:.3f}", ha="center", fontsize=7.5, rotation=90)
ax.set_xticks(x)
ax.set_xticklabels(lines, fontsize=8.5)
ax.set_ylim(0, 1.42)
ax.set_ylabel("R2")
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
ax.set_title("Module 2: GP-RBF and kNN-8 on the four measurement lines")
save(fig, "g14_gp_lines.png")

# g15 slab dependence
fig, ax = plt.subplots(figsize=(6.2, 2.8))
lab = ["Held-out slab 10-12", "Held-out slab 4-6"]
ax.bar(np.arange(2) - 0.18, [0.588, 0.546], 0.36, color=GY, label="GP-RBF")
ax.bar(np.arange(2) + 0.18, [0.603, 0.507], 0.36, color=OR, label="Residual on GP")
for i, (a, b) in enumerate([(0.588, 0.603), (0.546, 0.507)]):
    ax.text(i - 0.18, a + 0.008, f"{a:.3f}", ha="center", fontsize=8.5)
    ax.text(i + 0.18, b + 0.008, f"{b:.3f}", ha="center", fontsize=8.5)
ax.set_xticks(range(2))
ax.set_xticklabels(lab, fontsize=8.5)
ax.set_ylim(0.45, 0.65)
ax.set_ylabel("R2")
ax.legend(frameon=False, fontsize=8)
ax.set_title("Module 2: the residual win reverses when the held-out slab changes")
save(fig, "g15_slab.png")

# g16 MRI / PURR line
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
lab = ["ICA007", "BAS111"]
axs[0].bar(np.arange(2) - 0.18, [0.148, -0.719], 0.36, color=BL, label="PINN")
axs[0].bar(np.arange(2) + 0.18, [0.439, 0.277], 0.36, color=GY, label="Nearest")
axs[0].axhline(0, color="k", lw=0.8)
for i, (a, b) in enumerate([(0.148, 0.439), (-0.719, 0.277)]):
    axs[0].text(i - 0.18, a + (0.03 if a >= 0 else -0.11), f"{a:.3f}", ha="center", fontsize=8)
    axs[0].text(i + 0.18, b + 0.03, f"{b:.3f}", ha="center", fontsize=8)
axs[0].set_xticks(range(2))
axs[0].set_xticklabels(lab)
axs[0].set_ylim(-0.9, 0.65)
axs[0].set_ylabel("R2")
axs[0].set_title("R2 against nearest neighbour")
axs[0].legend(frameon=False, fontsize=7.5, loc="lower left")
axs[1].bar(np.arange(2) - 0.18, [0.500, 0.415], 0.36, color=BL)
axs[1].bar(np.arange(2) + 0.18, [0.637, 0.591], 0.36, color=GY)
for i, (a, b) in enumerate([(0.500, 0.637), (0.415, 0.591)]):
    axs[1].text(i - 0.18, a + 0.01, f"{a:.3f}", ha="center", fontsize=8)
    axs[1].text(i + 0.18, b + 0.01, f"{b:.3f}", ha="center", fontsize=8)
axs[1].set_xticks(range(2))
axs[1].set_xticklabels(lab)
axs[1].set_ylim(0, 0.75)
axs[1].set_title("Cosine similarity")
fig.suptitle("Module 2: the MRI (4D-flow) line, two patients only", y=0.995,
             fontsize=9.5, fontweight="bold")
save(fig, "g16_mri_line.png")

# g17 zero-shot synthetic to patient
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
lab = ["ICA007", "BAS111"]
axs[0].bar(np.arange(2) - 0.18, [1.35, 1.80], 0.36, color=RD, label="Zero-shot PINN")
axs[0].bar(np.arange(2) + 0.18, [0.79, 0.91], 0.36, color=GY, label="Nearest")
for i, (a, b) in enumerate([(1.35, 0.79), (1.80, 0.91)]):
    axs[0].text(i - 0.18, a + 0.04, f"{a:.2f}", ha="center", fontsize=8)
    axs[0].text(i + 0.18, b + 0.04, f"{b:.2f}", ha="center", fontsize=8)
axs[0].set_xticks(range(2))
axs[0].set_xticklabels(lab)
axs[0].set_ylabel("Relative L2 error")
axs[0].set_ylim(0, 2.2)
axs[0].legend(frameon=False, fontsize=7.5)
axs[0].set_title("Zero-shot transfer error")
axs[1].plot([4, 8, 11, 24], [0.908, 0.906, 0.905, 0.904], "o-", color=BL, lw=2)
axs[1].set_xlabel("Number of synthetic geometries")
axs[1].set_ylabel("Adapted relative L2")
axs[1].set_ylim(0.85, 0.95)
axs[1].set_title("More geometries did not help")
fig.suptitle("Module 2: synthetic prior transferred to a patient", y=0.995,
             fontsize=9.5, fontweight="bold")
save(fig, "g17_zeroshot.png")
print("A ok")
