import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from charts_common import save, hbars, BL, OR, GR, RD, GY, PU

# g18 cycle quantities
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.8))
sets = ["ICA007\n(PIV)", "ICA007\n(MRI)", "BAS111\n(MRI)"]
tawss = [0.266, 0.233, 0.235]
osi = [0.118, 0.124, 0.081]
above = [None, 45.6, 31.0]
axs[0].bar(sets, tawss, color=BL)
for i, v in enumerate(tawss):
    axs[0].text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=8.5)
axs[0].set_ylim(0, 0.33)
axs[0].set_ylabel("Pa")
axs[0].set_title("TAWSS")
axs[1].bar(sets, osi, color=OR)
for i, v in enumerate(osi):
    axs[1].text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=8.5)
axs[1].set_ylim(0, 0.16)
axs[1].set_title("Mean OSI")
axs[2].bar(["ICA007\n(MRI)", "BAS111\n(MRI)"], [45.6, 31.0], color=GR)
for i, v in enumerate([45.6, 31.0]):
    axs[2].text(i, v + 1.2, f"{v}%", ha="center", fontsize=8.5)
axs[2].set_ylim(0, 58)
axs[2].set_title("Surface with OSI above 0.1")
for ax in axs:
    ax.tick_params(axis="x", labelsize=7.5)
fig.suptitle("Module 2: full-cycle wall quantities (deterministic, viscosity assumed 3.45 mPa s)",
             y=0.995, fontsize=9.5, fontweight="bold")
save(fig, "g18_cycle.png")

# g19 von Mises
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
lab = ["Exact arm\n(synthetic)", "Real-data arm\n(PIV, held-out)"]
x = np.arange(2)
r = [0.927, 0.793]
r2 = [0.847, 0.556]
axs[0].bar(x - 0.18, r, 0.36, color=BL, label="Pearson r")
axs[0].bar(x + 0.18, r2, 0.36, color=GR, label="R2")
for i in range(2):
    axs[0].text(x[i] - 0.18, r[i] + 0.02, f"{r[i]:.3f}", ha="center", fontsize=8)
    axs[0].text(x[i] + 0.18, r2[i] + 0.02, f"{r2[i]:.3f}", ha="center", fontsize=8)
axs[0].set_xticks(x)
axs[0].set_xticklabels(lab, fontsize=8)
axs[0].set_ylim(0, 1.1)
axs[0].legend(frameon=False, fontsize=7.5, loc="upper right")
axs[0].set_title("Agreement with the reference stress")
axs[1].bar(["Reference", "Pipeline net"], [7.00, 5.57], color=[GY, BL])
for i, v in enumerate([7.00, 5.57]):
    axs[1].text(i, v + 0.12, f"{v:.2f} Pa", ha="center", fontsize=8.5)
axs[1].set_ylim(0, 8.4)
axs[1].set_title("Mean von Mises (carotid case)")
fig.suptitle("Module 2: fluid viscous von Mises stress, one definition, two arms",
             y=0.995, fontsize=9.5, fontweight="bold")
save(fig, "g19_vonmises.png")

# g20 physics loss
fig, ax = plt.subplots(figsize=(6.2, 2.8))
lab = ["Start of training", "Divergence only\n(U5, final)", "Divergence + momentum\n(U2, final)"]
val = [0.1, 5e-4, 1.2e-3]
ax.bar(lab, val, color=[GY, BL, OR])
ax.set_yscale("log")
ax.set_ylabel("Velocity data loss (log)")
for i, v in enumerate(val):
    ax.text(i, v * 1.7, f"{v:g}", ha="center", fontsize=8.5)
ax.set_ylim(1e-4, 0.6)
plt.setp(ax.get_xticklabels(), fontsize=7.5)
ax.set_title("Module 2: data loss and physics residual over training")
save(fig, "g20_physics_loss.png")

# g21 pipeline runtime
fig, ax = plt.subplots(figsize=(6.0, 2.6))
lab = ["Carotid case\n(with wall)", "PURR MRI case\n(no wall points)"]
val = [16.7, 10.6]
ax.bar(lab, val, color=[BL, GY])
for i, v in enumerate(val):
    ax.text(i, v + 0.4, f"{v} s", ha="center", fontsize=9)
ax.set_ylabel("Wall time (s)")
ax.set_ylim(0, 21)
ax.set_title("Inference pipeline: detection, then flow, then risk, one command")
save(fig, "g21_pipeline_runtime.png")

# g22 solver validation
fig, ax = plt.subplots(figsize=(7.0, 3.0))
lab = ["P1/P1\n14.8k tets", "P1/P1\n25.8k tets", "P1/P1\n73.8k tets", "P2/P1\n(accepted)"]
axis = [0.692, 0.819, 0.857, 1.0077]
wss = [0.718, 0.801, 1.003, 1.0067]
x = np.arange(4)
ax.bar(x - 0.18, axis, 0.36, color=RD, label="Axis velocity / analytic")
ax.bar(x + 0.18, wss, 0.36, color=BL, label="Wall shear / analytic")
ax.axhline(1.0, color="k", lw=1)
ax.add_patch(Rectangle((-0.5, 0.95), 4.0, 0.10, color=GR, alpha=0.18, zorder=0))
ax.text(-0.44, 0.975, "5% tolerance band", fontsize=7.5, ha="left", va="center")
for i in range(4):
    ax.text(x[i] - 0.18, axis[i] + 0.02, f"{axis[i]:.3f}", ha="center", fontsize=7.5)
    ax.text(x[i] + 0.18, wss[i] + 0.02, f"{wss[i]:.3f}", ha="center", fontsize=7.5)
ax.set_xticks(x)
ax.set_xticklabels(lab, fontsize=8)
ax.set_ylim(0.5, 1.34)
ax.set_ylabel("Fraction of the analytic value")
ax.legend(frameon=False, fontsize=7.5, loc="upper left")
ax.set_title("Flow solver: scheme check on an analytic tube (pre-declared tolerances)")
save(fig, "g22_solver_validation.png")

# g23 mesh convergence
fig, ax = plt.subplots(figsize=(6.2, 2.8))
lab = ["Parent vessel", "Sac"]
ax.bar(np.arange(2) - 0.18, [1.153, 0.294], 0.36, color=GY, label="21,289 tets")
ax.bar(np.arange(2) + 0.18, [1.316, 0.265], 0.36, color=BL, label="41,375 tets")
for i, (a, b) in enumerate([(1.153, 1.316), (0.294, 0.265)]):
    ax.text(i - 0.18, a + 0.02, f"{a:.3f}", ha="center", fontsize=8)
    ax.text(i + 0.18, b + 0.02, f"{b:.3f}", ha="center", fontsize=8)
ax.set_xticks(range(2))
ax.set_xticklabels(lab)
ax.set_ylim(0, 1.55)
ax.set_ylabel("WSS (Pa)")
ax.legend(frameon=False, fontsize=8)
ax.set_title("Flow: two mesh densities on a real case, 14.1% and 10.1% change")
save(fig, "g23_mesh_convergence.png")

# g24 matrix ordering
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
axs[0].bar(["MMD_AT_PLUS_A", "COLAMD"], [754.3, 10.8], color=[RD, GR])
axs[0].set_yscale("log")
axs[0].set_ylabel("Factorisation time (s, log)")
for i, v in enumerate([754.3, 10.8]):
    axs[0].text(i, v * 1.5, f"{v:g} s", ha="center", fontsize=8.5)
axs[0].set_ylim(5, 3000)
axs[1].bar(["MMD_AT_PLUS_A", "COLAMD"], [5602, 1258], color=[RD, GR])
axs[1].set_ylabel("Peak memory (MB)")
for i, v in enumerate([5602, 1258]):
    axs[1].text(i, v + 90, f"{v} MB", ha="center", fontsize=8.5)
axs[1].set_ylim(0, 6500)
for ax in axs:
    plt.setp(ax.get_xticklabels(), fontsize=8)
fig.suptitle("Flow: matrix ordering, time and memory",
             y=0.995, fontsize=9.5, fontweight="bold")
save(fig, "g24_colamd.png")

# g25 transient cost
fig, ax = plt.subplots(figsize=(6.6, 2.9))
lab = ["Per cycle", "Per case", "74 cases"]
lo = [2.4, 7, 540]
hi = [6.1, 18, 1360]
y = np.arange(3)
ax.barh(y, hi, color=GY, label="High estimate")
ax.barh(y, lo, color=BL, label="Low estimate")
ax.set_yticks(y)
ax.set_yticklabels(lab)
ax.set_xscale("log")
for i, (a, b) in enumerate(zip(lo, hi)):
    ax.text(b * 1.12, i, f"{a} to {b} h", va="center", fontsize=8.5)
ax.set_xlim(1, 9000)
ax.invert_yaxis()
ax.set_xlabel("Hours (log scale)")
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
ax.set_title("Transient CFD campaign: measured cost")
save(fig, "g25_cost.png")

# g26 rupture AUC
fig, ax = plt.subplots(figsize=(7.0, 3.2))
labs = ["Published reference", "Ours: held-out geometry", "Ours: held-out geom.+clin.",
        "Ours: dev geometry", "Ours: dev clinical (extended)",
        "Ours: held-out clinical (age, sex)", "CMHA: morphology", "CMHA: morphology+clin."]
vals = [0.743, 0.741, 0.743, 0.770, 0.729, 0.505, 0.551, 0.577]
cols = [OR, BL, BL, BL, GY, GY, RD, RD]
hbars(ax, labs, vals, cols, xlim=(0, 0.95), size=8)
ax.axvline(0.5, color="k", ls=":", lw=0.8)
ax.set_xlabel("ROC AUC (dotted = chance)")
ax.set_title("Module 3: rupture status on AneuX against the published reference")
save(fig, "g26_rupture_auc.png")

# g27 model families
fig, ax = plt.subplots(figsize=(7.0, 2.9))
labs = ["Logistic", "Gradient\nboosting", "Rank\nensemble", "Neural net",
        "Geom.+clin.\n(early fusion)"]
vals = [0.770, 0.771, 0.773, 0.775, 0.778]
ax.bar(labs, vals, color=BL)
for i, v in enumerate(vals):
    ax.text(i, v + 0.0012, f"{v:.3f}", ha="center", fontsize=8.5)
ax.set_ylim(0.745, 0.785)
ax.set_ylabel("Dev AUC (out-of-fold)")
plt.setp(ax.get_xticklabels(), fontsize=7.5)
ax.set_title("Module 3: development AUC across model families")
save(fig, "g27_rupture_models.png")

# g28 LOSO vs within-source
fig, ax = plt.subplots(figsize=(7.0, 2.9))
src = ["aneurisk", "aneurist", "hug2016", "hug2016snf"]
loso = [0.63, 0.74, 0.75, 0.83]
within = [0.64, 0.64, 0.78, 0.78]
x = np.arange(4)
ax.bar(x - 0.18, loso, 0.36, color=BL, label="Leave-one-source-out")
ax.bar(x + 0.18, within, 0.36, color=GY, label="Within-source grouped CV")
for i in range(4):
    ax.text(x[i] - 0.18, loso[i] + 0.012, f"{loso[i]:.2f}", ha="center", fontsize=8)
    ax.text(x[i] + 0.18, within[i] + 0.012, f"{within[i]:.2f}", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(src, fontsize=8.5)
ax.set_ylim(0, 0.95)
ax.set_ylabel("AUC")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("Module 3: cross-source transfer (geometry arm)")
save(fig, "g28_loso.png")

# g29 calibration
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
meth = ["Raw", "Platt", "Isotonic"]
brier = [0.1876, 0.1875, 0.1897]
ece = [0.034, 0.033, 0.036]
axs[0].bar(meth, brier, color=BL)
axs[0].axhline(0.230, color=RD, ls="--", lw=1.2)
axs[0].text(2.42, 0.232, "prevalence only", color=RD, fontsize=7.5, ha="right")
for i, v in enumerate(brier):
    axs[0].text(i, v + 0.003, f"{v:.4f}", ha="center", fontsize=7.5)
axs[0].set_ylim(0.15, 0.245)
axs[0].set_title("Brier score")
axs[1].bar(meth, ece, color=GR)
for i, v in enumerate(ece):
    axs[1].text(i, v + 0.0012, f"{v:.3f}", ha="center", fontsize=7.5)
axs[1].set_ylim(0, 0.05)
axs[1].set_title("Expected calibration error")
fig.suptitle("Module 3: calibration of the logistic model",
             y=0.995, fontsize=9.5, fontweight="bold")
save(fig, "g29_calibration.png")

# g30 confusion matrix
fig, ax = plt.subplots(figsize=(4.6, 3.4))
m = np.array([[83, 17], [24, 28]])
ax.imshow(m, cmap="Blues", vmin=0, vmax=110)
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=15,
                color="white" if m[i, j] > 55 else "#1F4E79")
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(["Predicted\nunruptured", "Predicted\nruptured"], fontsize=8)
ax.set_yticklabels(["Actually\nunruptured", "Actually\nruptured"], fontsize=8)
ax.set_title("Module 3: held-out confusion matrix at 0.5\n(accuracy 0.730 vs 0.658 majority)",
             fontsize=9)
save(fig, "g30_confusion.png")

# g31 paired differences forest plot
fig, ax = plt.subplots(figsize=(7.0, 3.4))
rows = [("Geometry - clinical extended", 0.041, -0.013, 0.094),
        ("Geom.+clin. - clinical extended", 0.045, -0.009, 0.098),
        ("Neural net - logistic", 0.005, -0.006, 0.015),
        ("Neural net - gradient boosting", 0.003, -0.009, 0.016),
        ("Gradient boosting - logistic", 0.002, -0.011, 0.015),
        ("Ensemble - logistic", 0.003, -0.004, 0.010),
        ("CMHA: M+clin. - morphology", 0.026, -0.083, 0.135),
        ("CMHA: M+haemo. - morphology", -0.106, -0.181, -0.042)]
for i, (lab, d, lo, hi) in enumerate(rows):
    ax.plot([lo, hi], [i, i], color=BL, lw=1.6)
    ax.plot(d, i, "o", color=RD, ms=6)
    ax.text(0.135, i, f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]", fontsize=7.5, va="center")
ax.axvline(0, color="k", lw=0.9)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows], fontsize=8)
ax.invert_yaxis()
ax.set_xlim(-0.22, 0.34)
ax.set_xlabel("Paired AUC difference (95% group-bootstrap interval)")
ax.set_title("Module 3: paired AUC differences")
save(fig, "g31_forest.png")

# g32 explainability stability
fig, ax = plt.subplots(figsize=(5.6, 2.5))
lab = ["Spearman rank\ncorrelation", "Top-10 feature\noverlap"]
val = [0.96, 0.98]
ax.bar(lab, val, color=[BL, GR])
for i, v in enumerate(val):
    ax.text(i, v + 0.006, f"{v:.2f}", ha="center", fontsize=9)
ax.set_ylim(0.85, 1.02)
ax.set_ylabel("Stability across 50 refits")
ax.set_title("Module 3: feature ranking stability across 50 refits")
save(fig, "g32_xai_stability.png")

# g33 report page counts
fig, ax = plt.subplots(figsize=(7.0, 2.9))
labs = ["Module 1\nreport", "Website\nreport", "Module 2\nv5", "Module 2\nv6",
        "Module 2\nv7", "Expansion\nsupplement", "Module 3\ntechnical",
        "Module 3\nillustrated"]
pg = [26, 36, 20, 29, 36, 8, 21, 9]
ax.bar(labs, pg, color=BL)
for i, v in enumerate(pg):
    ax.text(i, v + 0.7, str(v), ha="center", fontsize=8.5)
ax.set_ylabel("Pages")
ax.set_ylim(0, 42)
plt.setp(ax.get_xticklabels(), fontsize=7)
ax.set_title("Reports delivered during the project")
save(fig, "g33_reports.png")

# g34 timeline
ev = [("Nov 28, 7:17 PM", "Request to review and repair the 3D viewer app", 0),
      ("Nov 28, 9:11 PM", "Project renamed AneuraFlow; plan set", 1),
      ("Nov 28-29", "Phase 1 app: v1 to v9, WSS, verification, VR", 2),
      ("Nov 29-30", "Module 1 built: PointNet++ AUC 0.981", 3),
      ("Nov 30-Dec 1", "External checks: 0.961 and 0.966; report", 4),
      ("Dec 1-3", "Module 2: sparse, blocked, Fourier, reports", 5),
      ("Dec 4", "Module 2 v7, pipeline, Module 3 rupture and CFD cost", 6),
      ("Dec 5, 2:25 PM", "Project paused at his request", 7)]
fig, ax = plt.subplots(figsize=(7.4, 3.6))
for d, t, i in ev:
    col = RD if i == 7 else BL
    ax.scatter([0.24], [-i], color=col, s=55, zorder=3)
    ax.text(0.21, -i, d, ha="right", va="center", fontsize=8, fontweight="bold")
    ax.text(0.28, -i, t, va="center", fontsize=8)
ax.plot([0.24, 0.24], [0, -7], color=GY, zorder=1)
ax.set_xlim(-0.05, 1.75)
ax.set_ylim(-7.6, 0.6)
ax.axis("off")
ax.set_title("Project timeline, November 28 to December 5, 2026")
save(fig, "g34_timeline.png")
print("B ok")
