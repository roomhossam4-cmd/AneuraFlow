import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BL, OR, GY = "#2E5E8C", "#D9822B", "#8C8C8C"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "figures") + os.sep

fig, ax = plt.subplots(figsize=(7.0, 3.0))
labs = ["Plain PointNet (IntrA, 5-fold)", "PointNet++ (IntrA, 5-fold)",
        "External: CMHA patches", "External: AneuX patches"]
vals = [0.877, 0.981, 0.961, 0.966]
cols = [GY, BL, "#4E8C4A", "#4E8C4A"]
y = np.arange(len(labs))[::-1]
ax.barh(y, vals, color=cols, height=0.55)
for i, v in enumerate(vals):
    ax.text(v + 0.01, y[i], "%.3f" % v, va="center", fontsize=9)
ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=8.5)
ax.set_xlim(0, 1.12); ax.axvline(0.5, color="k", ls=":", lw=0.8)
ax.set_xlabel("ROC AUC (dotted line = chance)", fontsize=8.5)
ax.set_title("Module 1: detection AUC, internal and external", fontsize=9.5, fontweight="bold")
fig.tight_layout(); fig.savefig(OUT + "f1_detection.png", dpi=170, bbox_inches="tight", pad_inches=0.06)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.8, 2.9))
labs = ["CMHA\npatches", "CMHA\nwhole vessel", "AneuX\npatches"]
sens, spec = [63.8, 92.4, 92.5], [100.0, 100.0, 84.4]
x = np.arange(3)
ax.bar(x - 0.18, sens, 0.36, color=BL, label="Sensitivity")
ax.bar(x + 0.18, spec, 0.36, color=OR, label="Specificity")
for i in range(3):
    ax.text(x[i] - 0.18, sens[i] + 1.5, "%.1f" % sens[i], ha="center", fontsize=8)
    ax.text(x[i] + 0.18, spec[i] + 1.5, "%.1f" % spec[i], ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8); ax.set_ylim(0, 136)
ax.set_ylabel("%"); ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=8)
ax.set_title("Module 1: external validation at threshold 0.5", fontsize=9.5, fontweight="bold")
fig.tight_layout(); fig.savefig(OUT + "f2_external.png", dpi=170, bbox_inches="tight", pad_inches=0.06)
plt.close(fig)

rows = [("Nov 28", "Request to review, repair and upgrade the viewer", 0),
        ("Nov 29-30", "Phase 1: app rebuild v1 to v9 (WSS, VR)", 0),
        ("Nov 30-Dec 1", "Module 1 built: PointNet++ AUC 0.981", 1),
        ("Dec 1-3", "Module 2: sparse, blocked, Fourier, reports", 1),
        ("Dec 4", "Module 2 v7, pipeline, expansion", 2),
        ("Dec 4", "Module 3: rupture 0.741 vs 0.743, CFD cost measured", 2),
        ("Dec 5", "Project paused by Fares", 3)]
fig, ax = plt.subplots(figsize=(7.4, 3.4))
colmap = {0: "#8C8C8C", 1: "#2E5E8C", 2: "#4E8C4A", 3: "#B03A2E"}
ax.axvline(0, color="#BBBBBB", lw=1.2)
for i, (when, what, c) in enumerate(rows):
    yy = len(rows) - i
    ax.plot(0, yy, "o", color=colmap[c], ms=7)
    ax.text(-0.05, yy, when, ha="right", va="center", fontsize=8.5, fontweight="bold")
    ax.text(0.05, yy, what, ha="left", va="center", fontsize=8.5)
ax.text(0.05, len(rows) + 0.75, "External checks CMHA 0.961, AneuX 0.966", fontsize=8, color="#444444")
ax.set_xlim(-0.55, 1.5); ax.set_ylim(0.3, len(rows) + 1.2)
ax.axis("off")
ax.set_title("Project timeline, Nov 28 to Dec 5, 2026", fontsize=9.5, fontweight="bold")
fig.tight_layout(); fig.savefig(OUT + "f10_timeline.png", dpi=170, bbox_inches="tight", pad_inches=0.06)
plt.close(fig)
print("regenerated f1, f2, f10")
