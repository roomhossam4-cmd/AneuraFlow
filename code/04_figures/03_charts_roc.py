import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from roc_core import auc_roc, roc_curve

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "figures") + os.sep
BL, OR, GR, RD, GY, PU = "#1F4E79", "#D9822B", "#3C8D5A", "#B8403A", "#9AA5B1", "#6B4C9A"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "figure.dpi": 100,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(D + name, dpi=170, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def diag(ax):
    ax.plot([0, 1], [0, 1], color=GY, lw=1, ls="--", zorder=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.005)
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")


# ---------------------------------------------------------------- detection
s = pd.read_csv('../../results/sens_spec_scores.csv')
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))

ax = axes[0]
f, t, _ = roc_curve(s.score_own_fold.values, s.label.values)
a = auc_roc(s.score_own_fold.values, s.label.values)
ax.fill_between(f, t, step="post", color=BL, alpha=0.12)
ax.plot(f, t, color=BL, lw=2.2, drawstyle="steps-post",
        label=f"pooled out-of-fold ROC (AUC {a:.3f})")
ax.scatter([1 - 0.924], [0.934], s=46, color=RD, zorder=5,
           label="threshold 0.5: sens 93.4%, spec 92.4%")
diag(ax)
ax.set_title("Detection on IntrA: all 2,025 patches\nscored by the fold that never saw the patient")
ax.legend(loc="lower right", fontsize=7.6, frameon=False)

ax = axes[1]
cols = [BL, OR, GR, RD, PU]
for i, (k, g) in enumerate(sorted(s.groupby('fold'))):
    ff, tt, _ = roc_curve(g.score_own_fold.values, g.label.values)
    aa = auc_roc(g.score_own_fold.values, g.label.values)
    ax.plot(ff, tt, color=cols[i % 5], lw=1.5, drawstyle="steps-post",
            label=f"fold {k}: AUC {aa:.3f} (n={len(g)})")
diag(ax)
ax.set_title("The same scores, fold by fold\nmean AUC 0.981 $\\pm$ 0.004")
ax.legend(loc="lower right", fontsize=7.4, frameon=False)
save(fig, "r1_detection_roc.png")

# ---------------------------------------------------------------- external
e = pd.read_csv('../../results/external_scores.csv')
a4 = pd.read_csv('../../results/aneux_scores.csv')
fig, axes = plt.subplots(2, 2, figsize=(9.4, 8.0))

panels = [
    (axes[0, 0], e[e.test == 'whole'], "CMHA, whole vessel (105 aneurysm / 44 healthy)"),
    (axes[0, 1], e[e.test == 'patch'], "CMHA, patches (105 aneurysm / 125 healthy)"),
    (axes[1, 0], a4, "AneuX, patches (147 aneurysm / 294 healthy)"),
]
for ax, g, title in panels:
    f, t, _ = roc_curve(g.score_mean5.values, g.label.values)
    a = auc_roc(g.score_mean5.values, g.label.values)
    ax.fill_between(f, t, step="post", color=GR, alpha=0.12)
    ax.plot(f, t, color=GR, lw=2.2, drawstyle="steps-post", label=f"AUC {a:.3f}")
    diag(ax)
    ax.set_title(title, fontsize=9.2)
    ax.legend(loc="lower right", fontsize=8, frameon=False)

ax = axes[1, 1]
srcs = sorted(a4.source.unique())
for i, src in enumerate(srcs):
    g = a4[a4.source == src]
    f, t, _ = roc_curve(g.score_mean5.values, g.label.values)
    a = auc_roc(g.score_mean5.values, g.label.values)
    ax.plot(f, t, color=cols[i % 5], lw=1.6, drawstyle="steps-post",
            label=f"{src}: {a:.3f} (n={len(g)})")
diag(ax)
ax.set_title("AneuX by contributing source", fontsize=9.2)
ax.legend(loc="lower right", fontsize=7.4, frameon=False)
save(fig, "r2_external_roc.png")

# ---------------------------------------------------------------- rupture
y = np.load('../../results/rupture_y.npy')
rep = np.load('../../results/rupture_repeats.npy')
avg = np.load('../../results/rupture_oof.npy')
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))

ax = axes[0]
for r in range(rep.shape[0]):
    f, t, _ = roc_curve(rep[r], y)
    ax.plot(f, t, color=GY, lw=0.9, alpha=0.85, drawstyle="steps-post")
f, t, _ = roc_curve(avg, y)
a = auc_roc(avg, y)
ax.plot(f, t, color=RD, lw=2.4, drawstyle="steps-post",
        label=f"repeat-averaged out-of-fold ROC (AUC {a:.3f})")
ax.plot([], [], color=GY, lw=0.9, label="10 individual repeats")
diag(ax)
ax.set_title("Rupture status, geometry arm, recomputed here\n583 development rows, 478 patient groups")
ax.legend(loc="lower right", fontsize=7.6, frameon=False)

ax = axes[1]
per = [auc_roc(rep[r], y) for r in range(rep.shape[0])]
ax.scatter(np.arange(1, len(per) + 1), per, color=BL, s=34, zorder=3,
           label="AUC of one repeat")
ax.axhline(np.mean(per), color=BL, lw=1, ls=":", label=f"mean {np.mean(per):.3f}")
ax.axhline(0.770, color=OR, lw=1.6, label="reported 0.770 [0.731, 0.806]")
ax.axhline(a, color=RD, lw=1.6, ls="--", label=f"recomputed {a:.3f}")
ax.set_ylim(0.68, 0.83)
ax.set_xlabel("repeat (10 grouped 5-fold shuffles)")
ax.set_ylabel("AUC")
ax.set_title("Repeat-to-repeat spread of the same protocol")
ax.legend(loc="lower right", fontsize=7.4, frameon=False)
save(fig, "r3_rupture_roc.png")

# ---------------------------------------------------------------- thresholds
fig, ax = plt.subplots(figsize=(6.4, 3.6))
thr = np.linspace(0.01, 0.99, 99)
p = s.score_own_fold.values
yy = s.label.values
sens = [(p[yy == 1] >= t).mean() for t in thr]
spec = [(p[yy == 0] < t).mean() for t in thr]
prec = [(p[yy == 1] >= t).sum() / max((p >= t).sum(), 1) for t in thr]
ax.plot(thr, sens, color=BL, lw=1.8, label="sensitivity")
ax.plot(thr, spec, color=GR, lw=1.8, label="specificity")
ax.plot(thr, prec, color=OR, lw=1.8, label="precision")
ax.axvline(0.5, color=RD, lw=1, ls="--")
ax.text(0.51, 0.06, "operating threshold 0.5", color=RD, fontsize=7.6)
ax.set_xlabel("decision threshold on the network score")
ax.set_ylabel("rate")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.set_title("Detection: every operating point on the 2,025 out-of-fold scores")
ax.legend(loc="center right", fontsize=8, frameon=False)
save(fig, "r4_detection_threshold.png")

print("done")
