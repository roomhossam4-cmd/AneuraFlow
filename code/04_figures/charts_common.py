import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "figures") + os.sep
os.makedirs(D, exist_ok=True)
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


def hbars(ax, labels, vals, colors, xlim=None, fmt="{:.3f}", size=8.5):
    y = list(range(len(labels)))
    ax.barh(y, vals, color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=size)
    ax.invert_yaxis()
    for i, v in enumerate(vals):
        ax.text(v + (xlim[1] * 0.008 if xlim else 0.008), i, fmt.format(v),
                va="center", fontsize=8)
    if xlim:
        ax.set_xlim(*xlim)


def vbars(ax, labels, vals, colors, fmt="{:.3f}", rot=0, ylim=None, size=8.5):
    x = list(range(len(labels)))
    ax.bar(x, vals, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=rot, fontsize=size)
    for i, v in enumerate(vals):
        ax.text(i, v + (0.006 * (ylim[1] if ylim else 1)), fmt.format(v),
                ha="center", fontsize=8)
    if ylim:
        ax.set_ylim(*ylim)
