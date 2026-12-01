import matplotlib.pyplot as plt

COLORS = {
    "mle": "#2a78d6",
    "dll": "#eb6834",
    "zzb": "#1baf7a",
    "mmse": "#eda100",
    "crlb": "#0b0b0b",
    "prior": "#898781",
}
TA_RAMP = ["#86b6ef", "#2a78d6", "#104281"]
SNR_RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SURFACE = "#fcfcfb"


def apply_style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "legend.frameon": False, "legend.fontsize": 9, "legend.labelcolor": INK2,
        "lines.linewidth": 2.0, "lines.markersize": 6, "font.size": 10,
        "savefig.dpi": 160, "savefig.bbox": "tight",
    })
