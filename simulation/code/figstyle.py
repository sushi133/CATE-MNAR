"""Colors and Matplotlib settings shared by every figure of the paper."""

from pathlib import Path

TAB_DIR = Path(__file__).resolve().parents[2] / "Tab"
INK, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"          # NP and Para


def pyplot(xticks=True, yticks=True):
    """Matplotlib's pyplot with the common settings."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.edgecolor": AXIS,
                         "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
                         "xtick.major.size": 2.5 if xticks else 0,
                         "ytick.major.size": 2.5 if yticks else 0,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    return plt


def save(fig, name):
    """Write a figure to Tab/ without a creation date."""
    import matplotlib.pyplot as plt
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(TAB_DIR / name, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"[write] {TAB_DIR / name}")
