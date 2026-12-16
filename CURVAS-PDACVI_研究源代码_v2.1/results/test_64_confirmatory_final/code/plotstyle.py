from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

navy = "#14334a"
teal = "#007a73"
blue = "#395f9b"
orange = "#b64b17"
grey = "#657c8e"
grid = "#dee7ec"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b5c4cd",
        "axes.labelcolor": navy,
        "text.color": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.titlepad": 10,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "svg.hashsalt": "dev40",
        "savefig.facecolor": "white",
    }
)


def title(f, head, sub):
    f.text(0.052, 0.952, head, weight="bold", fontsize=16)
    f.text(0.052, 0.917, sub, fontsize=10, color="#486175")


def finish(f, name, caption):
    Path("figures").mkdir(exist_ok=True)
    f.text(0.052, 0.021, caption, color="#486175", fontsize=8.7)
    f.savefig("figures/" + name + ".png", dpi=450)
    f.savefig("figures/" + name + ".svg", metadata={"Date": None})
    plt.close(f)
