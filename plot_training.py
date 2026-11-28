"""Plot both frameworks' measured losses from the 32 recorded optimization steps."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parent
    traces = []
    for directory in ("torch_results", "jittor_results"):
        steps = json.loads((root/directory/"logs.json").read_text(encoding="utf8"))["steps"]
        traces.append(np.array([row["loss"] for row in steps]).reshape(2, 4, 4))
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.8), constrained_layout=True)
    for d, title in enumerate(("CIFAR-100 / 4 classes", "MNIST / 4 classes")):
        ax[d].plot(range(1, 5), traces[0][d].mean(axis=1), color="#385994", linewidth=2.5, label="PyTorch")
        ax[d].plot(range(1, 5), traces[1][d].mean(axis=1), color="#c35224", linestyle="none",
                   marker="o", markersize=8, fillstyle="none", markeredgewidth=1.7, label="Jittor")
        ax[d].set(xlabel="Epoch", ylabel="Mean training cross-entropy", title=title, xticks=range(1, 5))
        ax[d].legend(frameon=False)
    gaps = (traces[1] - traces[0]).reshape(-1) * 1e6
    ax[2].axhline(0, color="#627179", linewidth=1)
    ax[2].axvline(16.5, color="#939ba5", linestyle=":", linewidth=1)
    ax[2].plot(range(1, 33), gaps, color="#347568", linewidth=1.2, marker="o", markersize=3)
    ax[2].set(xlabel="Optimization step", ylabel="Loss difference (×10⁻⁶)",
              title="Jittor minus PyTorch", xticks=[1, 8, 16, 24, 32])
    for panel in ax:
        panel.spines[["right","top"]].set_visible(False)
        panel.grid(axis="y", alpha=.18)
        panel.ticklabel_format(axis="y", style="plain", useOffset=False)
    dest = root/"results"/"training-loss.png"
    fig.savefig(dest, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()

