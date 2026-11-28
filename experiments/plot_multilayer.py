"""Render the two native frameworks' measured losses on the 110-class full-tower run."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=ROOT / "results/multilayer_full")
    args = cli.parse_args()
    manifest = json.loads((args.runs / "samples.json").read_text(encoding="utf8"))
    labels = manifest["splits"]["test"]["labels"]
    if len(set(labels)) != 110 or len(labels) != 440:
        raise ValueError("Expected the 110-class, 440-image evaluation manifest.")
    primary = args.runs / "primary.json"
    paths = json.loads(primary.read_text(encoding="utf8")) if primary.exists() else {"torch":"torch","jittor":"jittor"}
    traces = {}
    for backend in ("torch", "jittor"):
        with np.load(args.runs / paths[backend] / "eval.npz", allow_pickle=False) as arrays:
            for domain in (0, 1):
                traces[backend, domain] = arrays[f"task{domain}_losses"].astype("float64")
    fig, ax = plt.subplots(2, 2, figsize=(10.8, 5.8), layout="constrained",
                            gridspec_kw={"height_ratios": [2, 1]})
    for domain, title in enumerate(("CIFAR-100 · 100 classes", "MNIST · 10 classes")):
        ref, native = traces["torch", domain], traces["jittor", domain]
        if ref.shape != native.shape or not len(ref) or not np.isfinite(ref).all() or not np.isfinite(native).all():
            raise ValueError(f"Invalid or mismatched training losses for domain {domain}")
        x = np.arange(1, len(ref) + 1)
        top, bottom = ax[:, domain]
        top.plot(x, ref, color="#56355F", linewidth=2.5, label="PyTorch")
        top.plot(x, native, color="#147769", linewidth=1.4, linestyle="--", label="Jittor")
        top.set_title(title, loc="left", fontweight="bold", color="#302735")
        top.set_ylabel("Cross-entropy loss")
        top.legend(frameon=False, ncol=2, loc="best")
        bottom.plot(x, np.abs(native - ref), color="#147769", linewidth=1.2)
        bottom.set_ylabel("Absolute loss gap")
        bottom.set_ylim(bottom=0)
        sci = ScalarFormatter(useMathText=True)
        sci.set_powerlimits((-2, 3))
        bottom.yaxis.set_major_formatter(sci)
        for pane in (top, bottom):
            pane.set_xlim(1, len(ref))
            pane.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
            pane.set_xlabel("Training update")
            pane.spines[["right", "top"]].set_visible(False)
            pane.grid(axis="y", alpha=0.2)
    fig.savefig(args.runs / "training_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

