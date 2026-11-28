"""Compare saved merged and compact PyTorch re-evaluation, restricted to the domain's valid classes."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=ROOT / "results/multilayer_full")
    p.add_argument("--torch-dir", default="torch")
    args = p.parse_args()
    out = args.runs / args.torch_dir
    meta = json.loads((args.runs / "samples.json").read_text())["splits"]["test"]
    domains = np.asarray(meta["domain"])
    labels = np.asarray(meta["labels"])
    ranks = [len(np.unique(labels[domains == d])) for d in (0, 1)]
    with np.load(out / "eval.npz") as ev:
        trained = ev["task1_logits"]
        stages = [ev[k] for k in ("initial_logits","task0_logits","task1_logits")]
    merged = np.load(out / "reload_logits.npy")
    compact = np.load(out / "reload_compact_logits.npy")
    metrics = []
    transitions = []
    for domain, width in enumerate(ranks):
        m = domains == domain
        y = labels[m] - sum(ranks[:domain])
        base, full, small = [a[m, :width] for a in (trained, merged, compact)]
        if not all(np.isfinite(v).all() for v in (base, full, small)):
            raise ValueError("Nonfinite classification score")
        p0, pf, ps = [a.argmax(1) for a in (base, full, small)]
        predictions = [s[m, :width].argmax(1) for s in stages]
        for task, (prev, cur) in enumerate(zip(predictions, predictions[1:])):
            transitions.append({"trained_task": task, "tested_domain": domain, "samples": len(y),
                "wrong_to_right": int(np.sum((prev != y) & (cur == y))),
                "right_to_wrong": int(np.sum((prev == y) & (cur != y))),
                "wrong_to_different_wrong": int(np.sum((prev != cur) & (prev != y) & (cur != y))),
                "correct_before": int(np.sum(prev == y)), "correct_after": int(np.sum(cur == y))})
        metrics.append({"domain": domain, "samples": len(y), "classes": width,
                        "scores_compared": int(full.size), "trained_correct": int((p0==y).sum()),
                        "merged_correct": int((pf==y).sum()), "compact_correct": int((ps==y).sum()),
                        "merged_compact_same_predictions": int((pf==ps).sum()),
                        "merged_trained_max_abs": float(abs(full-base).max()),
                        "compact_trained_max_abs": float(abs(small-base).max()),
                        "merged_compact_max_abs": float(abs(full-small).max())})
    report = {"per_domain": metrics, "n": sum(r["samples"] for r in metrics),
              "stage_transitions": transitions,
              "same_predictions": sum(r["merged_compact_same_predictions"] for r in metrics),
              "valid_scores": sum(r["scores_compared"] for r in metrics),
              "merged_compact_max_abs": max(r["merged_compact_max_abs"] for r in metrics)}
    path = out / "reload_alignment.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

