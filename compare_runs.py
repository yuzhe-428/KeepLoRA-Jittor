"""Compare independent KeepLoRA training traces and task-aware held-out predictions."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("torch_results"))
    parser.add_argument("--candidate", type=Path, default=Path("jittor_results"))
    parser.add_argument("--fixture", type=Path, default=Path("data/fixture.npz"))
    parser.add_argument("--output", type=Path, default=Path("results/alignment.json"))
    args = parser.parse_args()
    ref = np.load(args.reference / "evidence.npz")
    run = np.load(args.candidate / "evidence.npz")
    labels = np.load(args.fixture)["y_test"]
    domains = np.load(args.fixture)["task_test"]
    limits = {"grad": 0.0002, "residual": 0.0002, "init_delta": 0.0002, "losses": 0.0005,
              "weight": 0.0002, "logits": 0.005}
    report = {"limits": limits, "stages": [], "checks": {}, "passed": True}
    for stage, key in enumerate(("initial_logits", "task0_logits", "task1_logits")):
        r, j = ref[key], run[key]
        if r.shape != j.shape or len(r) != len(labels):
            raise ValueError(f"Incorrect or unequal shapes for {key}: {r.shape} vs {j.shape}")
        scores = []
        for task in (0, 1):
            mask = domains == task
            task_labels = labels[mask] - 4 * task
            r_id = r[mask, 4*task:4*task+4].argmax(1)
            j_id = j[mask, 4*task:4*task+4].argmax(1)
            agreeing = int((r_id == j_id).sum())
            scores.append({"domain": task, "n": int(mask.sum()), "agree": agreeing,
                           "torch_correct": int((r_id == task_labels).sum()),
                           "jittor_correct": int((j_id == task_labels).sum())})
            if agreeing != mask.sum():
                report["passed"] = False
        maximum = float(np.max(np.abs(r - j)))
        report["stages"].append({"stage": stage, "domains": scores, "logits_max_abs": maximum})
        if not np.isfinite(maximum) or maximum > limits["logits"]:
            report["passed"] = False
    for task in (0, 1):
        for name, limit in limits.items():
            key = f"task{task}_{name}"
            x, y = ref[key], run[key]
            if x.shape != y.shape:
                raise ValueError(f"Shape mismatch for {key}: {x.shape} vs {y.shape}")
            maximum = float(np.max(np.abs(x - y)))
            report["checks"][key] = {"max_abs": maximum, "pass": bool(np.isfinite(maximum) and maximum <= limit)}
        for name in ("rank_before", "rank_after"):
            key = f"task{task}_{name}"
            r, j = int(ref[key]), int(run[key])
            report["checks"][key] = {"torch": r, "jittor": j, "pass": r == j}
    report["passed"] = report["passed"] and all(check["pass"] for check in report["checks"].values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
