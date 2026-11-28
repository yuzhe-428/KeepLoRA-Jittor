"""Compare the upstream q=4r/niter=4 solver with both exact-SVD reference settings."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/multilayer"
STAGES = ["initial_logits", "task0_logits", "task1_logits"]


def main():
    output = {}
    for dest, name in (("exact", "torch"), ("exact_stable", "torch_stable")):
        author = RUNS / "torch_author_controlled"
        peer = RUNS / name
        config = json.loads((author/"logs.json").read_text())
        reference = json.loads((peer/"logs.json").read_text())
        assert all(config[key] == reference[key] for key in ("threads", "rank", "batch", "epochs", "first"))
        matrix = {}
        with np.load(author/"eval.npz") as a, np.load(peer/"eval.npz") as b:
            for stage in STAGES:
                diff = np.abs(a[stage]-b[stage])
                matrix[stage] = {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
                    "prediction_agreement": int((a[stage].argmax(1) == b[stage].argmax(1)).sum()), "n": len(diff)}
            for task in range(2):
                key = f"task{task}_losses"
                matrix[key] = {"max_abs": float(np.abs(a[key]-b[key]).max()), "updates": len(a[key])}
        output[dest] = matrix
    output["upstream_solver"] = {"function": "torch.svd_lowrank", "q": 64, "niter": 4, "rank": 16,
                                 "seed": 42, "threads": 2}
    (RUNS/"author_alignment.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output))


if __name__ == "__main__":
    main()

